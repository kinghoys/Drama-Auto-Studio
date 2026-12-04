"""Low-VRAM Wan 2.1 (1.3B) vertical 9:16 video engine for O:\\drama-auto-studio.

Runs in two strictly separated VRAM stages so 6 GB VRAM + 16 GB RAM never OOM:
  Stage A: 4-bit NF4 UMT5 text encoder encodes all prompts + negative prompt -> unloads (0 MB VRAM).
  Stage B: 4-bit NF4 WanTransformer3DModel + tiled AutoencoderKLWan renders 480x832 9:16 clips -> unloads.
"""

import argparse
import gc
import html
from pathlib import Path
import re

import imageio.v3 as iio
import numpy as np
import torch
from transformers import AutoTokenizer, BitsAndBytesConfig as TransformersBnB, UMT5EncoderModel

import studio_config  # noqa: F401
from diffusers import AutoencoderKLWan, BitsAndBytesConfig as DiffusersBnB, WanPipeline, WanTransformer3DModel

DEFAULT_NEG = (
    "Bright tones, overexposed, static, blurred details, subtitles, text, watermark, "
    "photorealistic close-up face, uncanny valley, warped eyes, distorted mouth, plastic skin, "
    "worst quality, low quality, JPEG compression residue, ugly, incomplete, extra fingers, "
    "poorly drawn hands, poorly drawn faces, deformed, disfigured, misshapen limbs, fused fingers, "
    "still picture, messy background, three legs, walking backwards"
)


def _clean_prompt(text: str) -> str:
    text = html.unescape(html.unescape(text))
    return re.sub(r"\s+", " ", text).strip()


def encode_prompts_4bit(
    prompts: list[str],
    negative_prompt: str = DEFAULT_NEG,
    max_seq_len: int = 512,
    dtype: torch.dtype = torch.bfloat16,
) -> tuple[list[torch.Tensor], torch.Tensor]:
    """Encode all prompts in Stage A using 4-bit UMT5, returning CPU embeddings."""
    if not (studio_config.WAN_DIR / "model_index.json").exists():
        raise FileNotFoundError(f"Wan 2.1 1.3B not found at {studio_config.WAN_DIR}")

    print(f"[Wan Stage A] Loading 4-bit UMT5 text encoder for {len(prompts)} prompt(s)...")
    tokenizer = AutoTokenizer.from_pretrained(
        str(studio_config.WAN_DIR), subfolder="tokenizer", local_files_only=True
    )
    bnb_cfg = TransformersBnB(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=dtype,
        bnb_4bit_use_double_quant=True,
    )
    text_encoder = UMT5EncoderModel.from_pretrained(
        str(studio_config.WAN_DIR),
        subfolder="text_encoder",
        quantization_config=bnb_cfg,
        device_map={"": 0},
        low_cpu_mem_usage=True,
        local_files_only=True,
    )
    text_encoder.eval()

    def _encode_one(txt: str) -> torch.Tensor:
        cleaned = _clean_prompt(txt)
        toks = tokenizer(
            [cleaned],
            padding="max_length",
            max_length=max_seq_len,
            truncation=True,
            add_special_tokens=True,
            return_attention_mask=True,
            return_tensors="pt",
        )
        ids = toks.input_ids.to("cuda")
        mask = toks.attention_mask.to("cuda")
        seq_len = int(mask.gt(0).sum(dim=1).item())
        with torch.no_grad():
            hidden = text_encoder(ids, mask).last_hidden_state.to(dtype=dtype)
        trimmed = hidden[0, :seq_len]
        if seq_len < max_seq_len:
            pad = trimmed.new_zeros(max_seq_len - seq_len, trimmed.size(1))
            trimmed = torch.cat([trimmed, pad], dim=0)
        return trimmed.unsqueeze(0).cpu()

    prompt_embeds = [_encode_one(p) for p in prompts]
    neg_embed = _encode_one(negative_prompt)

    del text_encoder, tokenizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print("[Wan Stage A] Prompt encoding complete; UMT5 unloaded from VRAM.")
    return prompt_embeds, neg_embed


def render_wan_clips(
    prompts: list[str],
    indices: list[int],
    negative_prompt: str = DEFAULT_NEG,
    width: int = 480,
    height: int = 832,
    num_frames: int = 33,
    steps: int = 25,
    guidance_scale: float = 5.0,
    seed_base: int = 42,
) -> dict[int, list[np.ndarray]]:
    """Render specific scene indices using Wan 2.1 (1.3B) in 4-bit within 6 GB VRAM."""
    dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
    target_prompts = [prompts[i] for i in indices]
    p_embeds, neg_embed = encode_prompts_4bit(target_prompts, negative_prompt=negative_prompt, dtype=dtype)

    print(f"[Wan Stage B1] Loading 4-bit WanTransformer3DModel on CUDA ({width}x{height}, {num_frames}f, {steps} steps)...")
    wan_bnb = DiffusersBnB(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=dtype,
        bnb_4bit_use_double_quant=True,
    )
    transformer = WanTransformer3DModel.from_pretrained(
        str(studio_config.WAN_DIR),
        subfolder="transformer",
        quantization_config=wan_bnb,
        device_map={"": 0},
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
        local_files_only=True,
    )
    vae = AutoencoderKLWan.from_pretrained(
        str(studio_config.WAN_DIR),
        subfolder="vae",
        torch_dtype=torch.float16,
        local_files_only=True,
    )
    pipe = WanPipeline.from_pretrained(
        str(studio_config.WAN_DIR),
        text_encoder=None,
        tokenizer=None,
        transformer=transformer,
        vae=vae,
        torch_dtype=dtype,
        local_files_only=True,
    )

    latents_map: dict[int, torch.Tensor] = {}
    for pos, orig_idx in enumerate(indices):
        gen = torch.Generator(device="cpu").manual_seed(seed_base + orig_idx * 17)
        print(f"  Denoising Wan 2.1 clip {pos + 1}/{len(indices)} (scene #{orig_idx + 1})...")
        latents = pipe(
            prompt_embeds=p_embeds[pos].to("cuda"),
            negative_prompt_embeds=neg_embed.to("cuda"),
            width=width,
            height=height,
            num_frames=num_frames,
            num_inference_steps=steps,
            guidance_scale=guidance_scale,
            generator=gen,
            output_type="latent",
        ).frames
        latents_map[orig_idx] = latents.cpu()

    video_processor = pipe.video_processor
    del pipe, transformer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(f"[Wan Stage B2] Decoding {len(indices)} clip(s) with tiled AutoencoderKLWan...")
    vae.enable_tiling()
    vae.enable_slicing()
    vae.to("cuda")
    latents_mean = (
        torch.tensor(vae.config.latents_mean)
        .view(1, vae.config.z_dim, 1, 1, 1)
        .to("cuda", vae.dtype)
    )
    latents_std = 1.0 / torch.tensor(vae.config.latents_std).view(1, vae.config.z_dim, 1, 1, 1).to(
        "cuda", vae.dtype
    )

    rendered: dict[int, list[np.ndarray]] = {}
    with torch.no_grad():
        for orig_idx in indices:
            lat = latents_map[orig_idx].to("cuda", dtype=vae.dtype)
            lat = lat / latents_std + latents_mean
            vid = vae.decode(lat, return_dict=False)[0]
            np_vid = video_processor.postprocess_video(vid, output_type="np")[0]
            rendered[orig_idx] = [(np.clip(fr, 0.0, 1.0) * 255.0).astype(np.uint8) for fr in np_vid]

    del vae, latents_map
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return rendered


def main() -> None:
    parser = argparse.ArgumentParser(description="Test Wan 2.1 (1.3B) single-clip vertical generation.")
    parser.add_argument("--prompt", type=str, required=True)
    parser.add_argument("--width", type=int, default=480)
    parser.add_argument("--height", type=int, default=832)
    parser.add_argument("--frames", type=int, default=33)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--out", type=str, default=str(studio_config.OUTPUTS_DIR / "test_wan_clip.mp4"))
    args = parser.parse_args()

    clips = render_wan_clips(
        prompts=[args.prompt],
        indices=[0],
        width=args.width,
        height=args.height,
        num_frames=args.frames,
        steps=args.steps,
    )
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    iio.imwrite(out_path, np.stack(clips[0], axis=0), fps=16, codec="libx264")
    print(f"Saved Wan test clip -> {out_path} ({len(clips[0])} frames)")


if __name__ == "__main__":
    main()
