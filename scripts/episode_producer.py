"""Produces one verified, exact-sync 20-30s episode (6-10 clips) with AI Verification & Auto-Retry."""

import argparse
from datetime import datetime
import gc
import json
import math
from pathlib import Path
import random
import subprocess
import tempfile
from typing import Any
import zlib

import cv2
import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import soundfile as sf
import torch

import studio_config  # noqa: F401 - sets HF_HOME on O:
import ai_director
import ai_music
import ai_verifier
import wan_engine
from diffusers import AnimateDiffPipeline, DDIMScheduler, MotionAdapter
from kokoro import KModel, KPipeline

SAMPLE_RATE = 24000
VIDEO_FPS = 30
SAMPLES_PER_FRAME = SAMPLE_RATE // VIDEO_FPS  # 800 exact samples/frame -> 0 drift

VOICE_LANG = {
    "af_heart": "a",
    "af_bella": "a",
    "am_adam": "a",
    "am_michael": "a",
    "bf_emma": "b",
    "bm_george": "b",
}

DRAMATIC_VOICES = [
    "bm_george",
    "af_bella",
    "am_adam",
    "bf_emma",
    "am_michael",
    "af_heart",
]


def resolve_voice(voice: str, episode: dict[str, Any]) -> str:
    """Pick a distinct narrator voice per series when set to 'auto'."""
    if voice and voice != "auto" and voice in VOICE_LANG:
        return voice
    key = str(episode.get("story_id") or episode.get("title") or episode.get("episode_id") or "drama")
    available = [
        v for v in DRAMATIC_VOICES
        if (studio_config.KOKORO_DIR / "voices" / f"{v}.pt").exists()
    ]
    pool = available or DRAMATIC_VOICES
    return pool[zlib.crc32(key.encode("utf-8")) % len(pool)]


def synthesize_episode_audio(
    scenes: list[dict[str, str]],
    voice: str = "af_heart",
    speed: float = 1.08,
) -> tuple[list[np.ndarray], list[int]]:
    """Synthesize Kokoro voiceover aligned to exact 30 FPS frame boundaries."""
    voice_file = studio_config.KOKORO_DIR / "voices" / f"{voice}.pt"
    if not (studio_config.KOKORO_DIR / "kokoro-v1_0.pth").exists():
        raise FileNotFoundError(f"Kokoro TTS missing at {studio_config.KOKORO_DIR}")
    if not voice_file.exists():
        raise FileNotFoundError(f"Voice file missing: {voice_file}")

    lang_code = VOICE_LANG.get(voice, "a")
    print(f"[Stage 1/5] Generating Kokoro-82M voiceover ({voice}) for {len(scenes)} clips...")
    kmodel = KModel(
        repo_id="hexgrad/Kokoro-82M",
        config=str(studio_config.KOKORO_DIR / "config.json"),
        model=str(studio_config.KOKORO_DIR / "kokoro-v1_0.pth"),
    ).eval()
    kpipe = KPipeline(lang_code=lang_code, repo_id="hexgrad/Kokoro-82M", model=kmodel, device="cpu")

    lead_pad = np.zeros(int(0.08 * SAMPLE_RATE), dtype=np.float32)
    tail_pad = np.zeros(int(0.18 * SAMPLE_RATE), dtype=np.float32)
    min_samples = int(2.0 * SAMPLE_RATE)

    clips: list[np.ndarray] = []
    frame_counts: list[int] = []

    for idx, sc in enumerate(scenes, start=1):
        chunks = []
        for _, _, audio in kpipe(sc["narration"], voice=str(voice_file), speed=speed):
            if audio is not None:
                arr = audio.detach().cpu().numpy() if torch.is_tensor(audio) else np.asarray(audio)
                chunks.append(arr.astype(np.float32))
        spoken = np.concatenate(chunks) if chunks else np.zeros(int(2.0 * SAMPLE_RATE), dtype=np.float32)
        clip = np.concatenate([lead_pad, spoken, tail_pad])
        if len(clip) < min_samples:
            clip = np.concatenate([clip, np.zeros(min_samples - len(clip), dtype=np.float32)])

        rem = len(clip) % SAMPLES_PER_FRAME
        if rem != 0:
            clip = np.concatenate([clip, np.zeros(SAMPLES_PER_FRAME - rem, dtype=np.float32)])

        nf = len(clip) // SAMPLES_PER_FRAME
        clips.append(clip)
        frame_counts.append(nf)
        print(f"  Clip {idx}/{len(scenes)}: {nf / VIDEO_FPS:.2f}s — \"{sc['narration']}\"")

    del kpipe, kmodel
    gc.collect()
    total_s = sum(frame_counts) / VIDEO_FPS
    print(f"  Total episode runtime: {total_s:.2f}s ({len(scenes)} clips)")
    return clips, frame_counts


def render_animatediff_clips(
    scenes: list[dict[str, str]],
    indices: list[int],
    steps: int,
    seed_base: int,
) -> dict[int, list[np.ndarray]]:
    """Render specific scene indices with epiCRealism + AnimateDiff (fits in 6 GB VRAM)."""
    print(f"Rendering {len(indices)} AI video clip(s) with epiCRealism + AnimateDiff...")
    adapter = MotionAdapter.from_pretrained(
        str(studio_config.ANIMATEDIFF_DIR), torch_dtype=torch.float16, local_files_only=True
    )
    pipe = AnimateDiffPipeline.from_pretrained(
        str(studio_config.EPICREALISM_DIR),
        motion_adapter=adapter,
        torch_dtype=torch.float16,
        local_files_only=True,
    )
    pipe.scheduler = DDIMScheduler.from_config(
        pipe.scheduler.config,
        beta_schedule="scaled_linear",
        clip_sample=False,
        timestep_spacing="linspace",
    )
    pipe.vae.enable_slicing()
    pipe.enable_model_cpu_offload()

    neg = "blurry, low quality, distorted, watermark, ugly, deformed, text, words, cartoon, extra limbs"
    rendered: dict[int, list[np.ndarray]] = {}
    for idx in indices:
        gen = torch.Generator(device="cpu").manual_seed(seed_base + idx * 17)
        frames = pipe(
            prompt=scenes[idx]["prompt"],
            negative_prompt=neg,
            num_frames=16,
            width=384,
            height=672,
            num_inference_steps=steps,
            guidance_scale=7.5,
            generator=gen,
        ).frames[0]
        rendered[idx] = [np.array(f) for f in frames]
        print(f"  Rendered clip {idx + 1}/{len(scenes)} (16 frames @ 384x672)")

    del pipe, adapter
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return rendered


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for candidate in (
        r"C:\Windows\Fonts\impact.ttf",
        r"C:\Windows\Fonts\arialbd.ttf",
        r"C:\Windows\Fonts\segoeui.ttf",
        r"C:\Windows\Fonts\arial.ttf",
    ):
        if Path(candidate).exists():
            return ImageFont.truetype(candidate, size=size)
    return ImageFont.load_default()


def _split_chunks(text: str, words_per_chunk: int = 3) -> list[str]:
    words = text.split()
    if not words:
        return []
    out, i = [], 0
    while i < len(words):
        if len(words) - (i + words_per_chunk) == 1:
            out.append(" ".join(words[i:]))
            break
        out.append(" ".join(words[i : i + words_per_chunk]))
        i += words_per_chunk
    return out


def _build_overlay(text: str, badge_text: str | None, width: int = 1080, height: int = 1920) -> np.ndarray:
    overlay = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    if badge_text:
        bf = _load_font(34)
        bb = draw.textbbox((0, 0), badge_text, font=bf)
        bw, bh = bb[2] - bb[0], bb[3] - bb[1]
        draw.rounded_rectangle([54, 110, 54 + bw + 44, 110 + bh + 26], radius=16, fill=(220, 45, 70, 225))
        draw.text((76, 120), badge_text, font=bf, fill=(255, 255, 255, 255))

    if text.strip():
        font = _load_font(62)
        upper = text.upper()
        bb = draw.textbbox((0, 0), upper, font=font)
        tw, th = bb[2] - bb[0], bb[3] - bb[1]
        if tw > width - 120:
            font = _load_font(50)
            bb = draw.textbbox((0, 0), upper, font=font)
            tw, th = bb[2] - bb[0], bb[3] - bb[1]
        x = (width - tw) // 2
        y = int(height * 0.72) - th // 2
        draw.rounded_rectangle([x - 28, y - 18, x + tw + 28, y + th + 20], radius=20, fill=(10, 12, 18, 175))
        for dx in (-3, 0, 3):
            for dy in (-3, 0, 3):
                if dx or dy:
                    draw.text((x + dx, y + dy), upper, font=font, fill=(0, 0, 0, 240))
        draw.text((x, y), upper, font=font, fill=(255, 232, 95, 255))

    return np.array(overlay)


def _sample_forward_frame(upscaled: list[np.ndarray], progress: float, scene_idx: int = 0) -> np.ndarray:
    """Sample crisp AI frame (no ghost double-exposure) with varied 30 FPS camera motion."""
    n = len(upscaled)
    pos = max(0.0, min(float(n - 1), progress * (n - 1)))
    idx = min(n - 1, int(round(pos)))
    frame = upscaled[idx]
    h, w = frame.shape[:2]

    move = scene_idx % 4
    if move == 0:  # Slow push-in
        zoom = 1.0 + 0.05 * progress
        dx, dy = 0.0, 0.0
    elif move == 1:  # Slow pull-out
        zoom = 1.05 - 0.05 * progress
        dx, dy = 0.0, 0.0
    elif move == 2:  # Subtle drift right
        zoom = 1.04
        dx = (progress - 0.5) * w * 0.03
        dy = 0.0
    else:  # Subtle drift left + slight push
        zoom = 1.02 + 0.03 * progress
        dx = (0.5 - progress) * w * 0.03
        dy = 0.0

    mat = np.array(
        [[zoom, 0.0, w * 0.5 * (1.0 - zoom) + dx], [0.0, zoom, h * 0.5 * (1.0 - zoom) + dy]],
        dtype=np.float32,
    )
    return cv2.warpAffine(frame, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def _pick_music() -> Path | None:
    if not studio_config.MUSIC_DIR.exists():
        return None
    tracks = [p for p in studio_config.MUSIC_DIR.iterdir() if p.is_file() and p.suffix.lower() in {".mp3", ".wav", ".m4a", ".ogg"}]
    return random.choice(tracks) if tracks else None


def assemble_episode(
    scenes: list[dict[str, str]],
    clips_frames: list[list[np.ndarray]],
    audio_clips: list[np.ndarray],
    frame_counts: list[int],
    out_path: Path,
    badge_text: str | None,
    bg_music: Path | None = None,
) -> Path:
    print(f"[Stage 5/5] Assembling 1080x1920 @ {VIDEO_FPS} FPS MP4 (exact sync)...")
    out_w, out_h = 1080, 1920
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    bg_music = bg_music or _pick_music()
    crossfade = 5

    with tempfile.TemporaryDirectory() as tmpdir:
        wav_path = Path(tmpdir) / "voice.wav"
        sf.write(str(wav_path), np.concatenate(audio_clips), SAMPLE_RATE)

        cmd = [
            ffmpeg_exe, "-y",
            "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{out_w}x{out_h}", "-r", str(VIDEO_FPS), "-i", "-",
            "-i", str(wav_path),
        ]
        if bg_music:
            total_sec = sum(frame_counts) / VIDEO_FPS
            cmd.extend(["-stream_loop", "-1", "-i", str(bg_music)])
            cmd.extend([
                "-filter_complex",
                ai_music.build_audio_mix_filter(
                    total_sec=total_sec,
                    voice_idx=1,
                    music_idx=2,
                    voice_boost=2.0,
                    music_volume=0.14,
                ),
                "-map", "0:v", "-map", "[aout]",
            ])
        else:
            cmd.extend(["-af", "aresample=24000,loudnorm=I=-16:TP=-1.5:LRA=7,alimiter=limit=0.92", "-map", "0:v", "-map", "1:a"])

        cmd.extend([
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "medium", "-crf", "20",
            "-c:a", "aac", "-b:a", "192k", "-shortest", str(out_path),
        ])

        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        assert proc.stdin is not None
        prev_tail: np.ndarray | None = None

        for scene_idx, (sc, clip_fr, nf) in enumerate(zip(scenes, clips_frames, frame_counts)):
            chunks = _split_chunks(sc["narration"], 3) or [sc["narration"]]
            overlays = [_build_overlay(c, badge_text, out_w, out_h) for c in chunks]
            lead_f = int(0.08 * VIDEO_FPS)
            tail_f = int(0.18 * VIDEO_FPS)
            active_f = max(1, nf - lead_f - tail_f)

            upscaled = [cv2.resize(fr, (out_w, out_h), interpolation=cv2.INTER_LANCZOS4) for fr in clip_fr]
            base_frames = [_sample_forward_frame(upscaled, f / max(1, nf - 1), scene_idx=scene_idx) for f in range(nf)]

            for f in range(nf):
                frame = base_frames[f]
                if prev_tail is not None and f < crossfade:
                    w_cur = (f + 1) / (crossfade + 1)
                    frame = cv2.addWeighted(prev_tail, 1.0 - w_cur, frame, w_cur, 0.0)
                rel = max(0, min(active_f - 1, f - lead_f))
                ov = overlays[min(len(overlays) - 1, int(rel * len(overlays) / active_f))]
                alpha = ov[:, :, 3:4].astype(np.float32) / 255.0
                blended = (frame.astype(np.float32) * (1.0 - alpha) + ov[:, :, :3].astype(np.float32) * alpha).astype(np.uint8)
                proc.stdin.write(blended.tobytes())
            prev_tail = base_frames[-1]

        proc.stdin.close()
        _, err = proc.communicate()
        if proc.returncode != 0:
            raise RuntimeError(f"FFmpeg error: {err.decode(errors='ignore')}")
    return out_path


def produce_episode(
    episode: dict[str, Any],
    voice: str = "auto",
    video_engine: str = "auto",
    steps: int = 26,
    min_score: int = 5,
    max_retries: int = 1,
    seed: int = 42,
) -> tuple[Path, Path]:
    """Run full 5-stage AI-managed production + verification for one episode."""
    studio_config.ensure_dirs()
    ep_id = episode["episode_id"]
    file_stem = episode.get("file_stem") or ep_id
    if file_stem.startswith("series_") and episode.get("title"):
        series_part = episode["title"].split("—")[0].split("- Ep")[0].strip()
        clean_title = ai_director.make_clean_name(series_part)
        file_stem = f"{clean_title}_Ep{int(episode.get('episode', 1)):02d}"
    scenes = episode["scenes"]
    badge = f"EP {episode.get('episode', 1)} / {episode.get('total_episodes', 15)}"
    chosen_voice = resolve_voice(voice, episode)

    if video_engine == "auto":
        engine = "wan21" if (studio_config.WAN_DIR / "model_index.json").exists() else "animatediff"
    else:
        engine = video_engine

    audio_clips, frame_counts = synthesize_episode_audio(scenes, voice=chosen_voice)
    bg_music = ai_music.get_or_create_episode_music(episode)

    def _render_indices(idxs: list[int], s_base: int) -> dict[int, list[np.ndarray]]:
        if engine == "wan21":
            return wan_engine.render_wan_clips(
                prompts=[s["prompt"] for s in scenes],
                indices=idxs,
                width=480,
                height=832,
                num_frames=41,
                steps=max(20, steps),
                seed_base=s_base,
            )
        return render_animatediff_clips(scenes, idxs, steps=steps, seed_base=s_base)

    print(f"[Stage 2/5] Generating initial AI video clips (engine={engine})...")
    clips_map = _render_indices(list(range(len(scenes))), seed)

    print("[Stage 3/5] Running AI Visual Verifier (Qwen2-VL-2B + OpenCV)...")
    verifier = ai_verifier.AIVerifier()
    clip_reports: list[dict[str, Any]] = []
    failed_indices: list[int] = []
    try:
        for i, sc in enumerate(scenes):
            res = verifier.verify_clip(clips_map[i], sc["prompt"], sc["narration"], min_score=min_score)
            res["clip_index"] = i + 1
            res["attempt"] = 1
            clip_reports.append(res)
            status = "PASS" if res["passed"] else "FAIL"
            print(f"  Clip {i + 1}/{len(scenes)}: {status} (score={res['score']}/10) — {res['feedback']}")
            if not res["passed"]:
                failed_indices.append(i)
    finally:
        verifier.unload()

    # Stage 4: Auto-Retry failed clips using AI Director prompt refinement
    if failed_indices and max_retries > 0:
        print(f"[Stage 4/5] Retrying {len(failed_indices)} failed clip(s) with AI Director prompt refinement...")
        director = ai_director.AIDirector()
        try:
            for idx in failed_indices:
                scenes[idx]["prompt"] = director.refine_prompt(
                    scenes[idx]["prompt"], scenes[idx]["narration"], clip_reports[idx]["feedback"]
                )
        finally:
            director.unload()

        retry_clips = _render_indices(failed_indices, seed + 999)
        verifier.load()
        try:
            for idx in failed_indices:
                res2 = verifier.verify_clip(retry_clips[idx], scenes[idx]["prompt"], scenes[idx]["narration"], min_score=min_score)
                res2["clip_index"] = idx + 1
                res2["attempt"] = 2
                if res2["score"] >= clip_reports[idx]["score"]:
                    clips_map[idx] = retry_clips[idx]
                    clip_reports[idx] = res2
                print(f"  Retry Clip {idx + 1}: score={res2['score']}/10 — {res2['feedback']}")
        finally:
            verifier.unload()
    else:
        print("[Stage 4/5] All clips passed verification (no retries needed).")

    out_path = studio_config.EPISODES_DIR / f"{file_stem}.mp4"
    ordered_clips = [clips_map[i] for i in range(len(scenes))]
    assemble_episode(scenes, ordered_clips, audio_clips, frame_counts, out_path, badge_text=badge, bg_music=bg_music)

    reel_check = ai_verifier.verify_final_reel(out_path)
    report = {
        "episode_id": ep_id,
        "file_stem": file_stem,
        "title": episode["title"],
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "clips_count": len(scenes),
        "avg_clip_score": round(sum(r["score"] for r in clip_reports) / max(1, len(clip_reports)), 2),
        "passed_clips": sum(1 for r in clip_reports if r["passed"]),
        "final_reel_check": reel_check,
        "clip_reports": clip_reports,
    }
    report_path = studio_config.REPORTS_DIR / f"{file_stem}_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    meta_path = out_path.with_suffix(".json")
    meta_path.write_text(
        json.dumps(
            {
                "episode_id": ep_id,
                "title": episode["title"],
                "description": episode["description"],
                "tags": episode["tags"],
                "video_path": str(out_path),
                "report_path": str(report_path),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Episode ready: {out_path} | AI avg score: {report['avg_clip_score']}/10 | Final check OK: {reel_check['ok']}")
    return out_path, report_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Produce a specific episode JSON file.")
    parser.add_argument("--episode-json", type=str, required=True)
    parser.add_argument("--voice", type=str, default="auto")
    parser.add_argument("--video-engine", choices=["auto", "wan21", "animatediff"], default="auto")
    parser.add_argument("--steps", type=int, default=26)
    parser.add_argument("--min-score", type=int, default=5)
    parser.add_argument("--max-retries", type=int, default=1)
    args = parser.parse_args()

    ep = json.loads(Path(args.episode_json).read_text(encoding="utf-8"))
    produce_episode(ep, voice=args.voice, video_engine=args.video_engine, steps=args.steps, min_score=args.min_score, max_retries=args.max_retries)


if __name__ == "__main__":
    main()
