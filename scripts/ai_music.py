"""AI Music Collector & Generator for O:\\drama-auto-studio.

Priority:
  1. Reuse cached series/mood track in data/music/ (.mp3 or .wav)
  2. If freesound_api_key is in config/social_config.json & online, fetch a free CC0 track
  3. Otherwise generate a custom copyright-free track locally with facebook/musicgen-small
"""

import argparse
import gc
import json
from pathlib import Path
import re
import urllib.parse
import urllib.request

import numpy as np
import soundfile as sf
import torch
from transformers import AutoProcessor, MusicgenForConditionalGeneration

import studio_config

MOOD_KEYWORDS = {
    "dark", "suspense", "suspenseful", "mystery", "mysterious", "piano", "cello",
    "violin", "cinematic", "ambient", "thriller", "sad", "emotional", "horror",
    "rain", "dramatic", "epic", "synth", "tension", "noir", "moody",
}


def _slugify(text: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9]+", "_", text.lower()).strip("_")
    return s[:40] or "drama_theme"


def _find_cached_track(stem: str) -> Path | None:
    for ext in (".mp3", ".wav", ".m4a", ".ogg"):
        p = studio_config.MUSIC_DIR / f"{stem}{ext}"
        if p.exists():
            return p
    return None


def _freesound_queries(prompt: str) -> list[str]:
    words = [w.lower() for w in re.findall(r"[a-zA-Z]+", prompt)]
    matched = [w for w in words if w in MOOD_KEYWORDS]
    queries = []
    if len(matched) >= 2:
        queries.append(" ".join(matched[:3]))
    if len(words) <= 4:
        queries.append(" ".join(words))
    queries.append("dark suspense piano")
    queries.append("cinematic ambient")
    # Deduplicate preserving order
    seen = set()
    return [q for q in queries if q and not (q in seen or seen.add(q))]


def _try_freesound_download(prompt: str, out_base: Path) -> Path | None:
    """Fetch a free CC0 track from Freesound using freesound_api_key in config/social_config.json."""
    cfg_path = studio_config.CONFIG_DIR / "social_config.json"
    if not cfg_path.exists():
        return None
    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        api_key = cfg.get("freesound_api_key", "").strip()
        if not api_key:
            return None

        for query in _freesound_queries(prompt):
            params = urllib.parse.urlencode(
                {
                    "query": query,
                    "filter": 'license:"Creative Commons 0" duration:[10 TO 120]',
                    "fields": "id,name,previews,license",
                    "sort": "rating_desc",
                    "page_size": 5,
                    "token": api_key,
                }
            )
            url = f"https://freesound.org/apiv2/search/text/?{params}"
            req = urllib.request.Request(url, headers={"User-Agent": "DramaAutoStudio/1.0"})
            with urllib.request.urlopen(req, timeout=12) as resp:
                data = json.loads(resp.read().decode("utf-8"))

            for item in data.get("results", []):
                previews = item.get("previews", {})
                preview_url = previews.get("preview-hq-mp3") or previews.get("preview-lq-mp3")
                if preview_url:
                    mp3_path = out_base.with_suffix(".mp3")
                    dl_req = urllib.request.Request(preview_url, headers={"User-Agent": "DramaAutoStudio/1.0"})
                    with urllib.request.urlopen(dl_req, timeout=25) as dl_resp:
                        mp3_path.write_bytes(dl_resp.read())
                    print(f"Downloaded free CC0 track '{item.get('name')}' (query='{query}') -> {mp3_path.name}")
                    return mp3_path
    except Exception as exc:
        print(f"Freesound lookup skipped ({exc}); falling back to local MusicGen...")
        return None
    return None


def generate_music_track(
    music_prompt: str,
    out_name: str | None = None,
    duration_sec: int = 12,
) -> Path:
    """Fetch free CC0 online track or generate seamless loopable score locally with MusicGen."""
    studio_config.ensure_dirs()
    slug = _slugify(out_name or music_prompt)
    cached = _find_cached_track(slug)
    if cached is not None:
        return cached

    out_base = studio_config.MUSIC_DIR / slug
    online_path = _try_freesound_download(music_prompt, out_base)
    if online_path is not None:
        return online_path

    if not (studio_config.MUSICGEN_DIR / "config.json").exists():
        raise FileNotFoundError(
            f"MusicGen model not found at {studio_config.MUSICGEN_DIR}. Run download_ai_managers.py first."
        )

    print(f"Generating custom AI background score ({duration_sec}s): \"{music_prompt}\"...")
    processor = AutoProcessor.from_pretrained(str(studio_config.MUSICGEN_DIR), local_files_only=True)
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    model = MusicgenForConditionalGeneration.from_pretrained(
        str(studio_config.MUSICGEN_DIR),
        torch_dtype=dtype,
        local_files_only=True,
    )
    if torch.cuda.is_available():
        model.to("cuda")
    model.eval()

    inputs = processor(text=[music_prompt], padding=True, return_tensors="pt").to(model.device)
    max_tokens = max(256, int(duration_sec * 50))
    with torch.no_grad():
        audio_values = model.generate(**inputs, max_new_tokens=max_tokens, do_sample=True)

    sr = int(getattr(model.config.audio_encoder, "sampling_rate", 32000))
    wav = audio_values[0, 0].detach().cpu().float().numpy()

    fade_n = min(len(wav) // 4, int(0.4 * sr))
    if fade_n > 0:
        ramp = np.linspace(0.0, 1.0, fade_n, dtype=np.float32)
        wav[:fade_n] *= ramp
        wav[-fade_n:] *= ramp[::-1]

    peak = float(np.max(np.abs(wav)))
    if peak > 1e-6:
        wav = (wav / peak) * 0.85

    out_wav = out_base.with_suffix(".wav")
    sf.write(str(out_wav), wav, sr)
    print(f"Saved AI background track -> {out_wav}")

    del model, processor, audio_values
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out_wav


def get_or_create_episode_music(episode: dict) -> Path | None:
    """Pick, download, or generate mood-matched music for an episode."""
    studio_config.ensure_dirs()
    story_id = _slugify(str(episode.get("story_id", "drama")))
    existing = _find_cached_track(story_id)
    if existing is not None:
        return existing

    prompt = str(episode.get("music_prompt") or "").strip()
    if not prompt:
        title = str(episode.get("title", "mystery drama"))
        prompt = f"dark suspenseful cinematic ambient underscore, piano and soft cello, moody drama for {title}, no vocals"

    try:
        return generate_music_track(prompt, out_name=story_id, duration_sec=12)
    except Exception as exc:
        print(f"Music generation fallback check failed: {exc}")
        tracks = [p for p in studio_config.MUSIC_DIR.iterdir() if p.is_file() and p.suffix.lower() in {".wav", ".mp3", ".m4a", ".ogg"}]
        return tracks[0] if tracks else None


def build_audio_mix_filter(
    total_sec: float,
    voice_idx: int = 1,
    music_idx: int = 2,
    voice_boost: float = 2.0,
    music_volume: float = 0.14,
) -> str:
    """Build a normalized FFmpeg filter_complex balancing narration and background music.

    Normalizes voice to ~-16 LUFS and music to ~-26 LUFS after trimming silent intros,
    with gentle voice-triggered ducking so the score stays audible without drowning speech.
    """
    fade_out = max(0.5, total_sec - 1.5)
    v_scale = max(0.25, min(2.5, voice_boost / 2.0))
    m_scale = max(0.25, min(2.5, music_volume / 0.14))
    return (
        f"[{voice_idx}:a]aresample=24000,loudnorm=I=-16:TP=-1.5:LRA=7,"
        f"volume={v_scale:.2f},alimiter=limit=0.92,asplit=2[v][vsc];"
        f"[{music_idx}:a]aresample=24000,silenceremove=start_periods=1:start_duration=0.05:start_threshold=-40dB,"
        f"asetpts=PTS-STARTPTS,loudnorm=I=-26:TP=-5:LRA=8,volume={m_scale:.2f},"
        f"afade=t=in:st=0:d=0.4,afade=t=out:st={fade_out:.2f}:d=1.5[m_pre];"
        f"[m_pre][vsc]sidechaincompress=threshold=0.03:ratio=2.5:attack=40:release=350[m];"
        f"[v][m]amix=inputs=2:duration=first:normalize=0,alimiter=limit=0.95[aout]"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch free CC0 music or generate mood music with MusicGen.")
    parser.add_argument("--prompt", type=str, required=True, help="Music mood prompt.")
    parser.add_argument("--name", type=str, default=None, help="Output track filename stem.")
    parser.add_argument("--duration", type=int, default=12, help="Duration in seconds (for MusicGen).")
    args = parser.parse_args()
    generate_music_track(args.prompt, out_name=args.name, duration_sec=args.duration)


if __name__ == "__main__":
    main()
