"""AI Post-Editor for O:\\drama-auto-studio.

Analyzes an existing episode's title/description with Qwen2.5-1.5B, fetches/generates
matching background music (Freesound CC0 or MusicGen-small), boosts quiet voiceover,
and remuxes cleanly with -c:v copy (zero video re-encoding, < 1 second FFmpeg pass).
"""

import argparse
import json
from pathlib import Path
import re
import subprocess

import cv2
import imageio_ffmpeg

import studio_config  # noqa: F401
import ai_director
import ai_music
import ai_verifier


def find_episode_context(video_path: Path) -> dict:
    """Load title, description, and scenes for an episode from queue or sidecar JSON."""
    stem = video_path.stem
    ctx = {"title": stem.replace("_", " "), "description": "", "scenes": [], "story_id": stem}

    meta_path = video_path.with_suffix(".json")
    if meta_path.exists():
        try:
            m = json.loads(meta_path.read_text(encoding="utf-8"))
            ctx["title"] = m.get("title", ctx["title"])
            ctx["description"] = m.get("description", "")
        except Exception:
            pass

    for ep in ai_director.load_queue():
        if ep.get("file_stem") == stem or ep.get("episode_id") == stem or ep.get("output_path") == str(video_path):
            ctx["title"] = ep.get("title", ctx["title"])
            ctx["description"] = ep.get("description", ctx["description"])
            ctx["scenes"] = ep.get("scenes", [])
            ctx["story_id"] = ep.get("story_id", stem)
            break

    return ctx


def ai_pick_music_direction(ctx: dict) -> dict:
    """Use Qwen2.5-1.5B to choose a music prompt & mix balance from the episode description."""
    scene_lines = " | ".join(s.get("narration", "") for s in ctx.get("scenes", [])[:6])
    director = ai_director.AIDirector()
    try:
        raw = director._chat(
            "You are an AI audio post-production editor for short drama reels. Reply ONLY with valid JSON.",
            (
                f"Episode title: {ctx['title']}\n"
                f"Episode description: {ctx['description']}\n"
                f"Sample lines: {scene_lines}\n\n"
                "Choose the best instrumental background music prompt (2-5 mood keywords, no vocals) "
                "and background music volume (0.08 to 0.22 relative to voice).\n"
                'JSON format: {"music_prompt": "...", "music_volume": 0.14, "reason": "..."}'
            ),
            max_new_tokens=140,
        )
    finally:
        director.unload()

    m = re.search(r"\{.*\}", raw, flags=re.DOTALL)
    if m:
        try:
            parsed = json.loads(m.group(0))
            prompt = str(parsed.get("music_prompt", "")).strip()
            vol = float(parsed.get("music_volume", 0.14))
            reason = str(parsed.get("reason", ""))
            if prompt:
                return {
                    "music_prompt": prompt,
                    "music_volume": max(0.06, min(0.30, vol)),
                    "reason": reason,
                }
        except Exception:
            pass

    return {
        "music_prompt": "dark suspenseful piano mystery",
        "music_volume": 0.14,
        "reason": "Default dramatic mystery score matching episode tone.",
    }


def get_duration_sec(video_path: Path) -> float:
    cap = cv2.VideoCapture(str(video_path))
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return frames / fps


def edit_episode_audio(
    episode_file: str,
    music_prompt: str | None = None,
    music_file: str | None = None,
    music_volume: float | None = None,
    voice_boost: float = 2.0,
) -> Path:
    video_path = Path(episode_file)
    if not video_path.exists():
        video_path = studio_config.EPISODES_DIR / episode_file
    if not video_path.exists():
        raise FileNotFoundError(f"Episode not found: {episode_file}")

    ctx = find_episode_context(video_path)
    print(f"AI Editor inspecting: {ctx['title']}")
    if ctx["description"]:
        print(f"  Description: {ctx['description']}")

    if music_file:
        track_path = Path(music_file)
        if not track_path.exists():
            track_path = studio_config.MUSIC_DIR / music_file
        if not track_path.exists():
            raise FileNotFoundError(f"Music file not found: {music_file}")
        chosen_vol = music_volume if music_volume is not None else 0.14
        print(f"  Using selected music track: {track_path.name} (vol={chosen_vol:.2f})")
    else:
        if music_prompt and music_prompt.strip():
            chosen_prompt = music_prompt.strip()
            chosen_vol = music_volume if music_volume is not None else 0.14
            print(f"  Using custom music prompt: \"{chosen_prompt}\" (vol={chosen_vol:.2f})")
        else:
            ai_plan = ai_pick_music_direction(ctx)
            chosen_prompt = ai_plan["music_prompt"]
            chosen_vol = music_volume if music_volume is not None else ai_plan["music_volume"]
            print(f"  AI Music Director chose: \"{chosen_prompt}\" (vol={chosen_vol:.2f}) — {ai_plan['reason']}")

        track_path = ai_music.generate_music_track(
            chosen_prompt,
            out_name=f"edit_{video_path.stem}",
            duration_sec=12,
        )

    dur = get_duration_sec(video_path)
    tmp_out = video_path.with_name(f"{video_path.stem}_tmp_edit.mp4")
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()

    # Loudness-normalize speech & music (trimming silent intro) with gentle ducking
    filter_complex = ai_music.build_audio_mix_filter(
        total_sec=dur,
        voice_idx=0,
        music_idx=1,
        voice_boost=voice_boost,
        music_volume=chosen_vol,
    )

    cmd = [
        ffmpeg_exe,
        "-y",
        "-i",
        str(video_path),
        "-stream_loop",
        "-1",
        "-i",
        str(track_path),
        "-filter_complex",
        filter_complex,
        "-map",
        "0:v",
        "-map",
        "[aout]",
        "-c:v",
        "copy",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-shortest",
        str(tmp_out),
    ]

    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        if tmp_out.exists():
            tmp_out.unlink()
        raise RuntimeError(f"FFmpeg audio edit failed: {proc.stderr}")

    check = ai_verifier.verify_final_reel(tmp_out)
    if not check.get("ok"):
        tmp_out.unlink(missing_ok=True)
        raise RuntimeError(f"Edited output failed verification: {check}")

    tmp_out.replace(video_path)
    print(f"AI Editor updated {video_path.name} with '{track_path.name}' (voice={voice_boost}x, music={chosen_vol:.2f}).")
    return video_path


def main() -> None:
    parser = argparse.ArgumentParser(description="AI Editor: add mood-matched music & voice boost to an episode.")
    parser.add_argument("--episode", type=str, required=True, help="Episode filename or path under outputs/episodes/.")
    parser.add_argument("--music-prompt", type=str, default=None, help="Optional custom music mood prompt (blank = AI picks).")
    parser.add_argument("--music-file", type=str, default=None, help="Optional existing track in data/music/.")
    parser.add_argument("--music-volume", type=float, default=None, help="Music volume (0.06 to 0.30).")
    parser.add_argument("--voice-boost", type=float, default=2.0, help="Voice loudness multiplier (default 2.0).")
    args = parser.parse_args()

    edit_episode_audio(
        episode_file=args.episode,
        music_prompt=args.music_prompt,
        music_file=args.music_file,
        music_volume=args.music_volume,
        voice_boost=args.voice_boost,
    )


if __name__ == "__main__":
    main()
