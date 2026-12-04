"""Download the AI Director (Qwen2.5-1.5B-Instruct) and AI Visual Verifier (Qwen2-VL-2B-Instruct) locally."""

import argparse
import shutil
import subprocess
import sys

import studio_config  # noqa: F401 - sets HF_HOME on O:
from huggingface_hub import snapshot_download

DIRECTOR_REPO = "Qwen/Qwen2.5-1.5B-Instruct"
DIRECTOR_3B_REPO = "Qwen/Qwen2.5-3B-Instruct"
VERIFIER_REPO = "Qwen/Qwen2-VL-2B-Instruct"
MUSICGEN_REPO = "facebook/musicgen-small"


def ensure_spacy_en() -> None:
    try:
        import spacy
        spacy.load("en_core_web_sm")
        print("spacy en_core_web_sm already installed.")
    except Exception:
        print("Installing spacy en_core_web_sm for offline Kokoro TTS...")
        subprocess.check_call([sys.executable, "-m", "spacy", "download", "en_core_web_sm"])


def download_all(force: bool = False) -> None:
    studio_config.ensure_dirs()
    ensure_spacy_en()

    if force or not (studio_config.DIRECTOR_DIR / "config.json").exists():
        print(f"Downloading AI Director: {DIRECTOR_REPO} (~2.9 GB)...")
        snapshot_download(
            repo_id=DIRECTOR_REPO,
            local_dir=str(studio_config.DIRECTOR_DIR),
            ignore_patterns=["*.bin", "*.gguf", "*.onnx"],
        )
        print(f"Saved AI Director -> {studio_config.DIRECTOR_DIR}")
    else:
        print(f"AI Director (1.5B) already present at {studio_config.DIRECTOR_DIR}")

    if force or not (studio_config.DIRECTOR_3B_DIR / "config.json").exists():
        print(f"Downloading AI Director (3B): {DIRECTOR_3B_REPO} (~5.75 GB, runs 4-bit in ~2.3 GB VRAM)...")
        snapshot_download(
            repo_id=DIRECTOR_3B_REPO,
            local_dir=str(studio_config.DIRECTOR_3B_DIR),
            ignore_patterns=["*.bin", "*.gguf", "*.onnx"],
        )
        print(f"Saved AI Director (3B) -> {studio_config.DIRECTOR_3B_DIR}")
    else:
        print(f"AI Director (3B) already present at {studio_config.DIRECTOR_3B_DIR}")

    if force or not (studio_config.VERIFIER_DIR / "config.json").exists():
        print(f"Downloading AI Visual Verifier: {VERIFIER_REPO} (~4.1 GB)...")
        snapshot_download(
            repo_id=VERIFIER_REPO,
            local_dir=str(studio_config.VERIFIER_DIR),
            ignore_patterns=["*.bin", "*.gguf", "*.onnx"],
        )
        print(f"Saved AI Visual Verifier -> {studio_config.VERIFIER_DIR}")
    else:
        print(f"AI Visual Verifier already present at {studio_config.VERIFIER_DIR}")

    if force or not (studio_config.MUSICGEN_DIR / "config.json").exists():
        print(f"Downloading AI Music Generator: {MUSICGEN_REPO} (~2.2 GB safetensors)...")
        snapshot_download(
            repo_id=MUSICGEN_REPO,
            local_dir=str(studio_config.MUSICGEN_DIR),
            ignore_patterns=["*.bin", "*.msgpack", "*.h5", "*.ot"],
        )
        print(f"Saved AI Music Generator -> {studio_config.MUSICGEN_DIR}")
    else:
        print(f"AI Music Generator already present at {studio_config.MUSICGEN_DIR}")

    hub_cache = studio_config.HF_CACHE_DIR / "hub"
    if hub_cache.exists():
        shutil.rmtree(hub_cache, ignore_errors=True)
        print("Cleaned temporary download cache.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download AI Director & Verifier models locally.")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    download_all(force=args.force)


if __name__ == "__main__":
    main()
