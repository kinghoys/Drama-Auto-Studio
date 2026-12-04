"""Paths and offline configuration for O:\\drama-auto-studio."""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
DIRECTOR_DIR = MODELS_DIR / "qwen25-1.5b"
DIRECTOR_3B_DIR = MODELS_DIR / "qwen25-3b"
VERIFIER_DIR = MODELS_DIR / "qwen2-vl-2b"
MUSICGEN_DIR = MODELS_DIR / "musicgen-small"
WAN_DIR = MODELS_DIR / "wan21-1.3b"

# Reuse already-downloaded video/voice models from O:\local-video-gen if available
SHARED_GEN_MODELS = Path(r"O:\local-video-gen\models")
EPICREALISM_DIR = (
    SHARED_GEN_MODELS / "epicrealism"
    if (SHARED_GEN_MODELS / "epicrealism" / "model_index.json").exists()
    else MODELS_DIR / "epicrealism"
)
SD15_DIR = (
    SHARED_GEN_MODELS / "sd15"
    if (SHARED_GEN_MODELS / "sd15" / "model_index.json").exists()
    else MODELS_DIR / "sd15"
)
ANIMATEDIFF_DIR = (
    SHARED_GEN_MODELS / "animatediff-v1-5-3"
    if (SHARED_GEN_MODELS / "animatediff-v1-5-3" / "config.json").exists()
    else MODELS_DIR / "animatediff-v1-5-3"
)
KOKORO_DIR = (
    SHARED_GEN_MODELS / "kokoro-82m"
    if (SHARED_GEN_MODELS / "kokoro-82m" / "kokoro-v1_0.pth").exists()
    else MODELS_DIR / "kokoro-82m"
)

DATA_DIR = PROJECT_ROOT / "data"
STORIES_DIR = DATA_DIR / "stories"
MUSIC_DIR = DATA_DIR / "music"
QUEUE_FILE = DATA_DIR / "stories_queue.json"
INSPIRATION_FILE = DATA_DIR / "inspiration_notes.json"

OUTPUTS_DIR = PROJECT_ROOT / "outputs"
EPISODES_DIR = OUTPUTS_DIR / "episodes"
REPORTS_DIR = OUTPUTS_DIR / "reports"
CLIPS_CACHE_DIR = OUTPUTS_DIR / "clips_tmp"
AUTO_LOG = OUTPUTS_DIR / "automation.log"

CONFIG_DIR = PROJECT_ROOT / "config"
HF_CACHE_DIR = PROJECT_ROOT / "hf_cache"

os.environ.setdefault("HF_HOME", str(HF_CACHE_DIR))
os.environ.setdefault("HF_HUB_CACHE", str(HF_CACHE_DIR / "hub"))
os.environ.setdefault("TORCH_HOME", str(HF_CACHE_DIR / "torch"))


def ensure_dirs() -> None:
    for d in (
        MODELS_DIR,
        DATA_DIR,
        STORIES_DIR,
        MUSIC_DIR,
        OUTPUTS_DIR,
        EPISODES_DIR,
        REPORTS_DIR,
        CLIPS_CACHE_DIR,
        CONFIG_DIR,
        HF_CACHE_DIR,
    ):
        d.mkdir(parents=True, exist_ok=True)
