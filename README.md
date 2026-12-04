# Autonomous Drama Studio (`Drama-Auto-Studio`)

An offline-first, zero-cost (**\$0 API fees**) autonomous AI short-drama studio that writes **15–30 episode serialized mystery/drama arcs**, synthesizes neural narration and loudness-balanced background scores, renders vertical **9:16** AI video clips (`480×832` upscaled to **`1080×1920 @ 30 FPS`**), verifies every clip with a vision-language critic (auto-retrying failures), and optionally schedules daily uploads to YouTube Shorts & Instagram Reels.

Engineered specifically to run comfortably on consumer laptops with **6 GB NVIDIA VRAM + 16 GB System RAM** via strict stage-by-stage GPU unloading and **4-bit NF4 quantization**.

---

## Key Capabilities

- **AI Showrunner & Scriptwriter (`Qwen2.5-3B-Instruct` 4-bit / `Qwen2.5-1.5B` CPU fallback):** Plans multi-episode series bibles (`15–30` episodes), maintains character/setting continuity, crafts `6–10` punchy scenes (`20–30s` total) per episode, and enforces **dark stylized noir graphic-novel art** + rotating camera angles (`wide establishing`, `over-the-shoulder`, `backlit silhouette`, `low-angle`, `side profile`, `object/hand close-up`).
- **Two-Stage Low-VRAM Video Engine (`Wan 2.1 1.3B` 4-bit + `AnimateDiff / epiCRealism` fallback):**
  - **Stage A:** 4-bit `UMT5` encodes all scene prompts → unloads to 0 MB VRAM.
  - **Stage B1:** 4-bit `WanTransformer3DModel` denoises `41` native frames (`26` default steps) to latents → unloads transformer.
  - **Stage B2:** Tiled & sliced `AutoencoderKLWan` decodes latents safely without OOM.
- **Zero-Drift Narration (`Kokoro-82M`):** 24 kHz TTS padded strictly to **800 samples per 30 FPS frame** (`24000 / 30`) so audio/video stay sample-accurate across cuts, with automatic per-series voice rotation across `bm_george`, `af_bella`, `am_adam`, `bf_emma`, `am_michael`, and `af_heart`.
- **Smart Background Music & Broadcast Audio Mix (`Freesound CC0` + `MusicGen-small` + `FFmpeg`):**
  - Fetches free CC0 tracks via Freesound (when configured) or generates seamless instrumental loops offline with `facebook/musicgen-small`.
  - Strips leading track silence (`silenceremove`), loudness-normalizes narration (`-16 LUFS`) and music (`-26 LUFS`), and applies voice-triggered ducking (`sidechaincompress`).
- **Automated AI Quality Gate (`Qwen2-VL-2B-Instruct` + OpenCV):** Checks exposure, contrast, sharpness, motion (`diff >= 0.35`), and prompt/narration alignment; refines prompts and retries failed clips automatically.
- **FastAPI Studio Dashboard (`127.0.0.1:7870`) & Windows Daily Automation:** Trigger episodes, chat with the AI Studio Manager, remix audio on existing MP4s via `ai_editor.py`, inspect verifier reports, and manage a Windows Task Scheduler daily job.

---

## Architecture & Pipeline

```mermaid
flowchart LR
    A["Qwen2.5-3B Director<br/>Series Bible + 8 Scenes"] --> B["Kokoro-82M TTS<br/>24 kHz Exact Frame Sync"]
    A --> C["AI Music<br/>Freesound CC0 / MusicGen"]
    A --> D["Wan 2.1 1.3B (4-bit)<br/>or AnimateDiff + epiCRealism"]
    D --> E["Qwen2-VL-2B + OpenCV<br/>Quality Gate (1-10 Score)"]
    E -->|Score < min_score| F["AI Prompt Refinement<br/>+ Auto-Retry"]
    F --> D
    E -->|Pass| G["FFmpeg Assembly<br/>1080x1920 @ 30 FPS<br/>Loudnorm + Sidechain Ducking"]
    B --> G
    C --> G
    G --> H["MP4 + JSON Report<br/>+ Optional YT/IG Upload"]
```

---

## Hardware & Software Requirements

| Component | Tested / Recommended Spec |
| :--- | :--- |
| **OS** | Windows 10 / 11 (x64) |
| **GPU** | NVIDIA RTX GPU with **6 GB+ VRAM** (tested on RTX 4050 Laptop `6141 MiB`) |
| **RAM** | **16 GB+** System RAM |
| **Python** | Python **3.11.x** |
| **Disk Space** | ~30–40 GB free for local AI model weights & outputs |
| **FFmpeg** | Bundled automatically via `imageio-ffmpeg` (no separate PATH install needed) |

---

## Step-by-Step Setup

### 1. Clone the Repository

```powershell
git clone https://github.com/kinghoys/Drama-Auto-Studio.git
cd Drama-Auto-Studio
```

> **Windows Path Note:** `scripts/studio_config.py`, `drama-auto-studio.bat`, and `scripts/setup_scheduler.ps1` default `PROJECT_ROOT` dynamically from the script location (`studio_config.py`), while `drama-auto-studio.bat` and `setup_scheduler.ps1` reference `O:\drama-auto-studio`. If you clone to a different drive/folder, update `PROJ=` in `drama-auto-studio.bat` and `$PythonExe` / `$ScriptPath` in `scripts/setup_scheduler.ps1`.

### 2. Create Virtual Environment & Install Dependencies

```powershell
# Create and activate Python 3.11 virtual environment
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1

# 1) Install PyTorch with CUDA 12.1 first
python -m pip install --upgrade pip
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121

# 2) Install studio & AI dependencies
pip install -r requirements.txt

# 3) Install spaCy English pipeline required by Kokoro TTS
python -m spacy download en_core_web_sm
```

### 3. Download Local AI Models

First, download the AI Director (`Qwen2.5-1.5B` & `Qwen2.5-3B`), AI Visual Verifier (`Qwen2-VL-2B`), and local `MusicGen-small`:

```powershell
python scripts\download_ai_managers.py
```

Next, download the **Wan 2.1 (1.3B)** video model and **Kokoro-82M** TTS model into `models/` (or place shared weights in `O:\local-video-gen\models\` as checked by `scripts/studio_config.py`):

```powershell
python -c "from huggingface_hub import snapshot_download; snapshot_download('Wan-AI/Wan2.1-T2V-1.3B-Diffusers', local_dir='models/wan21-1.3b'); snapshot_download('hexgrad/Kokoro-82M', local_dir='models/kokoro-82m')"
```

*(Optional — for fast stylized fallback via `--video-engine animatediff`)* download **epiCRealism** and **AnimateDiff Motion Adapter**:

```powershell
python -c "from huggingface_hub import snapshot_download; snapshot_download('emilianJR/epiCRealism', local_dir='models/epicrealism', ignore_patterns=['*.ckpt']); snapshot_download('guoyww/animatediff-motion-adapter-v1-5-3', local_dir='models/animatediff-v1-5-3')"
```

<details>
<summary>Expected <code>models/</code> directory layout</summary>

```text
models/
├── qwen25-3b/          # Qwen/Qwen2.5-3B-Instruct (primary CUDA 4-bit AI Director)
├── qwen25-1.5b/        # Qwen/Qwen2.5-1.5B-Instruct (CPU chat fallback)
├── qwen2-vl-2b/        # Qwen/Qwen2-VL-2B-Instruct (AI Visual Verifier)
├── musicgen-small/     # facebook/musicgen-small (offline fallback music)
├── wan21-1.3b/         # Wan-AI/Wan2.1-T2V-1.3B-Diffusers (9:16 AI video engine)
├── kokoro-82m/         # hexgrad/Kokoro-82M (kokoro-v1_0.pth + voices/*.pt)
├── epicrealism/        # Optional (for --video-engine animatediff)
└── animatediff-v1-5-3/ # Optional (for --video-engine animatediff)
```

</details>

### 4. Configure Music & Optional Social Uploads

Copy the sanitized template to create your local `config/social_config.json` (this file is git-ignored so credentials are never committed):

```powershell
Copy-Item config\social_config.example.json config\social_config.json
```

Edit `config\social_config.json`:
- **`freesound_api_key` *(recommended, free)*:** Register at [freesound.org](https://freesound.org/apiv2/apply/) to auto-download CC0 background tracks matched to each series mood. If left blank or offline, the studio automatically falls back to `musicgen-small`.
- **`youtube`:** Set `"enabled": true`, drop your Google OAuth Desktop client JSON at `config\youtube_client_secret.json`, and run once interactively to cache `youtube_token.json`.
- **`instagram`:** Set `"enabled": true`, provide `ig_user_id`, `access_token`, and a public HTTPS `public_base_url` hosting the rendered MP4.

---

## Usage

### Launch the Web Studio Dashboard

Start the FastAPI dashboard on `http://127.0.0.1:7870/`:

```powershell
# Option A: Windows one-click launcher (runs offline with local caches)
.\drama-auto-studio.bat

# Option B: Direct Python launch (offline mode recommended once models are downloaded)
$env:HF_HOME = "$PWD\hf_cache"
$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"
.\.venv\Scripts\python.exe scripts\studio_ui.py
```

Open **`http://127.0.0.1:7870/`** in your browser to:
- **Daily Auto Producer:** Generate a new 15–30 episode series or produce the next queued episode with one click.
- **AI Editor (Add Music):** Remix any produced MP4 with a Freesound/MusicGen track or existing audio file in `data/music/` using `< 1s` video stream copy (`-c:v copy`) + loudness normalization.
- **Chat with AI Manager:** Brainstorm series ideas and inspect live studio status (uses CPU automatically while GPU renders are active).
- **Queue / Reports / Episodes:** Track upcoming episodes, view `Qwen2-VL-2B` clip verification scores, and preview rendered vertical reels.

---

### CLI Workflows

```powershell
# 1. Produce the next queued episode (auto-creates a 15-30 ep series if queue is empty)
.\.venv\Scripts\python.exe scripts\auto_runner.py --clips 8 --voice auto --steps 26 --skip-upload

# 2. Pre-generate only a new 20-episode series bible + first 2 episode scripts
.\.venv\Scripts\python.exe scripts\ai_director.py --topic "hidden inheritance inside a foggy coastal lighthouse" --episodes 20 --clips 8 --eager-episodes 2

# 3. Remix an existing episode with normalized background music (no video re-encode)
.\.venv\Scripts\python.exe scripts\ai_editor.py --episode Echoes_of_Midnight_Ep01.mp4 --music-file echoes_of_midnight.mp3

# 4. Generate or fetch a standalone mood track
.\.venv\Scripts\python.exe scripts\ai_music.py --prompt "dark suspenseful piano and cello" --name midnight_theme --duration 12

# 5. Test a single 9:16 Wan 2.1 clip directly
.\.venv\Scripts\python.exe scripts\wan_engine.py --prompt "wide shot of lantern-lit stone alley in rain, stylized noir graphic novel art" --frames 41 --steps 26
```

### Windows Daily Task Scheduler (Autonomous 1 Episode / Day)

Register a daily scheduled task via PowerShell (or from the **Daily Auto Producer** UI tab):

```powershell
# Install daily schedule at 09:00
powershell -ExecutionPolicy Bypass -File scripts\setup_scheduler.ps1 -Action install -Time "09:00" -Clips 8 -Episodes 0

# Check status / Remove
powershell -ExecutionPolicy Bypass -File scripts\setup_scheduler.ps1 -Action status
powershell -ExecutionPolicy Bypass -File scripts\setup_scheduler.ps1 -Action remove
```

---

## Audio & Cinematography Engineering Details

- **Why `41` Wan 2.1 Frames?** Wan 2.1's 3D VAE requires `4k + 1` frames (`33`, `41`, `49`, ...). At 16 FPS, **`41` frames = `2.56s`**, matching `6–10` word voice lines nearly 1:1 without slow-motion ghosting. Higher counts (`49+`) increase temporal attention cost substantially for minimal visual gain on a `1.3B` model.
- **No Ghost-Blur Blending:** `_sample_forward_frame` in `scripts/episode_producer.py` avoids linear `cv2.addWeighted` double-exposures and pairs crisp frame sampling with alternating 30 FPS camera moves (push-in, pull-out, horizontal pan).
- **Audio Normalization (`ai_music.build_audio_mix_filter`):**
  1. `silenceremove` trims quiet leading intros on downloaded tracks.
  2. `loudnorm` brings narration to `-16 LUFS` and music to `-26 LUFS`.
  3. `sidechaincompress` gently ducks music under active speech so background scores stay clearly audible (`~10–13 dB` below voice peaks) without overpowering dialogue.

---

## Repository Structure

```text
Drama-Auto-Studio/
├── drama-auto-studio.bat         # Windows launcher (starts FastAPI UI on :7870)
├── requirements.txt              # Pinned/tested Python dependencies
├── config/
│   └── social_config.example.json # Template for Freesound / YouTube / Instagram keys
├── scripts/
│   ├── studio_config.py          # Paths, model directory resolution, offline env setup
│   ├── ai_director.py            # Qwen2.5 series showrunner, scene writer & prompt refiner
│   ├── wan_engine.py             # Two-stage 4-bit Wan 2.1 1.3B (480x832) renderer
│   ├── ai_music.py               # Freesound CC0 fetcher, MusicGen-small & FFmpeg mix builder
│   ├── ai_verifier.py            # OpenCV technical gate + Qwen2-VL-2B semantic critic
│   ├── episode_producer.py       # Kokoro 30 FPS exact-sync TTS, video render, retry & MP4 mux
│   ├── ai_editor.py              # Instant (-c:v copy) post-production audio remixer
│   ├── auto_runner.py            # End-to-end daily automation entrypoint
│   ├── social_poster.py          # Optional YouTube Shorts & Instagram Reels uploader
│   ├── studio_ui.py              # FastAPI server & JobManager
│   ├── download_ai_managers.py   # Helper to download Qwen + MusicGen + spaCy models
│   └── setup_scheduler.ps1       # Windows Task Scheduler installer/remover
└── ui/
    └── index.html                # Single-page dark dashboard
```

---

## Troubleshooting

| Symptom | Cause / Fix |
| :--- | :--- |
| **`HF_HUB_OFFLINE` lookup error** | Make sure `scripts\download_ai_managers.py` and the `Wan2.1` + `Kokoro-82M` downloads completed while online before launching `drama-auto-studio.bat`. |
| **Slow rendering (~7–8 min/clip)** | Normal on 6 GB VRAM when `41`-frame Wan 2.1 spills ~1.7 GB into shared system RAM (`7856 MiB` peak). Switch `--video-engine animatediff` for faster stylized renders if needed. |
| **Verifier fails with low contrast/motion** | Avoid overly dim fog-only prompts; keep high-contrast lighting cues (warm highlights, rim light, flickering candle/lantern) in `DARK_ART_STYLE`. |
| **Port `7870` already in use** | Check running Python processes (`netstat -ano \| findstr :7870`) and terminate any previous `studio_ui.py` instance before relaunching. |
