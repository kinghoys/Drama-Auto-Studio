"""Standalone FastAPI dashboard for O:\\drama-auto-studio on http://127.0.0.1:7870."""

import json
import os
from pathlib import Path
import subprocess
import sys
import threading
from typing import List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import uvicorn

import studio_config
import ai_director

studio_config.ensure_dirs()
SCRIPTS_DIR = studio_config.PROJECT_ROOT / "scripts"
UI_INDEX = studio_config.PROJECT_ROOT / "ui" / "index.html"

app = FastAPI(title="Autonomous Drama Studio")
app.mount("/files/episodes", StaticFiles(directory=str(studio_config.EPISODES_DIR)), name="episodes")


class JobManager:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.running = False
        self.job_type = "idle"
        self.status = "Ready"
        self.exit_code: Optional[int] = None
        self.logs: List[str] = []
        self._proc: Optional[subprocess.Popen] = None

    def start(self, job_type: str, cmd: List[str]) -> None:
        with self._lock:
            if self.running:
                raise HTTPException(status_code=409, detail=f"Job '{self.job_type}' is already running.")
            self.running = True
            self.job_type = job_type
            self.status = "Running..."
            self.exit_code = None
            self.logs = [f"$ {' '.join(cmd)}"]

            env = os.environ.copy()
            env["HF_HOME"] = str(studio_config.HF_CACHE_DIR)
            env["HF_HUB_CACHE"] = str(studio_config.HF_CACHE_DIR / "hub")
            env["TORCH_HOME"] = str(studio_config.HF_CACHE_DIR / "torch")
            env["HF_HUB_OFFLINE"] = "1"
            env["TRANSFORMERS_OFFLINE"] = "1"
            env["PYTHONUNBUFFERED"] = "1"

            threading.Thread(target=self._run, args=(cmd, env), daemon=True).start()

    def _run(self, cmd: List[str], env: dict) -> None:
        try:
            proc = subprocess.Popen(
                cmd,
                cwd=str(studio_config.PROJECT_ROOT),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            with self._lock:
                self._proc = proc
            assert proc.stdout is not None
            for line in proc.stdout:
                txt = line.rstrip("\r\n")
                if txt:
                    with self._lock:
                        self.logs.append(txt)
                        if len(self.logs) > 350:
                            self.logs = self.logs[-350:]
            rc = proc.wait()
            with self._lock:
                self.exit_code = rc
                self.running = False
                self._proc = None
                self.status = "Completed" if rc == 0 else f"Failed (exit code {rc})"
        except Exception as exc:
            with self._lock:
                self.running = False
                self._proc = None
                self.exit_code = -1
                self.status = f"Error: {exc}"
                self.logs.append(f"[ERROR] {exc}")

    def cancel(self) -> bool:
        with self._lock:
            if self._proc and self.running:
                self._proc.terminate()
                self.status = "Cancelled"
                self.logs.append("[Cancelled by user]")
                return True
            return False

    def snapshot(self) -> dict:
        with self._lock:
            return {
                "running": self.running,
                "job_type": self.job_type,
                "status": self.status,
                "exit_code": self.exit_code,
                "logs": list(self.logs),
            }


jobs = JobManager()


class SeriesReq(BaseModel):
    topic: Optional[str] = None
    episodes: int = 0
    clips: int = 8


class RunReq(BaseModel):
    topic: Optional[str] = None
    episodes: int = 0
    clips: int = 8
    voice: str = "auto"
    video_engine: str = "auto"
    steps: int = 26
    min_score: int = 5
    max_retries: int = 1


class SchedReq(BaseModel):
    action: str = "status"
    time: str = "09:00"
    clips: int = 8
    episodes: int = 0


class ChatReq(BaseModel):
    message: str
    history: List[dict] = []


class InspirationReq(BaseModel):
    idea: str


class MusicReq(BaseModel):
    prompt: str
    name: Optional[str] = None
    duration: int = 12


class EditorReq(BaseModel):
    episode: str
    music_prompt: Optional[str] = None
    music_file: Optional[str] = None
    music_volume: Optional[float] = None
    voice_boost: float = 2.0


@app.get("/")
def index() -> FileResponse:
    return FileResponse(UI_INDEX)


@app.get("/api/state")
def get_state() -> dict:
    queue = ai_director.load_queue()
    episodes_mp4 = sorted(
        (p.name for p in studio_config.EPISODES_DIR.iterdir() if p.is_file() and p.suffix.lower() == ".mp4"),
        reverse=True,
    )
    reports = []
    for rp in sorted(studio_config.REPORTS_DIR.glob("*_report.json"), reverse=True)[:15]:
        try:
            reports.append(json.loads(rp.read_text(encoding="utf-8")))
        except Exception:
            pass

    return {
        "director_ready": (studio_config.DIRECTOR_DIR / "config.json").exists(),
        "verifier_ready": (studio_config.VERIFIER_DIR / "config.json").exists(),
        "musicgen_ready": (studio_config.MUSICGEN_DIR / "config.json").exists(),
        "wan_ready": (studio_config.WAN_DIR / "model_index.json").exists(),
        "video_engine_ready": (studio_config.EPICREALISM_DIR / "model_index.json").exists()
        and (studio_config.ANIMATEDIFF_DIR / "config.json").exists()
        and (studio_config.KOKORO_DIR / "kokoro-v1_0.pth").exists(),
        "queue": queue,
        "episodes_urls": [f"/files/episodes/{n}" for n in episodes_mp4[:24]],
        "music_files": sorted(p.name for p in studio_config.MUSIC_DIR.iterdir() if p.is_file()) if studio_config.MUSIC_DIR.exists() else [],
        "inspirations": ai_director.load_inspirations(),
        "reports": reports,
        "job": jobs.snapshot(),
    }


@app.get("/api/job")
def get_job() -> dict:
    return jobs.snapshot()


@app.post("/api/job/cancel")
def cancel_job() -> dict:
    return {"cancelled": jobs.cancel()}


@app.post("/api/series/generate")
def start_series_gen(req: SeriesReq) -> dict:
    ep_arg = 0 if req.episodes <= 0 else max(15, min(30, req.episodes))
    cmd = [
        sys.executable,
        "-u",
        str(SCRIPTS_DIR / "ai_director.py"),
        "--episodes",
        str(ep_arg),
        "--clips",
        str(max(6, min(10, req.clips))),
    ]
    if req.topic and req.topic.strip():
        cmd.extend(["--topic", req.topic.strip()])
    jobs.start("ai_director_series", cmd)
    return {"started": True}


@app.post("/api/auto/run")
def start_auto_run(req: RunReq) -> dict:
    ep_arg = 0 if req.episodes <= 0 else max(15, min(30, req.episodes))
    cmd = [
        sys.executable,
        "-u",
        str(SCRIPTS_DIR / "auto_runner.py"),
        "--episodes",
        str(ep_arg),
        "--clips",
        str(max(6, min(10, req.clips))),
        "--voice",
        req.voice,
        "--video-engine",
        req.video_engine,
        "--steps",
        str(req.steps),
        "--min-score",
        str(req.min_score),
        "--max-retries",
        str(req.max_retries),
    ]
    if req.topic and req.topic.strip():
        cmd.extend(["--topic", req.topic.strip()])
    jobs.start("auto_runner_daily", cmd)
    return {"started": True}


@app.post("/api/scheduler")
def manage_scheduler(req: SchedReq) -> dict:
    if req.action not in {"install", "remove", "status"}:
        raise HTTPException(status_code=400, detail="Invalid action")
    proc = subprocess.run(
        [
            "powershell",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(SCRIPTS_DIR / "setup_scheduler.ps1"),
            "-Action",
            req.action,
            "-Time",
            req.time,
            "-Clips",
            str(req.clips),
            "-Episodes",
            str(req.episodes),
        ],
        capture_output=True,
        text=True,
    )
    return {"ok": proc.returncode == 0, "message": (proc.stdout or proc.stderr).strip()}


@app.post("/api/inspirations")
def add_inspiration(req: InspirationReq) -> dict:
    if not req.idea.strip():
        raise HTTPException(status_code=400, detail="Idea cannot be empty")
    entry = ai_director.save_inspiration(req.idea)
    return {"saved": entry, "inspirations": ai_director.load_inspirations()}


@app.post("/api/music/generate")
def start_music_gen(req: MusicReq) -> dict:
    if not req.prompt.strip():
        raise HTTPException(status_code=400, detail="Music prompt cannot be empty")
    cmd = [
        sys.executable,
        "-u",
        str(SCRIPTS_DIR / "ai_music.py"),
        "--prompt",
        req.prompt.strip(),
        "--duration",
        str(max(6, min(20, req.duration))),
    ]
    if req.name and req.name.strip():
        cmd.extend(["--name", req.name.strip()])
    jobs.start("ai_music_gen", cmd)
    return {"started": True}


@app.post("/api/editor/apply")
def start_editor(req: EditorReq) -> dict:
    if not req.episode.strip():
        raise HTTPException(status_code=400, detail="Choose an episode first.")
    cmd = [
        sys.executable,
        "-u",
        str(SCRIPTS_DIR / "ai_editor.py"),
        "--episode",
        req.episode.strip(),
        "--voice-boost",
        str(max(0.5, min(4.0, req.voice_boost))),
    ]
    if req.music_file and req.music_file.strip():
        cmd.extend(["--music-file", req.music_file.strip()])
    elif req.music_prompt and req.music_prompt.strip():
        cmd.extend(["--music-prompt", req.music_prompt.strip()])
    if req.music_volume is not None:
        cmd.extend(["--music-volume", str(max(0.05, min(0.35, req.music_volume)))])
    jobs.start("ai_editor", cmd)
    return {"started": True}


@app.post("/api/chat")
def chat_manager(req: ChatReq) -> dict:
    if not req.message.strip():
        raise HTTPException(status_code=400, detail="Message cannot be empty")

    queue = ai_director.load_queue()
    pending = [e for e in queue if e.get("status") == "pending"]
    ready = [e for e in queue if e.get("status") in {"ready", "posted"}]
    reports = sorted(studio_config.REPORTS_DIR.glob("*_report.json"), reverse=True)
    latest_rep = ""
    if reports:
        try:
            r = json.loads(reports[0].read_text(encoding="utf-8"))
            latest_rep = f"Latest report: {r.get('title')} (avg score {r.get('avg_clip_score')}/10, passed {r.get('passed_clips')}/{r.get('clips_count')})"
        except Exception:
            pass
    music_count = len([p for p in studio_config.MUSIC_DIR.iterdir() if p.is_file()]) if studio_config.MUSIC_DIR.exists() else 0
    insps = [i.get("idea") for i in ai_director.load_inspirations() if i.get("status") == "pending"]
    snap = jobs.snapshot()

    next_ep_detail = "None (will auto-generate new 15-30 ep series)"
    if pending:
        nep = pending[0]
        scene_lines = "\n".join(
            f"  Scene {i+1}: {s.get('narration', '')} [Visual: {s.get('prompt', '')}]"
            for i, s in enumerate(nep.get("scenes", []))
        )
        next_ep_detail = f"{nep['title']}\n{scene_lines}"

    summary = (
        f"- Active job: {snap['job_type']} ({snap['status']}, running={snap['running']})\n"
        f"- Recent log tail: {' | '.join(snap['logs'][-4:]) if snap['logs'] else 'idle'}\n"
        f"- Episodes ready/posted: {len(ready)} | Episodes pending in queue: {len(pending)}\n"
        f"- Next pending episode script:\n{next_ep_detail}\n"
        f"- {latest_rep or 'No verification reports yet'}\n"
        f"- Background music tracks cached: {music_count}\n"
        f"- Pending user story inspirations: {insps if insps else 'None'}"
    )

    # Use CPU if GPU is currently occupied by a render job so we never OOM
    director = ai_director.AIDirector()
    try:
        reply = director.chat_with_manager(
            user_message=req.message.strip(),
            studio_summary=summary,
            history=req.history,
            force_cpu=snap["running"],
        )
    finally:
        director.unload()

    return {"reply": reply}


if __name__ == "__main__":
    print("Autonomous Drama Studio running at http://127.0.0.1:7870")
    uvicorn.run(app, host="127.0.0.1", port=7870, log_level="warning", access_log=False)
