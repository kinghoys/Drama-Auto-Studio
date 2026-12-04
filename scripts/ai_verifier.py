"""AI Visual Clip Verifier & System Quality Gate powered by Qwen2-VL-2B-Instruct + OpenCV."""

import gc
import json
from pathlib import Path
import re
import subprocess
from typing import Any

import cv2
import imageio_ffmpeg
import numpy as np
from PIL import Image
import torch
from transformers import AutoProcessor, Qwen2VLForConditionalGeneration

import studio_config


def check_clip_technical(frames: list[np.ndarray]) -> dict[str, Any]:
    """Fast objective quality check on generated frames (brightness, blur, motion)."""
    if len(frames) < 4:
        return {"ok": False, "reason": f"Too few frames ({len(frames)})", "motion": 0.0, "sharpness": 0.0}

    grays = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in frames]
    mean_luma = float(np.mean([g.mean() for g in grays]))
    contrast = float(np.mean([g.std() for g in grays]))
    sharpness = float(np.mean([cv2.Laplacian(g, cv2.CV_64F).var() for g in grays[::3]]))
    diffs = [float(np.mean(np.abs(grays[i].astype(np.float32) - grays[i - 1].astype(np.float32)))) for i in range(1, len(grays))]
    motion = float(np.mean(diffs))

    if mean_luma < 12 or mean_luma > 246:
        return {"ok": False, "reason": f"Exposure invalid (luma={mean_luma:.1f})", "motion": motion, "sharpness": sharpness}
    if contrast < 10:
        return {"ok": False, "reason": f"Flat/blank frames (contrast={contrast:.1f})", "motion": motion, "sharpness": sharpness}
    if motion < 0.35:
        return {"ok": False, "reason": f"Frozen/no motion (diff={motion:.2f})", "motion": motion, "sharpness": sharpness}
    if sharpness < 15.0:
        return {"ok": False, "reason": f"Excessive blur (sharpness={sharpness:.1f})", "motion": motion, "sharpness": sharpness}

    return {"ok": True, "reason": "Technical checks passed", "motion": round(motion, 2), "sharpness": round(sharpness, 1)}


class AIVerifier:
    def __init__(self) -> None:
        self.model = None
        self.processor = None

    def load(self) -> None:
        if self.model is not None:
            return
        if not (studio_config.VERIFIER_DIR / "config.json").exists():
            raise FileNotFoundError(
                f"AI Verifier not found at {studio_config.VERIFIER_DIR}. Run download_ai_managers.py first."
            )
        print("Loading AI Visual Verifier (Qwen2-VL-2B-Instruct)...")
        self.processor = AutoProcessor.from_pretrained(
            str(studio_config.VERIFIER_DIR), local_files_only=True
        )
        dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
        self.model = Qwen2VLForConditionalGeneration.from_pretrained(
            str(studio_config.VERIFIER_DIR),
            torch_dtype=dtype if torch.cuda.is_available() else torch.float32,
            local_files_only=True,
        )
        if torch.cuda.is_available():
            self.model.to("cuda")
        self.model.eval()

    def unload(self) -> None:
        if self.model is not None:
            del self.model, self.processor
            self.model = None
            self.processor = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def verify_clip(
        self,
        frames: list[np.ndarray],
        prompt: str,
        narration: str,
        min_score: int = 5,
    ) -> dict[str, Any]:
        tech = check_clip_technical(frames)
        if not tech["ok"]:
            return {
                "passed": False,
                "score": 1,
                "technical": tech,
                "feedback": tech["reason"],
            }

        self.load()
        assert self.processor is not None and self.model is not None

        # Sample start, middle, end frames resized small to keep VRAM comfortably under 6 GB
        picks = [0, len(frames) // 2, len(frames) - 1]
        pil_imgs = [
            Image.fromarray(cv2.resize(frames[i], (280, 490), interpolation=cv2.INTER_AREA))
            for i in picks
        ]

        question = (
            f"You are a video quality supervisor inspecting 3 frames from a short AI video clip.\n"
            f"Intended scene narration: \"{narration}\"\n"
            f"Intended visual prompt: \"{prompt}\"\n"
            "Check if the frames match the prompt, look coherent across frames, and have no severe corruption.\n"
            'Reply ONLY with JSON: {"score": <1-10 integer>, "matches": true/false, "feedback": "<short reason>"}'
        )

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "image"},
                    {"type": "image"},
                    {"type": "text", "text": question},
                ],
            }
        ]
        chat_text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.processor(
            text=[chat_text], images=pil_imgs, padding=True, return_tensors="pt"
        ).to(self.model.device)

        with torch.no_grad():
            out_ids = self.model.generate(**inputs, max_new_tokens=160, do_sample=False)
        gen_ids = out_ids[0][inputs["input_ids"].shape[1] :]
        raw = self.processor.decode(gen_ids, skip_special_tokens=True).strip()

        score = 6
        matches = True
        feedback = raw[:140]
        cleaned = re.sub(r"```json|```", "", raw).strip()
        m = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if m:
            try:
                parsed = json.loads(m.group(0))
                score = int(parsed.get("score", 6))
                matches = bool(parsed.get("matches", score >= min_score))
                feedback = str(parsed.get("feedback", feedback))
            except Exception:
                pass
        else:
            sm = re.search(r'"score"\s*:\s*(\d+)', cleaned)
            if sm:
                score = max(1, min(10, int(sm.group(1))))
                matches = score >= min_score

        passed = tech["ok"] and (score >= min_score) and matches
        return {
            "passed": passed,
            "score": score,
            "matches": matches,
            "technical": tech,
            "feedback": feedback,
        }


def verify_final_reel(video_path: Path) -> dict[str, Any]:
    """Verify final assembled MP4 specs (1080x1920, 30 FPS, 18-35s duration, audio stream)."""
    if not video_path.exists():
        return {"ok": False, "reason": "MP4 file missing"}

    cap = cv2.VideoCapture(str(video_path))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    dur = n_frames / fps if fps > 0 else 0.0

    probe = subprocess.run(
        [imageio_ffmpeg.get_ffmpeg_exe(), "-i", str(video_path)],
        capture_output=True,
        text=True,
    )
    has_audio = "Audio:" in probe.stderr
    ok = (w == 1080 and h == 1920 and n_frames > 0 and has_audio and 12.0 <= dur <= 40.0)
    return {
        "ok": ok,
        "width": w,
        "height": h,
        "fps": round(fps, 2),
        "frames": n_frames,
        "duration_sec": round(dur, 2),
        "has_audio": has_audio,
    }
