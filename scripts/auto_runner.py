"""Daily autonomous runner for O:\\drama-auto-studio (1 episode/day from 15+ episode arcs)."""

import argparse
from datetime import datetime
import json
from pathlib import Path

import studio_config
import ai_director
import episode_producer
import social_poster


def log_msg(msg: str) -> None:
    line = f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line)
    studio_config.ensure_dirs()
    with studio_config.AUTO_LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def run_daily(
    topic: str | None = None,
    episodes_per_story: int = 0,
    clips_per_episode: int = 8,
    voice: str = "auto",
    video_engine: str = "auto",
    steps: int = 26,
    min_score: int = 5,
    max_retries: int = 1,
    skip_upload: bool = False,
) -> Path:
    studio_config.ensure_dirs()
    queue = ai_director.load_queue()
    pending = [ep for ep in queue if ep.get("status") == "pending"]

    if not pending:
        log_msg(f"Queue empty. Asking AI Director to write a {episodes_per_story}-episode series ({clips_per_episode} clips/ep)...")
        series = ai_director.create_series(
            topic=topic,
            num_episodes=episodes_per_story,
            clips_per_episode=clips_per_episode,
        )
        log_msg(f"Created series '{series['bible']['title']}' ({series['total_episodes']} episodes).")
        queue = ai_director.load_queue()
        pending = [ep for ep in queue if ep.get("status") == "pending"]

    ep = pending[0]
    ep_id = ep["episode_id"]
    if not ep.get("scenes"):
        ep = ai_director.ensure_episode_scenes(ep)
        ai_director.save_queue(queue)
    log_msg(f"Starting autonomous production for {ep_id}: {ep['title']} ({len(ep['scenes'])} clips)")

    out_path, report_path = episode_producer.produce_episode(
        episode=ep,
        voice=voice,
        video_engine=video_engine,
        steps=steps,
        min_score=min_score,
        max_retries=max_retries,
        seed=abs(hash(ep_id)) % 100000,
    )

    upload_res = {"skipped": True}
    if not skip_upload:
        upload_res = social_poster.upload_episode(
            video_path=out_path,
            title=ep["title"],
            description=ep["description"],
            tags=ep["tags"],
        )
        log_msg(f"Upload results: {json.dumps(upload_res)}")

    uploaded = any(isinstance(v, dict) and v.get("status") == "uploaded" for v in upload_res.values())
    ep["status"] = "posted" if uploaded else "ready"
    ep["output_path"] = str(out_path)
    ep["report_path"] = str(report_path)
    ep["upload_result"] = upload_res
    ai_director.save_queue(queue)

    log_msg(f"Completed {ep_id} -> {out_path} (status={ep['status']})")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Daily automated 15-episode AI drama producer & verifier.")
    parser.add_argument("--topic", type=str, default=None)
    parser.add_argument("--episodes", type=int, default=0, help="0 = AI decides 15-30 episodes.")
    parser.add_argument("--clips", type=int, default=8)
    parser.add_argument("--voice", type=str, default="auto")
    parser.add_argument("--video-engine", choices=["auto", "wan21", "animatediff"], default="auto")
    parser.add_argument("--steps", type=int, default=26)
    parser.add_argument("--min-score", type=int, default=5)
    parser.add_argument("--max-retries", type=int, default=1)
    parser.add_argument("--skip-upload", action="store_true")
    args = parser.parse_args()

    run_daily(
        topic=args.topic,
        episodes_per_story=args.episodes,
        clips_per_episode=args.clips,
        voice=args.voice,
        video_engine=args.video_engine,
        steps=args.steps,
        min_score=args.min_score,
        max_retries=args.max_retries,
        skip_upload=args.skip_upload,
    )


if __name__ == "__main__":
    main()
