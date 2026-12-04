"""Local AI Director powered by Qwen2.5-1.5B-Instruct (100% offline).

Generates cohesive 15+ episode drama series (6-10 short clips per episode, 20-30s runtime)
with persistent character appearances, hooks, cliffhangers, and prompt refinement.
"""

import argparse
from datetime import datetime
import gc
import json
import random
import re
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

import studio_config

FALLBACK_SETTINGS = [
    "a rain-slicked neon city street at midnight",
    "a dimly lit luxury penthouse overlooking the city lights",
    "an empty foggy subway platform late at night",
    "a quiet rooftop under storm clouds and distant thunder",
    "a candlelit vintage study with rain on tall windows",
]


def _extract_json(text: str) -> Any:
    match = re.search(r"(\{.*\}|\[.*\])", text, flags=re.DOTALL)
    if not match:
        return None
    try:
        return json.loads(match.group(1))
    except json.JSONDecodeError:
        return None


def make_clean_name(title: str, max_len: int = 40) -> str:
    """Turn a title like 'Nightfall Shadows' into 'Nightfall_Shadows' for clean filenames."""
    words = re.findall(r"[A-Za-z0-9]+", title)
    slug = "_".join(words)
    if len(slug) > max_len:
        slug = slug[:max_len].rstrip("_")
    return slug or datetime.now().strftime("Drama_%Y%m%d_%H%M")


DARK_ART_STYLE = (
    "stylized noir graphic novel animation, crisp ink linework, dramatic high-contrast rim lighting, "
    "warm amber highlights cutting through moody shadows, subtle ambient motion, vivid cinematic framing"
)

SHOT_DIRECTIONS = [
    "wide establishing shot",
    "over-the-shoulder perspective",
    "dramatic backlit silhouette",
    "close-up detail shot of hands and object",
    "low-angle atmospheric framing",
    "moody side profile in candlelight shadow",
    "high-angle wide view",
    "cinematic medium-wide framing",
]


def _style_prompt(prompt: str, scene_idx: int) -> str:
    """Enforce dark stylized art and varied camera framing without photorealistic face drift."""
    cleaned = re.sub(r"\b(?:INT|EXT)\.\s*[A-Z0-9\s,'-]+-\s*(?:NIGHT|DAY|DUSK|DAWN)\.?\s*", "", prompt)
    cleaned = re.sub(r"\b(photorealistic|hyperrealistic|35mm film still|realistic photo)\b", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(
        r"\bclose[- ]up\s+of\s+[^,.;]{0,90}\bface\b",
        "dramatic side-lit silhouette of figure",
        cleaned,
        flags=re.IGNORECASE,
    )
    if sum(1 for c in cleaned if c.isupper()) > max(12, len(cleaned) * 0.45):
        cleaned = cleaned.lower()
    cleaned = re.sub(r"\s*,\s*,+", ", ", cleaned).strip(" ,.")
    has_shot = re.search(
        r"\b(wide|close[- ]up|silhouette|over[- ]the[- ]shoulder|profile|angle|backlit|overhead|establishing|macro)\b",
        cleaned,
        flags=re.IGNORECASE,
    )
    if not has_shot:
        cleaned = f"{SHOT_DIRECTIONS[scene_idx % len(SHOT_DIRECTIONS)]}, {cleaned}"
    if "noir graphic novel" not in cleaned.lower():
        cleaned = f"{cleaned}, {DARK_ART_STYLE}"
    return cleaned


class AIDirector:
    def __init__(self) -> None:
        self.model = None
        self.tokenizer = None

    def load(self, force_cpu: bool = False) -> None:
        if self.model is not None:
            return

        use_3b = (
            not force_cpu
            and torch.cuda.is_available()
            and (studio_config.DIRECTOR_3B_DIR / "config.json").exists()
        )
        if use_3b:
            print("Loading AI Director (Qwen2.5-3B-Instruct 4-bit on CUDA)...")
            self.tokenizer = AutoTokenizer.from_pretrained(
                str(studio_config.DIRECTOR_3B_DIR), local_files_only=True
            )
            bnb_cfg = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
            )
            self.model = AutoModelForCausalLM.from_pretrained(
                str(studio_config.DIRECTOR_3B_DIR),
                quantization_config=bnb_cfg,
                device_map={"": 0},
                low_cpu_mem_usage=True,
                local_files_only=True,
            )
            self.model.eval()
            return

        if not (studio_config.DIRECTOR_DIR / "config.json").exists():
            raise FileNotFoundError(
                f"AI Director not found at {studio_config.DIRECTOR_DIR}. Run download_ai_managers.py first."
            )
        use_cuda = torch.cuda.is_available() and not force_cpu
        print(f"Loading AI Director (Qwen2.5-1.5B-Instruct on {'CUDA' if use_cuda else 'CPU'})...")
        self.tokenizer = AutoTokenizer.from_pretrained(
            str(studio_config.DIRECTOR_DIR), local_files_only=True
        )
        dtype = torch.float16 if use_cuda else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(
            str(studio_config.DIRECTOR_DIR),
            torch_dtype=dtype,
            local_files_only=True,
        )
        if use_cuda:
            self.model.to("cuda")
        self.model.eval()

    def unload(self) -> None:
        if self.model is not None:
            del self.model, self.tokenizer
            self.model = None
            self.tokenizer = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def _chat(self, system: str, user: str, max_new_tokens: int = 900, force_cpu: bool = False) -> str:
        self.load(force_cpu=force_cpu)
        assert self.tokenizer is not None and self.model is not None
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        prompt = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        with torch.no_grad():
            out_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=0.75,
                top_p=0.9,
            )
        gen_ids = out_ids[0][inputs["input_ids"].shape[1] :]
        return self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()

    def chat_with_manager(
        self,
        user_message: str,
        studio_summary: str,
        history: list[dict[str, str]] | None = None,
        force_cpu: bool = False,
    ) -> str:
        """Interactive manager chat aware of live studio state and user story inspirations."""
        self.load(force_cpu=force_cpu)
        assert self.tokenizer is not None and self.model is not None
        sys_msg = (
            "You are the AI Studio Manager of 'Autonomous Drama Studio' (O:\\drama-auto-studio). "
            "Be concise, helpful, and honest. Use the LIVE STUDIO STATUS below to answer how processes are going, "
            "and help the user brainstorm dramatic 15-30 episode vertical story ideas.\n\n"
            f"LIVE STUDIO STATUS:\n{studio_summary}"
        )
        messages: list[dict[str, str]] = [{"role": "system", "content": sys_msg}]
        for turn in (history or [])[-6:]:
            role = turn.get("role", "user")
            content = str(turn.get("content", "")).strip()
            if role in {"user", "assistant"} and content:
                messages.append({"role": role, "content": content})
        messages.append({"role": "user", "content": user_message})

        prompt = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        with torch.no_grad():
            out_ids = self.model.generate(
                **inputs,
                max_new_tokens=1200,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
            )
        gen_ids = out_ids[0][inputs["input_ids"].shape[1] :]
        return self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()

    def plan_series_bible(self, topic: str | None, num_episodes: int) -> dict:
        topic_str = topic.strip() if topic and topic.strip() else "a mysterious late-night betrayal and hidden inheritance"
        ai_decides = num_episodes <= 0
        count_instruction = (
            "First decide how many episodes (between 15 and 30 inclusive) this suspense story needs to build tension, twists, and a satisfying finale without dragging. Set 'total_episodes' to that integer."
            if ai_decides
            else f"Plan exactly {num_episodes} episodes and set 'total_episodes' to {num_episodes}."
        )
        sys_msg = (
            "You are a hit vertical short-drama showrunner. Return ONLY valid JSON, no extra text."
        )
        user_msg = (
            f"Create a gripping multi-episode mystery/drama series about: {topic_str}.\n"
            f"{count_instruction}\n"
            "Return strict JSON with keys:\n"
            '- "total_episodes": integer (15 to 30)\n'
            '- "title": short catchy series title\n'
            '- "music_prompt": short instrumental background music prompt matching the story mood (no vocals)\n'
            '- "protagonist_name": first name\n'
            '- "protagonist_visual": concise visual description (age, hair, outfit) kept identical across all scenes\n'
            '- "antagonist_visual": concise visual description of rival/stranger\n'
            '- "setting": primary atmospheric setting\n'
            '- "episode_beats": list of short 1-sentence plot beats matching total_episodes (escalating suspense every episode with cliffhangers until the final twist).'
        )
        raw = self._chat(sys_msg, user_msg, max_new_tokens=1600)
        parsed = _extract_json(raw)
        if isinstance(parsed, dict) and isinstance(parsed.get("episode_beats"), list) and parsed["episode_beats"]:
            if ai_decides:
                try:
                    decided = int(parsed.get("total_episodes", len(parsed["episode_beats"])))
                except Exception:
                    decided = len(parsed["episode_beats"])
                target = max(15, min(30, decided))
            else:
                target = max(15, min(30, num_episodes))

            beats = [str(b) for b in parsed["episode_beats"]]
            while len(beats) < target:
                if len(beats) == target - 1:
                    beats.append("The final confrontation reveals the shocking truth behind the entire conspiracy.")
                else:
                    beats.append(f"A dangerous new twist in chapter {len(beats) + 1} deepens the mystery and raises the stakes.")
            parsed["episode_beats"] = beats[:target]
            parsed["total_episodes"] = target
            return parsed

        target = random.randint(15, 30) if ai_decides else max(15, min(30, num_episodes))
        setting = random.choice(FALLBACK_SETTINGS)
        return {
            "total_episodes": target,
            "title": topic_str.title() if topic else "Midnight Shadow Protocol",
            "protagonist_name": "Elena",
            "protagonist_visual": "26-year-old woman with dark wavy hair wearing a charcoal trench coat",
            "antagonist_visual": "tall mysterious man in a black wool coat and silver ring",
            "setting": setting,
            "episode_beats": [
                f"Episode {i}: Elena uncovers clue #{i} inside {setting} that threatens everything."
                for i in range(1, target + 1)
            ],
        }

    def write_episode_scenes(
        self,
        bible: dict,
        ep_num: int,
        total_episodes: int,
        clips_per_episode: int,
    ) -> list[dict[str, str]]:
        beat = bible["episode_beats"][ep_num - 1]
        pro_vis = str(bible.get("protagonist_visual", "woman in a dark trench coat")).strip(" .,;")
        ant_vis = str(bible.get("antagonist_visual", "mysterious man in a black wool coat")).strip(" .,;")
        setting = str(bible.get("setting", "a rainy neon street at midnight")).strip(" .,;")
        pro_name = bible.get("protagonist_name", "Elena")

        sys_msg = (
            "You write high-retention YouTube Shorts / Reels drama scripts in dark stylized noir art style. "
            "Keep each narration line ultra-short (6 to 9 words) so 8-10 clips total 22-28 seconds. "
            "Return ONLY a JSON array."
        )
        user_msg = (
            f"Series: {bible['title']} | Episode {ep_num} of {total_episodes}\n"
            f"Beat: {beat}\n"
            f"Protagonist ({pro_name}) visual: {pro_vis}\n"
            f"Antagonist visual: {ant_vis}\n"
            f"Setting: {setting}\n\n"
            "Write EXACTLY {clips_per_episode} sequential scenes for this episode.\n"
            "Rules:\n"
            "1. Scene 1 MUST be an urgent, shocking hook (no boring weather/morning filler).\n"
            f"2. Scene {clips_per_episode} MUST end on a sharp cliffhanger (or final twist if last episode).\n"
            "3. Every 'narration' MUST be one complete, punchy sentence of 6 to 10 words (never trailing off).\n"
            "4. Visual style MUST be dark atmospheric noir art with subtle ambient motion (rain, candlelight flicker, fog, moving shadows) — avoid photorealistic close-up talking faces.\n"
            "5. Vary cinematography every scene (rotate: wide establishing shot, silhouette, over-the-shoulder, close-up of hands/object/clue, low-angle shadow, side profile). NEVER repeat front-facing portraits.\n"
            "6. NEVER put character proper names, screenplay sluglines (INT./EXT.), ALL-CAPS text, animal gore, or quoted words inside 'prompt'.\n"
            'Return JSON array: [{"narration": "...", "prompt": "..."}, ...]'
        ).replace("{clips_per_episode}", str(clips_per_episode))
        raw = self._chat(sys_msg, user_msg, max_new_tokens=1100)
        parsed = _extract_json(raw)

        style = DARK_ART_STYLE
        first_name = pro_name.split()[0]
        scenes: list[dict[str, str]] = []

        def _parse_items(raw_txt: str) -> None:
            parsed = _extract_json(raw_txt)
            if not isinstance(parsed, list):
                return
            for item in parsed:
                if len(scenes) >= clips_per_episode:
                    break
                if not isinstance(item, dict):
                    continue
                nar = str(item.get("narration", "")).strip()
                nar = re.sub(r"^(?:cliffhanger|hook|scene\s*\d+)\s*:\s*", "", nar, flags=re.IGNORECASE).strip()
                nar = nar.strip("'\"")
                prm = str(item.get("prompt", "")).strip()
                if nar:
                    if len(nar.split()) > 13:
                        first_sent = re.split(r"(?<=[.!?])\s+", nar)[0].strip()
                        nar = first_sent if len(first_sent.split()) >= 4 else nar
                    if not prm:
                        prm = f"{pro_vis} in {setting}, {nar}"
                    else:
                        poss = "her" if any(w in pro_vis.lower() for w in ("woman", "girl", "female", "lady", "she")) else "his"
                        prm = re.sub(r"['\"][^'\"]{1,60}['\"]", "", prm)
                        prm = re.sub(rf"\b{re.escape(pro_name)}'s\b", poss, prm, flags=re.IGNORECASE)
                        prm = re.sub(rf"\b{re.escape(first_name)}'s\b", poss, prm, flags=re.IGNORECASE)
                        prm = re.sub(rf"\b{re.escape(pro_name)}\b", pro_vis, prm, flags=re.IGNORECASE)
                        prm = re.sub(rf"\b{re.escape(first_name)}\b", pro_vis, prm, flags=re.IGNORECASE)
                    prm = _style_prompt(prm, len(scenes))
                    scenes.append({"narration": nar, "prompt": prm})

        _parse_items(raw)
        if len(scenes) < clips_per_episode:
            missing = clips_per_episode - len(scenes)
            follow = self._chat(
                sys_msg,
                f"Continue this episode ({beat}) and write {missing} MORE scenes (JSON array only) ending on a suspense cliffhanger.",
                max_new_tokens=700,
            )
            _parse_items(follow)

        # Pad up to exact clips_per_episode if model returned fewer
        fallback_templates = [
            (f"{pro_name} stared at the sudden shadow ahead.", f"over-the-shoulder shot of {pro_vis} facing a dark doorway in {setting}, {style}"),
            ("Something was terribly wrong tonight.", f"wide atmospheric shot of {setting} in drifting mist and rain, {style}"),
            (f"Footsteps stopped right behind {pro_name}.", f"backlit silhouette of {ant_vis} under flickering streetlamp in {setting}, {style}"),
            ("A hidden message lit up the screen.", f"close-up of gloved hands holding glowing phone in rain at night, {style}"),
            ("Seconds remained before everything changed.", f"moody side profile silhouette of {pro_vis} in flickering candlelight in {setting}, {style}"),
            (f"Follow for episode {ep_num + 1} tomorrow." if ep_num < total_episodes else "The final secret changed everything forever.", f"wide low-angle silhouette walking into dark mist in {setting}, {style}"),
        ]
        idx_fb = 0
        while len(scenes) < clips_per_episode:
            nar, prm = fallback_templates[idx_fb % len(fallback_templates)]
            scenes.append({"narration": nar, "prompt": prm})
            idx_fb += 1

        return scenes[:clips_per_episode]

    def refine_prompt(self, original_prompt: str, narration: str, feedback: str) -> str:
        """Improve a failed clip's visual prompt based on the AI Verifier's critique."""
        sys_msg = "You rewrite text-to-video visual prompts into dark noir graphic-novel art prompts to fix generation failures. Reply with ONLY the improved prompt text."
        user_msg = (
            f"Narration: {narration}\n"
            f"Failed prompt: {original_prompt}\n"
            f"Verifier feedback: {feedback}\n"
            "Rewrite into one clear dark stylized noir art prompt with strong silhouette or environment framing, subtle ambient motion, and NO close-up distorted faces."
        )
        improved = self._chat(sys_msg, user_msg, max_new_tokens=120)
        cleaned = improved.strip().strip('"').splitlines()[0]
        if len(cleaned) < 15:
            return f"wide moody noir graphic novel illustration, {narration}, warm amber rim lighting, subtle drifting atmosphere, {DARK_ART_STYLE}"
        return _style_prompt(cleaned, 0)


def load_queue() -> list[dict]:
    studio_config.ensure_dirs()
    if not studio_config.QUEUE_FILE.exists():
        return []
    return json.loads(studio_config.QUEUE_FILE.read_text(encoding="utf-8-sig"))


def save_queue(queue: list[dict]) -> None:
    studio_config.ensure_dirs()
    studio_config.QUEUE_FILE.write_text(json.dumps(queue, indent=2), encoding="utf-8")


def load_inspirations() -> list[dict]:
    studio_config.ensure_dirs()
    if not studio_config.INSPIRATION_FILE.exists():
        return []
    return json.loads(studio_config.INSPIRATION_FILE.read_text(encoding="utf-8"))


def save_inspiration(idea: str) -> dict:
    notes = load_inspirations()
    entry = {
        "id": datetime.now().strftime("idea_%Y%m%d_%H%M%S"),
        "idea": idea.strip(),
        "status": "pending",
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }
    notes.append(entry)
    studio_config.INSPIRATION_FILE.write_text(json.dumps(notes, indent=2), encoding="utf-8")
    return entry


def consume_next_inspiration() -> str | None:
    notes = load_inspirations()
    for n in notes:
        if n.get("status") == "pending" and n.get("idea"):
            n["status"] = "used"
            studio_config.INSPIRATION_FILE.write_text(json.dumps(notes, indent=2), encoding="utf-8")
            return str(n["idea"])
    return None


def create_series(
    topic: str | None = None,
    num_episodes: int = 0,
    clips_per_episode: int = 8,
    eager_episodes: int = 2,
) -> dict:
    """Create a 15-30 episode drama series, saving the bible and each episode incrementally."""
    clips_per_episode = max(6, min(10, clips_per_episode))
    if not (topic and topic.strip()):
        inspired = consume_next_inspiration()
        if inspired:
            topic = inspired
            print(f"Using saved chat inspiration for new series: '{topic}'")

    director = AIDirector()
    try:
        label = "AI-decided (15-30)" if num_episodes <= 0 else str(max(15, min(30, num_episodes)))
        print(f"AI Director planning {label}-episode series ({clips_per_episode} clips/episode)...")
        bible = director.plan_series_bible(topic=topic, num_episodes=num_episodes)
        target_eps = int(bible["total_episodes"])
        base_slug = make_clean_name(bible.get("title", "Drama_Series"))
        story_id = base_slug
        if (studio_config.STORIES_DIR / f"{story_id}.json").exists():
            story_id = f"{base_slug}_{datetime.now().strftime('%m%d_%H%M')}"
        music_prompt = str(
            bible.get("music_prompt")
            or f"dark suspenseful cinematic underscore, piano and cello, moody drama for {bible['title']}, no vocals"
        )
        print(f"AI Director chose {target_eps} episodes for '{bible['title']}'.")

        episodes = []
        for ep in range(1, target_eps + 1):
            ep_slug = f"{story_id}_Ep{ep:02d}"
            episodes.append(
                {
                    "episode_id": ep_slug,
                    "file_stem": ep_slug,
                    "story_id": story_id,
                    "episode": ep,
                    "total_episodes": target_eps,
                    "clips_per_episode": clips_per_episode,
                    "beat": bible["episode_beats"][ep - 1],
                    "title": f"{bible['title']} — Ep {ep}/{target_eps}",
                    "music_prompt": music_prompt,
                    "description": (
                        f"{bible['title']} (Episode {ep}/{target_eps}). "
                        f"{bible['episode_beats'][ep - 1]} #shorts #reels #drama #mystery"
                    ),
                    "tags": ["shorts", "reels", "drama", "mystery", "story", "aidrama"],
                    "status": "pending",
                    "output_path": None,
                    "report_path": None,
                    "created_at": datetime.now().isoformat(timespec="seconds"),
                    "scenes": [],
                }
            )

        series_doc = {
            "story_id": story_id,
            "bible": bible,
            "total_episodes": target_eps,
            "clips_per_episode": clips_per_episode,
            "episodes": episodes,
        }
        series_file = studio_config.STORIES_DIR / f"{story_id}.json"
        series_file.write_text(json.dumps(series_doc, indent=2), encoding="utf-8")

        queue = load_queue()
        base_idx = len(queue)
        queue.extend(episodes)
        save_queue(queue)

        to_write = target_eps if eager_episodes <= 0 else min(target_eps, eager_episodes)
        for idx in range(to_write):
            ep_num = idx + 1
            print(f"  Writing Episode {ep_num}/{target_eps} scenes...")
            scenes = director.write_episode_scenes(
                bible=bible,
                ep_num=ep_num,
                total_episodes=target_eps,
                clips_per_episode=clips_per_episode,
            )
            episodes[idx]["scenes"] = scenes
            queue[base_idx + idx]["scenes"] = scenes
            series_file.write_text(json.dumps(series_doc, indent=2), encoding="utf-8")
            save_queue(queue)
    finally:
        director.unload()

    print(f"Saved {target_eps}-episode series '{bible['title']}' ({to_write} scripts ready now, rest generated on demand) -> {series_file}")
    return series_doc


def ensure_episode_scenes(episode: dict) -> dict:
    """If an episode in the queue only has its beat, write its scenes on demand using its saved bible."""
    if episode.get("scenes"):
        return episode
    story_id = episode.get("story_id")
    series_file = studio_config.STORIES_DIR / f"{story_id}.json"
    if not series_file.exists():
        raise FileNotFoundError(f"Series bible file not found for {story_id}: {series_file}")
    series_doc = json.loads(series_file.read_text(encoding="utf-8"))
    bible = series_doc["bible"]
    ep_num = int(episode["episode"])
    total_eps = int(episode.get("total_episodes", bible["total_episodes"]))
    clips = int(episode.get("clips_per_episode", series_doc.get("clips_per_episode", 8)))

    director = AIDirector()
    try:
        print(f"AI Director writing scenes on-demand for Episode {ep_num}/{total_eps}...")
        scenes = director.write_episode_scenes(bible, ep_num, total_eps, clips_per_episode=clips)
    finally:
        director.unload()

    episode["scenes"] = scenes
    for item in series_doc.get("episodes", []):
        if item.get("episode_id") == episode.get("episode_id"):
            item["scenes"] = scenes
    series_file.write_text(json.dumps(series_doc, indent=2), encoding="utf-8")
    return episode


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a 15-30 episode drama series using local Qwen2.5 AI Director.")
    parser.add_argument("--topic", type=str, default=None, help="Series topic or premise.")
    parser.add_argument("--episodes", type=int, default=0, help="0 = AI decides 15-30, or fixed 15-30.")
    parser.add_argument("--clips", type=int, default=8, help="Clips per episode (6-10, default 8).")
    parser.add_argument("--eager-episodes", type=int, default=2, help="How many episode scripts to write upfront (0 = all).")
    args = parser.parse_args()
    create_series(topic=args.topic, num_episodes=args.episodes, clips_per_episode=args.clips, eager_episodes=args.eager_episodes)


if __name__ == "__main__":
    main()
