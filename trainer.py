import asyncio
import json
import logging
import random
import re
import time
from pathlib import Path
from typing import Any
from urllib.parse import quote

import requests
from PIL import Image, ImageDraw

from agent import AgentResponse, DazAgent
from config import Config
from memory import MemoryStore

logger = logging.getLogger("Daz.trainer")

TRAINING_CATEGORIES = (
    "hinglish_chat",
    "vision_image",
    "voice_audio",
    "web_search",
    "python_code",
    "group_admin",
)

_FALLBACK_PROMPTS: dict[str, list[str]] = {
    "hinglish_chat": [
        "Daz, group me kitne members hain aur group ka naam kya hai?",
        "Daz hello, aaj ka din kaisa chal raha hai? Short Hinglish me batao.",
        "Daz, is group ki profile photo lagi hai kya? Check karke batao.",
    ],
    "web_search": [
        "Daz, search the web and tell me the latest Python stable release version in 1-2 lines.",
        "Daz, web search karke batao Telegram Bot API ka latest major feature kya hai.",
    ],
    "python_code": [
        "Daz, run python to calculate the sum of all prime numbers under 100 and tell me the result.",
        "Daz, python se check karo 2^20 + 1337 kitna hota hai.",
    ],
    "group_admin": [
        "Daz, check the current group details (title and member count) using telegram_api getChat.",
        "Daz, create a temporary invite link for this group limited to 1 user for 1 hour.",
    ],
}


class TrainerBot:
    """Autonomous 'agent one' trainer bot that tests Daz at random intervals and evolves its learnings."""

    def __init__(self, config: Config, memory: MemoryStore, agent: DazAgent) -> None:
        self.config = config
        self.memory = memory
        self.agent = agent
        self._running = False
        self._busy = False
        self._next_run_at: float = 0.0
        self._last_run_at: float = 0.0
        self._last_summary: str = "Not run yet."

    def get_trainer_token(self) -> str:
        saved = self.memory.recall("_trainer_bot_token").get("_trainer_bot_token")
        return (str(saved).strip() if saved else "") or self.config.trainer_bot_token

    def get_training_chat_id(self) -> int | None:
        saved = self.memory.recall("_training_chat_id").get("_training_chat_id")
        if saved and str(saved).lstrip("-").isdigit():
            return int(str(saved))
        return self.config.training_chat_id

    def is_enabled(self) -> bool:
        saved = self.memory.recall("_training_enabled").get("_training_enabled")
        if saved is not None:
            return str(saved) == "1"
        return bool(self.get_trainer_token() and self.get_training_chat_id() and self.config.train_auto_start)

    def set_enabled(self, enabled: bool) -> None:
        self.memory.remember("_training_enabled", "1" if enabled else "0")

    def set_training_chat(self, chat_id: int) -> None:
        self.memory.remember("_training_chat_id", str(int(chat_id)))

    def get_status(self) -> dict[str, Any]:
        stats = self.memory.get_training_stats()
        eta_sec = max(0, int(self._next_run_at - time.time())) if self._next_run_at > time.time() else 0
        return {
            "enabled": self.is_enabled(),
            "trainer_token_configured": bool(self.get_trainer_token()),
            "training_chat_id": self.get_training_chat_id(),
            "timing_mode": "organic_random (8s-15m bursts & pauses)",
            "next_run_in_sec": eta_sec,
            "last_summary": self._last_summary,
            "stats": stats,
        }

    def _tg_call(self, token: str, method: str, data: dict[str, Any] | None = None, files: dict[str, Any] | None = None) -> dict[str, Any]:
        url = f"https://api.telegram.org/bot{token}/{method}"
        last_err = "unknown error"
        for attempt in range(2):
            try:
                if files:
                    for fh in files.values():
                        if hasattr(fh, "seek"):
                            fh.seek(0)
                    resp = requests.post(url, data=data or {}, files=files, timeout=30)
                else:
                    resp = requests.post(url, json=data or {}, timeout=30)
                res = resp.json()
                if not res.get("ok"):
                    logger.warning("Telegram %s failed (attempt %d): %s", method, attempt + 1, res)
                return res
            except Exception as exc:
                last_err = str(exc)
                logger.warning("Telegram %s exception (attempt %d): %s", method, attempt + 1, exc)
                if attempt == 0:
                    time.sleep(1.0)
        return {"ok": False, "description": last_err}

    def _pick_category(self) -> str:
        stats = self.memory.get_training_stats().get("by_category", {})
        weights: list[float] = []
        for cat in TRAINING_CATEGORIES:
            info = stats.get(cat)
            if not info:
                weights.append(3.0)
            else:
                avg = float(info.get("avg_score") or 5.0)
                weights.append(max(0.5, 11.0 - avg))
        return random.choices(TRAINING_CATEGORIES, weights=weights, k=1)[0]

    def _generate_test_image(self) -> tuple[Path, str, str]:
        """Create a fresh synthetic test image and expected description."""
        variant = random.choice(["split_colors", "ocr_code", "shapes"])
        fname = f"train_img_{int(time.time())}_{random.randint(100, 999)}.jpg"
        out_path = self.config.workspace_dir / fname

        if variant == "split_colors":
            palette = [
                ("red", (225, 35, 35)),
                ("blue", (30, 90, 235)),
                ("green", (35, 175, 70)),
                ("yellow", (240, 210, 30)),
                ("purple", (145, 50, 200)),
            ]
            top_name, top_rgb = random.choice(palette)
            bot_name, bot_rgb = random.choice([p for p in palette if p[0] != top_name])
            img = Image.new("RGB", (640, 480), top_rgb)
            draw = ImageDraw.Draw(img)
            draw.rectangle([0, 240, 640, 480], fill=bot_rgb)
            img.save(out_path, "JPEG", quality=92)
            prompt = random.choice([
                "Daz, is photo me kaunse colors dikh rahe hain? Upar aur neeche alag batao.",
                "Daz, what colors are in this image from top to bottom?",
            ])
            expected = f"Top half is {top_name}, bottom half is {bot_name}."
            return out_path, prompt, expected

        if variant == "ocr_code":
            code = f"DAZ-{random.randint(100, 999)}"
            word = random.choice(["STATUS: ONLINE", "VIP ACCESS", "CHECKPOINT", "ALERT LEVEL 2"])
            img = Image.new("RGB", (640, 320), (20, 24, 34))
            draw = ImageDraw.Draw(img)
            draw.rectangle([20, 20, 620, 300], outline=(80, 200, 255), width=4)
            draw.text((80, 100), word, fill=(255, 255, 255))
            draw.text((80, 175), f"CODE: {code}", fill=(100, 255, 160))
            img.save(out_path, "JPEG", quality=92)
            prompt = "Daz, is photo me jo text aur code likha hai wo read karke batao."
            expected = f"Text shows '{word}' and 'CODE: {code}'."
            return out_path, prompt, expected

        # shapes
        img = Image.new("RGB", (640, 480), (245, 245, 248))
        draw = ImageDraw.Draw(img)
        draw.ellipse([70, 120, 250, 300], fill=(230, 50, 50))
        draw.rectangle([340, 120, 540, 320], fill=(40, 110, 230))
        img.save(out_path, "JPEG", quality=92)
        prompt = "Daz, what shapes and colors do you see in this picture?"
        expected = "A red circle on the left and a blue square/rectangle on the right."
        return out_path, prompt, expected

    def _generate_test_voice(self) -> tuple[Path | None, str, str]:
        """Generate a short spoken audio clip via Google Translate TTS for voice testing."""
        spoken_tasks = [
            ("Hey Daz, what is fifteen multiplied by twelve? Reply in one short line.", "15 * 12 = 180"),
            ("Daz, tell me the capital of Japan and one fun fact in one sentence.", "Tokyo, Japan"),
            ("Hey Daz, if I have three apples and buy seven more, how many do I have?", "10 apples"),
        ]
        spoken_text, expected = random.choice(spoken_tasks)
        fname = f"train_voice_{int(time.time())}_{random.randint(100, 999)}.mp3"
        out_path = self.config.workspace_dir / fname
        try:
            url = f"https://translate.google.com/translate_tts?ie=UTF-8&client=tw-ob&tl=en&q={quote(spoken_text)}"
            resp = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=15)
            if resp.status_code == 200 and len(resp.content) > 500:
                out_path.write_bytes(resp.content)
                return out_path, spoken_text, expected
        except Exception as exc:
            logger.warning("TTS generation failed: %s", exc)
        return None, spoken_text, expected

    def _generate_text_challenge(self, category: str) -> tuple[str, str]:
        provider = self.agent._get_active_provider()
        system = (
            "You are Agent One, a human-like QA trainer testing a Telegram AI bot named Daz.\n"
            "Generate ONE realistic, concise test message (1-2 sentences) for Daz in category: "
            f"'{category}'. Mix casual Hinglish or English naturally. "
            "Output ONLY JSON: {\"prompt\": \"...\", \"expected\": \"...\"}"
        )
        try:
            resp = self.agent.llm.generate(
                provider=provider,
                system_prompt=system,
                messages=[{"role": "user", "content": f"Generate a fresh {category} test prompt for Daz."}],
                tool_schemas=[],
            )
            m = re.search(r"\{[\s\S]*\}", resp.text or "")
            if m:
                data = json.loads(m.group(0))
                p = str(data.get("prompt") or "").strip()
                exp = str(data.get("expected") or "").strip()
                if p:
                    if "daz" not in p.lower():
                        p = f"Daz, {p}"
                    return p, exp or "Accurate, concise, tool-grounded answer."
        except Exception as exc:
            logger.warning("LLM challenge generation fallback for %s: %s", category, exc)

        p = random.choice(_FALLBACK_PROMPTS.get(category, _FALLBACK_PROMPTS["hinglish_chat"]))
        return p, "Accurate, concise, natural reply."

    def _evaluate_response(self, category: str, prompt: str, expected: str, daz_reply: str) -> dict[str, Any]:
        provider = self.agent._get_active_provider()
        system = (
            "You are Agent One, grading Daz (an autonomous Telegram AI bot) after a test.\n"
            "Grade strictly on accuracy, tool usage, conciseness (1-3 sentences), and natural tone.\n"
            "Output ONLY JSON: "
            "{\"score\": 1-10, \"passed\": true/false, \"feedback\": \"short 1-line critique\", "
            "\"lesson\": \"concise actionable rule Daz should remember next time\"}"
        )
        user_msg = (
            f"Category: {category}\n"
            f"Test Prompt: {prompt}\n"
            f"Expected Behavior: {expected}\n"
            f"Daz Reply: {daz_reply}"
        )
        try:
            resp = self.agent.llm.generate(
                provider=provider,
                system_prompt=system,
                messages=[{"role": "user", "content": user_msg}],
                tool_schemas=[],
            )
            m = re.search(r"\{[\s\S]*\}", resp.text or "")
            if m:
                data = json.loads(m.group(0))
                score = max(1, min(10, int(data.get("score") or 5)))
                return {
                    "score": score,
                    "passed": bool(data.get("passed", score >= 7)),
                    "feedback": str(data.get("feedback") or "Evaluated.").strip(),
                    "lesson": str(data.get("lesson") or "").strip(),
                }
        except Exception as exc:
            logger.warning("Trainer evaluation fallback: %s", exc)

        ok = bool(daz_reply.strip()) and "failed:" not in daz_reply.lower() and "error:" not in daz_reply.lower()
        return {
            "score": 8 if ok else 4,
            "passed": ok,
            "feedback": "Completed cleanly." if ok else "Reply showed an error or failure.",
            "lesson": f"For {category}, verify parameters and answer concisely." if not ok else "",
        }

    def run_episode_sync(self, category: str | None = None, chat_id_override: int | None = None) -> dict[str, Any]:
        """Run one full training challenge -> Daz execution -> evaluation -> learning save."""
        if self._busy:
            return {"status": "busy", "message": "A training episode is already running."}
        self._busy = True
        try:
            trainer_token = self.get_trainer_token()
            chat_id = chat_id_override or self.get_training_chat_id()
            if not chat_id:
                return {"status": "skipped", "message": "No training_chat_id configured. Run /train here in a chat."}

            cat = category if category in TRAINING_CATEGORIES else self._pick_category()
            media_path: Path | None = None
            expected = ""
            prompt = ""
            trainer_msg_id: int | None = None

            if cat == "vision_image":
                media_path, prompt, expected = self._generate_test_image()
                if trainer_token:
                    with media_path.open("rb") as f:
                        res = self._tg_call(
                            trainer_token,
                            "sendPhoto",
                            data={"chat_id": str(chat_id), "caption": prompt},
                            files={"photo": f},
                        )
                    if res.get("ok"):
                        trainer_msg_id = res["result"]["message_id"]
                daz_prompt = f"[Uploaded image file: {media_path.name} (path: {media_path})]\n{prompt}"
            elif cat == "voice_audio":
                media_path, spoken_text, expected = self._generate_test_voice()
                if media_path and trainer_token:
                    with media_path.open("rb") as f:
                        res = self._tg_call(
                            trainer_token,
                            "sendAudio",
                            data={"chat_id": str(chat_id), "caption": "Daz, listen to this voice note and answer."},
                            files={"audio": f},
                        )
                    if res.get("ok"):
                        trainer_msg_id = res["result"]["message_id"]
                if media_path:
                    prompt = f"Listen to {media_path.name} with understand_audio and answer what is asked."
                    daz_prompt = f"[Uploaded audio file: {media_path.name} (path: {media_path})]\n{prompt}"
                else:
                    cat = "hinglish_chat"
                    prompt, expected = self._generate_text_challenge(cat)
                    if trainer_token:
                        res = self._tg_call(trainer_token, "sendMessage", data={"chat_id": chat_id, "text": prompt})
                        if res.get("ok"):
                            trainer_msg_id = res["result"]["message_id"]
                    daz_prompt = prompt
            else:
                prompt, expected = self._generate_text_challenge(cat)
                if trainer_token:
                    res = self._tg_call(trainer_token, "sendMessage", data={"chat_id": chat_id, "text": prompt})
                    if res.get("ok"):
                        trainer_msg_id = res["result"]["message_id"]
                daz_prompt = prompt

            chat_type = "group" if chat_id < 0 else "private"
            chat_ctx = {
                "chat_id": chat_id,
                "chat_type": chat_type,
                "chat_title": "Training Arena",
                "sender_id": 0,
                "sender_name": "Agent One (Trainer)",
                "sender_username": "AgentOneTrainer",
                "is_owner": True,
                "latest_media_path": str(media_path) if media_path else "",
            }

            daz_resp: AgentResponse = self.agent.run_turn(chat_id, daz_prompt, chat_type, chat_ctx)

            # Post Daz's reply visibly in Telegram so the owner can watch
            reply_text = (daz_resp.text or "").strip() or "(no text response)"
            daz_post_data: dict[str, Any] = {"chat_id": chat_id, "text": reply_text[:4000]}
            if trainer_msg_id:
                daz_post_data["reply_parameters"] = {
                    "message_id": trainer_msg_id,
                    "allow_sending_without_reply": True,
                }
            post_res = self._tg_call(self.config.telegram_bot_token, "sendMessage", data=daz_post_data)
            if not post_res.get("ok") and "reply_parameters" in daz_post_data:
                daz_post_data.pop("reply_parameters", None)
                post_res = self._tg_call(self.config.telegram_bot_token, "sendMessage", data=daz_post_data)

            # Also post any attachments Daz generated during training
            for att_path in (daz_resp.attachments or [])[:4]:
                p = Path(att_path)
                if not p.exists():
                    continue
                ext = p.suffix.lower()
                if ext in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}:
                    tg_method, field = "sendPhoto", "photo"
                elif ext == ".gif":
                    tg_method, field = "sendAnimation", "animation"
                else:
                    tg_method, field = "sendDocument", "document"
                with p.open("rb") as af:
                    self._tg_call(
                        self.config.telegram_bot_token,
                        tg_method,
                        data={"chat_id": str(chat_id)},
                        files={field: af},
                    )

            # Evaluate and evolve
            ev = self._evaluate_response(cat, prompt, expected, daz_resp.text)
            lesson_topic = f"train_{cat}_{int(time.time()) % 1000}"
            if ev.get("lesson"):
                self.memory.save_learning(
                    topic=lesson_topic,
                    lesson=ev["lesson"],
                    category="training",
                )
            self.memory.record_training_episode(
                category=cat,
                prompt=prompt,
                daz_reply=daz_resp.text,
                score=ev["score"],
                passed=ev["passed"],
                feedback=ev["feedback"],
                lesson_topic=lesson_topic if ev.get("lesson") else "",
            )

            badge = "✅" if ev["passed"] else "⚠️"
            eval_line = f"🧪 Trainer [{cat}] {badge} {ev['score']}/10 — {ev['feedback']}"
            if not post_res.get("ok"):
                eval_line += f"\n(Note: Daz reply failed to post: {post_res.get('description', 'unknown error')})"
            if trainer_token:
                self._tg_call(trainer_token, "sendMessage", data={"chat_id": chat_id, "text": eval_line})

            self._last_run_at = time.time()
            self._last_summary = eval_line
            return {
                "status": "ok",
                "category": cat,
                "prompt": prompt,
                "daz_reply": daz_resp.text,
                "evaluation": ev,
            }
        finally:
            self._busy = False

    def _pick_random_delay(self) -> int:
        """Organic, unpredictable human-like timing: quick seconds, ~1-2 min chats, or a brief quiet break."""
        roll = random.random()
        if roll < 0.35:
            return random.randint(8, 35)       # quick burst (8-35s)
        if roll < 0.75:
            return random.randint(40, 150)     # ~1-2.5 min
        if roll < 0.93:
            return random.randint(180, 420)    # 3-7 min breather
        return random.randint(480, 900)        # 8-15 min quiet pause, then randomly returns

    async def worker_loop(self) -> None:
        logger.info("TrainerBot worker loop started.")
        while True:
            try:
                if not self.is_enabled() or not self.get_training_chat_id():
                    self._next_run_at = 0.0
                    await asyncio.sleep(10)
                    continue

                delay = self._pick_random_delay()
                self._next_run_at = time.time() + delay
                logger.info("Next training episode scheduled in %ss", delay)

                while time.time() < self._next_run_at:
                    if not self.is_enabled():
                        break
                    await asyncio.sleep(min(5.0, max(0.5, self._next_run_at - time.time())))

                if self.is_enabled() and self.get_training_chat_id():
                    await asyncio.to_thread(self.run_episode_sync)
            except Exception as exc:
                logger.warning("TrainerBot loop error: %s", exc)
                await asyncio.sleep(15)
