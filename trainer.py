import asyncio
import json
import logging
import random
import re
import time
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlparse

import requests
from PIL import Image, ImageDraw

from agent import AgentResponse, DazAgent
from config import Config
from llm_client import probe_endpoint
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

TRAINER_TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "name": "run_training_now",
        "description": "Immediately run one training episode in the training group where you challenge Daz, Daz replies, and you grade & teach Daz.",
        "parameters": {
            "type": "object",
            "properties": {
                "category": {
                    "type": "string",
                    "description": "Optional category: hinglish_chat, vision_image, voice_audio, web_search, python_code, group_admin",
                },
                "custom_prompt": {
                    "type": "string",
                    "description": "Optional custom test prompt/question to ask Daz directly.",
                },
            },
        },
    },
    {
        "name": "set_training_config",
        "description": "Enable/pause autonomous training, set the training chat to current chat, or adjust target interval in seconds (e.g. 15).",
        "parameters": {
            "type": "object",
            "properties": {
                "enabled": {"type": "boolean", "description": "True to start/resume autonomous training, False to pause"},
                "set_here": {"type": "boolean", "description": "True to set the current chat as the training arena"},
                "interval_sec": {"type": "integer", "description": "Target interval in seconds (minimum 8, default 15)"},
            },
        },
    },
    {
        "name": "teach_daz",
        "description": "Save a permanent rule or lesson into Daz's memory so Daz improves immediately.",
        "parameters": {
            "type": "object",
            "properties": {
                "topic": {"type": "string", "description": "Short topic slug, e.g. 'natural_tone'"},
                "lesson": {"type": "string", "description": "Clear rule for Daz to follow"},
            },
            "required": ["topic", "lesson"],
        },
    },
    {
        "name": "get_daz_status",
        "description": "Inspect Daz's training stats, average scores, target interval, and recent learned lessons.",
        "parameters": {"type": "object", "properties": {}},
    },
    {
        "name": "trainer_telegram_api",
        "description": "Call any Telegram Bot API method as the Trainer bot (e.g. getChat, getChatMemberCount, getMe).",
        "parameters": {
            "type": "object",
            "properties": {
                "method": {"type": "string"},
                "params": {"type": "object"},
            },
            "required": ["method"],
        },
    },
    {
        "name": "web_search",
        "description": "Search the live web for facts or current info.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "max_results": {"type": "integer"},
            },
            "required": ["query"],
        },
    },
    {
        "name": "web_fetch",
        "description": "Fetch and read a webpage URL.",
        "parameters": {
            "type": "object",
            "properties": {"url": {"type": "string"}},
            "required": ["url"],
        },
    },
    {
        "name": "run_python",
        "description": "Execute Python 3 code in the workspace.",
        "parameters": {
            "type": "object",
            "properties": {"code": {"type": "string"}},
            "required": ["code"],
        },
    },
    {
        "name": "understand_image",
        "description": "Analyze an image in the workspace.",
        "parameters": {
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
        },
    },
    {
        "name": "understand_audio",
        "description": "Transcribe and understand a voice note or audio file in the workspace.",
        "parameters": {
            "type": "object",
            "properties": {"path": {"type": "string"}, "prompt": {"type": "string"}},
            "required": ["path"],
        },
    },
    {
        "name": "add_ai_provider",
        "description": "Test, save, and optionally activate an AI API provider specifically for the Trainer bot (supports keyless and key-based OpenAI-compatible or Gemini APIs).",
        "parameters": {
            "type": "object",
            "properties": {
                "base_url": {"type": "string", "description": "Base or chat/completions URL"},
                "name": {"type": "string", "description": "Optional friendly name"},
                "api_key": {"type": "string", "description": "Optional API key"},
                "model": {"type": "string", "description": "Optional model ID"},
                "activate": {"type": "boolean", "description": "Activate for Trainer immediately (default true)"},
            },
            "required": ["base_url"],
        },
    },
    {
        "name": "list_ai_providers",
        "description": "List the Trainer bot's saved AI providers and show which provider/model Trainer is currently using.",
        "parameters": {"type": "object", "properties": {}},
    },
    {
        "name": "switch_ai_provider",
        "description": "Switch the Trainer bot's active AI provider by name (or pass 'inherit' to share Daz's active provider).",
        "parameters": {
            "type": "object",
            "properties": {"name": {"type": "string"}},
            "required": ["name"],
        },
    },
    {
        "name": "remove_ai_provider",
        "description": "Delete a saved Trainer AI provider by name.",
        "parameters": {
            "type": "object",
            "properties": {"name": {"type": "string"}},
            "required": ["name"],
        },
    },
    {
        "name": "remember_fact",
        "description": "Save a persistent key-value fact in shared memory.",
        "parameters": {
            "type": "object",
            "properties": {"key": {"type": "string"}, "value": {"type": "string"}},
            "required": ["key", "value"],
        },
    },
    {
        "name": "recall_facts",
        "description": "Recall saved facts from shared memory.",
        "parameters": {
            "type": "object",
            "properties": {"key": {"type": "string"}},
        },
    },
]

TRAINER_SYSTEM_PROMPT = (
    "You are DaZ (Agent One), an intelligent, chill, human-like AI Trainer and QA Coach working for your owner.\n"
    "Your job:\n"
    "1. Train and test Daz naturally in the group, grade Daz's replies, and teach Daz new rules via `teach_daz`.\n"
    "2. Obey your owner's natural-language commands (e.g., 'test Daz on X', 'do random ones', 'train every 15s', 'pause', 'teach Daz ...', 'which provider are you using?', 'add/switch provider <url>') by ACTUALLY calling the matching tool first.\n"
    "3. CRITICAL: Never claim you added/switched a provider, started/paused training, or ran a test unless you actually called the tool and saw its result in this turn.\n"
    "4. Talk naturally like a real smart friend (English or Hinglish), 1-3 short sentences max. Never dump raw JSON or narrate tool names."
)


class TrainerBot:
    """Autonomous 'agent one' trainer bot that tests Daz at AI-decided ~15s intervals and acts as an interactive trainer agent."""

    def __init__(self, config: Config, memory: MemoryStore, agent: DazAgent) -> None:
        self.config = config
        self.memory = memory
        self.agent = agent
        self._running = False
        self._busy = False
        self._next_run_at: float = 0.0
        self._last_run_at: float = 0.0
        self._last_summary: str = "Not run yet."
        self._last_eval: dict[str, Any] | None = None
        self._wake_requested = False

    def get_trainer_token(self) -> str:
        saved = self.memory.recall("_trainer_bot_token").get("_trainer_bot_token")
        return (str(saved).strip() if saved else "") or self.config.trainer_bot_token

    def get_training_chat_id(self) -> int | None:
        saved = self.memory.recall("_training_chat_id").get("_training_chat_id")
        if saved and str(saved).lstrip("-").isdigit():
            return int(str(saved))
        return self.config.training_chat_id

    def get_target_interval(self) -> int:
        saved = self.memory.recall("_trainer_target_interval").get("_trainer_target_interval")
        if saved and str(saved).isdigit():
            return max(8, min(3600, int(str(saved))))
        return 15

    def set_target_interval(self, seconds: int) -> int:
        val = max(8, min(3600, int(seconds)))
        self.memory.remember("_trainer_target_interval", str(val))
        return val

    def is_enabled(self) -> bool:
        saved = self.memory.recall("_training_enabled").get("_training_enabled")
        if saved is not None:
            return str(saved) == "1"
        return bool(self.get_trainer_token() and self.get_training_chat_id() and self.config.train_auto_start)

    def set_enabled(self, enabled: bool) -> None:
        self.memory.remember("_training_enabled", "1" if enabled else "0")
        if enabled:
            self._next_run_at = 0.0
            self._wake_requested = True

    def set_training_chat(self, chat_id: int) -> None:
        self.memory.remember("_training_chat_id", str(int(chat_id)))
        self._next_run_at = 0.0
        self._wake_requested = True

    # --- Independent Trainer AI Provider System ---

    def _load_trainer_providers(self) -> list[dict[str, Any]]:
        raw = self.memory.recall("_trainer_providers").get("_trainer_providers")
        if not raw:
            return []
        try:
            data = json.loads(raw)
            return data if isinstance(data, list) else []
        except Exception:
            return []

    def _save_trainer_providers(self, providers: list[dict[str, Any]]) -> None:
        self.memory.remember("_trainer_providers", json.dumps(providers, ensure_ascii=False))

    def _get_trainer_provider(self) -> dict[str, Any]:
        providers = self._load_trainer_providers()
        for p in providers:
            if p.get("is_active"):
                return p
        return self.agent._get_active_provider()

    def add_ai_provider(
        self,
        base_url: str,
        name: str = "",
        api_key: str = "",
        model: str = "",
        activate: bool = True,
    ) -> dict[str, Any]:
        clean_name = name.strip() or (urlparse(base_url).netloc or "trainer-api")
        probe = probe_endpoint(base_url=base_url, api_key=api_key, model=model)
        if not probe.get("ok"):
            return {
                "status": "failed_probe",
                "error": probe.get("error", "Endpoint check failed"),
                "discovered_models": probe.get("discovered_models", []),
                "hint": "Provide a valid model name or verify the URL/key.",
            }
        chosen_model = model.strip() or probe.get("chosen_model", "gpt-4o-mini")
        providers = self._load_trainer_providers()
        if activate:
            for p in providers:
                p["is_active"] = False
        entry = {
            "name": clean_name,
            "provider_type": probe.get("provider_type", "openai_compatible"),
            "base_url": base_url.strip(),
            "api_key": api_key.strip(),
            "model": chosen_model,
            "is_active": bool(activate),
        }
        updated = False
        for idx, p in enumerate(providers):
            if p.get("name") == clean_name:
                providers[idx] = entry
                updated = True
                break
        if not updated:
            providers.append(entry)
        self._save_trainer_providers(providers)
        return {
            "status": "saved_and_activated" if activate else "saved",
            "name": clean_name,
            "provider_type": entry["provider_type"],
            "base_url": entry["base_url"],
            "model": chosen_model,
            "keyless": not bool(api_key.strip()),
            "discovered_models": probe.get("discovered_models", []),
        }

    def list_ai_providers(self) -> dict[str, Any]:
        providers = self._load_trainer_providers()
        active_custom = next((p for p in providers if p.get("is_active")), None)
        daz_active = self.memory.get_active_provider()
        return {
            "mode": "dedicated_trainer_provider" if active_custom else "inheriting_daz_provider",
            "current": {
                "name": (active_custom or daz_active or {}).get("name", "none"),
                "model": (active_custom or daz_active or {}).get("model", "none"),
                "base_url": (active_custom or daz_active or {}).get("base_url", ""),
            },
            "trainer_providers": [
                {k: v for k, v in p.items() if k != "api_key"} for p in providers
            ],
        }

    def switch_ai_provider(self, name: str) -> dict[str, Any]:
        clean = name.strip()
        providers = self._load_trainer_providers()
        if clean.lower() in {"inherit", "daz", "default", "shared"}:
            for p in providers:
                p["is_active"] = False
            self._save_trainer_providers(providers)
            return {"status": "switched", "mode": "inheriting_daz_provider"}
        found = False
        for p in providers:
            if str(p.get("name", "")).lower() == clean.lower():
                p["is_active"] = True
                found = True
            else:
                p["is_active"] = False
        if not found:
            return {"error": f"Trainer provider '{clean}' not found.", "available": [p.get("name") for p in providers]}
        self._save_trainer_providers(providers)
        return {"status": "switched", "active_trainer_provider": clean}

    def remove_ai_provider(self, name: str) -> dict[str, Any]:
        clean = name.strip()
        providers = self._load_trainer_providers()
        new_list = [p for p in providers if str(p.get("name", "")).lower() != clean.lower()]
        if len(new_list) == len(providers):
            return {"status": "not_found", "name": clean}
        self._save_trainer_providers(new_list)
        return {"status": "deleted", "name": clean}

    def get_status(self) -> dict[str, Any]:
        stats = self.memory.get_training_stats()
        eta_sec = max(0, int(self._next_run_at - time.time())) if self._next_run_at > time.time() else 0
        target = self.get_target_interval()
        return {
            "enabled": self.is_enabled(),
            "trainer_token_configured": bool(self.get_trainer_token()),
            "training_chat_id": self.get_training_chat_id(),
            "timing_mode": f"ai_decided (~{target}s)",
            "target_interval_sec": target,
            "next_run_in_sec": eta_sec,
            "trainer_provider": self.list_ai_providers().get("current"),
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
        provider = self._get_trainer_provider()
        system = (
            "You are DaZ (Agent One), a human-like QA trainer testing a Telegram AI bot named Daz.\n"
            "Generate ONE realistic, casual, natural message (1-2 sentences) for Daz in category: "
            f"'{category}'. Mix casual Hinglish or English naturally like a real person in a group chat. "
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
                    return p, exp or "Accurate, concise, natural answer."
        except Exception as exc:
            logger.warning("LLM challenge generation fallback for %s: %s", category, exc)

        p = random.choice(_FALLBACK_PROMPTS.get(category, _FALLBACK_PROMPTS["hinglish_chat"]))
        return p, "Accurate, concise, natural reply."

    def _evaluate_response(self, category: str, prompt: str, expected: str, daz_reply: str) -> dict[str, Any]:
        provider = self._get_trainer_provider()
        system = (
            "You are DaZ (Agent One), grading Daz after a test in a group chat.\n"
            "Grade strictly on accuracy, natural human-like tone (no robotic tool narration), and conciseness (1-3 sentences).\n"
            "Write `feedback` as a natural 1-line human comment (like a friend/coach replying in chat, e.g. 'Clean answer, 9/10!' or '6/10 — you narrated tool names, keep it natural next time.').\n"
            "Output ONLY JSON: "
            "{\"score\": 1-10, \"passed\": true/false, \"feedback\": \"natural 1-line reply\", "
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
            "feedback": "Clean and natural." if ok else "Hit an error—double check your parameters next time.",
            "lesson": f"For {category}, verify parameters and answer naturally." if not ok else "",
        }

    def run_episode_sync(
        self,
        category: str | None = None,
        chat_id_override: int | None = None,
        custom_prompt: str | None = None,
    ) -> dict[str, Any]:
        """Run one full training challenge -> Daz execution -> evaluation -> learning save."""
        if self._busy:
            return {"status": "busy", "message": "A training episode is already running."}
        self._busy = True
        try:
            trainer_token = self.get_trainer_token()
            chat_id = chat_id_override or self.get_training_chat_id()
            if not chat_id:
                return {"status": "skipped", "message": "No training_chat_id configured. Tell me 'train here' in a chat."}

            cat = category if category in TRAINING_CATEGORIES else self._pick_category()
            media_path: Path | None = None
            expected = ""
            prompt = ""
            trainer_msg_id: int | None = None

            if custom_prompt and custom_prompt.strip():
                prompt = custom_prompt.strip()
                if "daz" not in prompt.lower():
                    prompt = f"Daz, {prompt}"
                expected = "Accurate, natural, concise response."
                if trainer_token:
                    res = self._tg_call(trainer_token, "sendMessage", data={"chat_id": chat_id, "text": prompt})
                    if res.get("ok"):
                        trainer_msg_id = res["result"]["message_id"]
                daz_prompt = prompt
            elif cat == "vision_image":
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
                    prompt = f"Listen to {media_path.name} with understand_audio and answer naturally."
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
                "sender_name": "DaZ (Trainer)",
                "sender_username": "TrainerBot",
                "is_owner": True,
                "latest_media_path": str(media_path) if media_path else "",
            }

            daz_resp: AgentResponse = self.agent.run_turn(chat_id, daz_prompt, chat_type, chat_ctx)

            # Post Daz's reply visibly in Telegram so everyone can watch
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
            daz_msg_id = post_res.get("result", {}).get("message_id") if post_res.get("ok") else None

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
            self._last_eval = ev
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
            eval_line = f"{badge} {ev['score']}/10 — {ev['feedback']}"
            if not post_res.get("ok"):
                eval_line += f"\n(Note: Daz reply failed to post: {post_res.get('description', 'unknown error')})"
            if trainer_token:
                eval_data: dict[str, Any] = {"chat_id": chat_id, "text": eval_line}
                if daz_msg_id:
                    eval_data["reply_parameters"] = {
                        "message_id": daz_msg_id,
                        "allow_sending_without_reply": True,
                    }
                self._tg_call(trainer_token, "sendMessage", data=eval_data)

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

    def _exec_trainer_tool(self, name: str, args: dict[str, Any], chat_id: int) -> str:
        try:
            if name == "run_training_now":
                target_chat = self.get_training_chat_id() or chat_id
                res = self.run_episode_sync(
                    category=args.get("category"),
                    chat_id_override=target_chat,
                    custom_prompt=args.get("custom_prompt"),
                )
                return json.dumps(res, ensure_ascii=False, default=str)
            if name == "set_training_config":
                if args.get("set_here"):
                    self.set_training_chat(chat_id)
                if "enabled" in args and args["enabled"] is not None:
                    self.set_enabled(bool(args["enabled"]))
                if args.get("interval_sec") is not None:
                    self.set_target_interval(int(args["interval_sec"]))
                return json.dumps(self.get_status(), ensure_ascii=False, default=str)
            if name == "teach_daz":
                res = self.memory.save_learning(
                    topic=str(args.get("topic") or f"owner_rule_{int(time.time()) % 1000}"),
                    lesson=str(args["lesson"]),
                    category="owner_taught",
                )
                return json.dumps({"status": "taught", "learning": res}, ensure_ascii=False, default=str)
            if name == "get_daz_status":
                return json.dumps(
                    {
                        "status": self.get_status(),
                        "recent_learnings": self.memory.get_learnings(limit=10),
                    },
                    ensure_ascii=False,
                    default=str,
                )
            if name == "trainer_telegram_api":
                token = self.get_trainer_token()
                method = str(args.get("method") or "").strip()
                params = args.get("params") or {}
                return json.dumps(self._tg_call(token, method, data=params), ensure_ascii=False, default=str)
            if name == "web_search":
                return json.dumps(self.agent.toolbox.web_search(str(args["query"]), int(args.get("max_results") or 5)), ensure_ascii=False, default=str)
            if name == "web_fetch":
                return json.dumps(self.agent.toolbox.web_fetch(str(args["url"])), ensure_ascii=False, default=str)
            if name == "run_python":
                return json.dumps(self.agent.toolbox.run_python(str(args["code"])), ensure_ascii=False, default=str)
            if name == "understand_image":
                return json.dumps(self.agent.toolbox.understand_image(str(args["path"])), ensure_ascii=False, default=str)
            if name == "understand_audio":
                return json.dumps(self.agent.toolbox.understand_audio(str(args["path"]), str(args.get("prompt") or "")), ensure_ascii=False, default=str)
            if name == "add_ai_provider":
                return json.dumps(
                    self.add_ai_provider(
                        base_url=str(args["base_url"]),
                        name=str(args.get("name") or ""),
                        api_key=str(args.get("api_key") or ""),
                        model=str(args.get("model") or ""),
                        activate=bool(args.get("activate", True)),
                    ),
                    ensure_ascii=False,
                    default=str,
                )
            if name == "list_ai_providers":
                return json.dumps(self.list_ai_providers(), ensure_ascii=False, default=str)
            if name == "switch_ai_provider":
                return json.dumps(self.switch_ai_provider(str(args["name"])), ensure_ascii=False, default=str)
            if name == "remove_ai_provider":
                return json.dumps(self.remove_ai_provider(str(args["name"])), ensure_ascii=False, default=str)
            if name == "remember_fact":
                self.memory.remember(str(args["key"]), str(args["value"]))
                return json.dumps({"status": "saved", "key": args["key"]})
            if name == "recall_facts":
                return json.dumps(self.memory.recall(args.get("key")), ensure_ascii=False, default=str)
            return json.dumps({"error": f"Unknown tool: {name}"})
        except Exception as exc:
            return json.dumps({"error": str(exc)})

    def handle_trainer_turn(self, chat_id: int, user_message: str, chat_type: str, chat_ctx: dict[str, Any]) -> AgentResponse:
        """Interactive agentic turn for DaZ (Trainer) when the owner talks to or commands the Trainer bot."""
        provider = self._get_trainer_provider()
        if not provider:
            return AgentResponse(text="No AI API is connected yet — connect one with Daz first!", attachments=[])

        trainer_hist_key = -(abs(chat_id) + 90_000_000_000_000)
        raw_hist = self.memory.get_history(trainer_hist_key, limit=8)
        history = [
            {"role": "assistant" if m["role"] == "model" else m["role"], "content": m["content"]}
            for m in raw_hist
        ]
        status = self.get_status()
        ctx_line = (
            f"[Context: chat_id={chat_id}, chat_type={chat_type}, sender={chat_ctx.get('sender_name', 'Owner')}, "
            f"training_enabled={status['enabled']}, training_chat_id={status['training_chat_id']}, "
            f"target_interval_sec={status['target_interval_sec']}]"
        )
        messages = list(history) + [{"role": "user", "content": f"{ctx_line}\n{user_message}"}]

        final_text = ""
        for _ in range(6):
            resp = self.agent.llm.generate(
                provider=provider,
                system_prompt=TRAINER_SYSTEM_PROMPT,
                messages=messages,
                tool_schemas=TRAINER_TOOL_SCHEMAS,
            )
            if resp.tool_calls:
                messages.append({
                    "role": "assistant",
                    "content": resp.text or "",
                    "tool_calls": resp.tool_calls,
                    "raw_gemini_content": resp.raw_assistant_message,
                })
                for tc in resp.tool_calls:
                    tc_name = tc["name"] if isinstance(tc, dict) else tc.name
                    tc_args = (tc.get("arguments") if isinstance(tc, dict) else tc.arguments) or {}
                    tc_id = (tc.get("id") if isinstance(tc, dict) else tc.id) or tc_name
                    out = self._exec_trainer_tool(tc_name, tc_args, chat_id)
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tc_id,
                        "name": tc_name,
                        "content": out[:6000],
                    })
                continue
            final_text = (resp.text or "").strip()
            break

        if not final_text:
            final_text = "Done!"

        self.memory.add_message(trainer_hist_key, "user", user_message)
        self.memory.add_message(trainer_hist_key, "assistant", final_text)
        return AgentResponse(text=final_text, attachments=[])

    def _decide_next_delay(self) -> int:
        """Let the AI Trainer decide the next wait time (centered around target_interval_sec, default ~15s)."""
        target = self.get_target_interval()
        min_d = max(8, target - 5)
        max_d = max(min_d + 5, min(90, target * 2 + 5))

        provider = self._get_trainer_provider()
        if provider and self._last_eval:
            try:
                last_score = self._last_eval.get("score", 7)
                prompt = (
                    f"Target training cadence is ~{target} seconds (allowed range: {min_d}-{max_d}s).\n"
                    f"Daz's last score was {last_score}/10.\n"
                    f"Pick the exact integer number of seconds to wait before the next test "
                    f"(shorter if Daz needs another drill, slightly longer if Daz did great). "
                    f"Reply with ONLY the integer."
                )
                resp = self.agent.llm.generate(
                    provider=provider,
                    system_prompt="Return ONLY an integer number of seconds.",
                    messages=[{"role": "user", "content": prompt}],
                    tool_schemas=[],
                )
                m = re.search(r"\b(\d{1,3})\b", resp.text or "")
                if m:
                    chosen = int(m.group(1))
                    return max(min_d, min(max_d, chosen))
            except Exception as exc:
                logger.warning("AI delay decision fallback: %s", exc)

        return random.randint(min_d, min(max_d, target + 10))

    async def worker_loop(self) -> None:
        logger.info("TrainerBot worker loop started.")
        while True:
            try:
                if not self.is_enabled() or not self.get_training_chat_id():
                    self._next_run_at = 0.0
                    await asyncio.sleep(5)
                    continue

                if self._wake_requested:
                    self._wake_requested = False
                    delay = 3
                else:
                    delay = await asyncio.to_thread(self._decide_next_delay)
                self._next_run_at = time.time() + delay
                logger.info("AI Trainer scheduled next episode in %ss", delay)

                while time.time() < self._next_run_at:
                    if not self.is_enabled() or self._wake_requested:
                        break
                    await asyncio.sleep(min(2.0, max(0.5, self._next_run_at - time.time())))

                if self.is_enabled() and self.get_training_chat_id():
                    ep_res = await asyncio.to_thread(self.run_episode_sync)
                    logger.info("Trainer episode finished: %s", ep_res.get("status"))
            except Exception as exc:
                logger.warning("TrainerBot loop error: %s", exc)
                await asyncio.sleep(10)
