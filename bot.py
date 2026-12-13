import asyncio
from concurrent.futures import ThreadPoolExecutor
import html
import json
import logging
import os
import random
import re
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from telegram import InlineKeyboardButton, InlineKeyboardMarkup, Message, Update
from telegram.constants import ChatAction, ChatType, ParseMode
from telegram.error import BadRequest
from telegram.ext import (
    Application,
    CallbackQueryHandler,
    ChatJoinRequestHandler,
    ChatMemberHandler,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

from agent import AgentResponse, DazAgent
from dashboard import DASHBOARD_HTML, build_dashboard_payload
from config import Config
from memory import MemoryStore
from tools import get_environment_profile

logging.basicConfig(
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger("Daz")

BOT_VERSION = "v24 (pgvector + Dynamic Prompt/Tool Routing)"
TELEGRAM_MAX_LEN = 4000
URL_REGEX = re.compile(r"https?://[^\s<>\"']+")
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


_BRIDGE_CONTEXT: dict[str, object] = {}
_LAST_RANDOM_REPLY_AT: dict[int, float] = {}
_BOT_CONSECUTIVE_TURNS: dict[int, int] = {}
_LAST_MSG_ID_BY_CHAT: dict[int, int] = {}


class _HealthHandler(BaseHTTPRequestHandler):
    def _send_json(self, code: int, obj: dict) -> None:
        payload = json.dumps(obj, ensure_ascii=False, default=str).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def _send_html(self, code: int, body: str) -> None:
        payload = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self) -> None:
        if self.path == "/health":
            self._send_json(200, {"status": "ok", "bot": "Daz", "version": BOT_VERSION})
            return
        if self.path == "/api/dashboard":
            agent = _BRIDGE_CONTEXT.get("agent")
            if agent is None:
                self._send_json(503, {"error": "Agent initializing"})
                return
            try:
                self._send_json(200, build_dashboard_payload(agent))
            except Exception as exc:
                logger.exception("Dashboard payload error")
                self._send_json(500, {"error": str(exc)})
            return
        if self.path in {"/", "/index.html"}:
            self._send_html(200, DASHBOARD_HTML)
            return
        self._send_json(200, {"status": "ok", "bot": "Daz", "version": BOT_VERSION})

    def do_HEAD(self) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()

    def do_POST(self) -> None:
        if self.path in {"/api/chat", "/api/learn", "/api/forget_learning"}:
            agent: DazAgent = _BRIDGE_CONTEXT.get("agent")  # type: ignore[assignment]
            if agent is None:
                self._send_json(503, {"error": "Agent initializing"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
                if self.path == "/api/learn":
                    topic = str(body.get("topic") or "").strip()
                    lesson = str(body.get("lesson") or "").strip()
                    if not topic or not lesson:
                        self._send_json(400, {"error": "topic and lesson required"})
                        return
                    agent.memory.save_learning(topic=topic, lesson=lesson, category="owner_taught")
                    self._send_json(200, {"ok": True})
                    return
                if self.path == "/api/forget_learning":
                    topic = str(body.get("topic") or "").strip()
                    ok = agent.memory.forget_learning(topic) if topic else False
                    self._send_json(200, {"ok": ok})
                    return
                if self.path == "/api/chat":
                    prompt = str(body.get("prompt") or "").strip()
                    if not prompt:
                        self._send_json(400, {"error": "prompt required"})
                        return
                    web_chat_id = -999_000_001
                    chat_ctx = {
                        "chat_id": web_chat_id,
                        "chat_type": "private",
                        "chat_title": "Web Console",
                        "sender_id": 0,
                        "sender_name": "Owner (Web Console)",
                        "sender_username": "web_console",
                        "is_owner": True,
                    }
                    resp = agent.run_turn(web_chat_id, prompt, "private", chat_ctx)
                    self._send_json(200, {"ok": True, "text": (resp.text or "").strip()})
                    return
            except Exception as exc:
                logger.exception("Dashboard API error")
                self._send_json(500, {"error": str(exc)})
                return

        if self.path != "/internal/ask":
            self._send_json(404, {"error": "not_found"})
            return
        secret = str(_BRIDGE_CONTEXT.get("secret") or "")
        if not secret or self.headers.get("X-Daz-Secret", "") != secret:
            self._send_json(403, {"error": "forbidden"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            chat_id = int(body["chat_id"])
            prompt = str(body["prompt"])
            reply_to_id = body.get("reply_to_message_id")
            media_b64 = body.get("media_b64") or ""
            media_name = body.get("media_name") or ""

            agent: DazAgent = _BRIDGE_CONTEXT["agent"]  # type: ignore[assignment]
            config: Config = _BRIDGE_CONTEXT["config"]  # type: ignore[assignment]
            latest_media_path = ""
            if media_b64 and media_name:
                import base64
                dest = config.workspace_dir / Path(media_name).name
                dest.write_bytes(base64.b64decode(media_b64))
                latest_media_path = str(dest)
                prompt = f"[Uploaded file: {dest.name}]\n{prompt}"

            chat_type = "group" if chat_id < 0 else "private"
            chat_ctx = {
                "chat_id": chat_id,
                "chat_type": chat_type,
                "chat_title": "Training Arena",
                "sender_id": 0,
                "sender_name": "DaZ (Trainer)",
                "sender_username": "TrainerBot",
                "is_owner": True,
                "is_trainer_bridge": True,
                "latest_media_path": latest_media_path,
            }
            resp = agent.run_turn(chat_id, prompt, chat_type, chat_ctx)
            reply_text = (resp.text or "").strip() or "(no text response)"
            send_params = {"chat_id": chat_id, "text": reply_text[:4000]}
            if reply_to_id:
                send_params["reply_parameters"] = {"message_id": int(reply_to_id), "allow_sending_without_reply": True}
            post_res = agent.toolbox.telegram_api("sendMessage", send_params)
            if not post_res.get("ok") and "reply_parameters" in send_params:
                send_params.pop("reply_parameters", None)
                post_res = agent.toolbox.telegram_api("sendMessage", send_params)
            daz_msg_id = (post_res.get("telegram_response") or {}).get("result", {}).get("message_id")
            for att_path in (resp.attachments or [])[:4]:
                p = Path(att_path)
                if p.exists():
                    ext = p.suffix.lower()
                    m = "sendPhoto" if ext in IMAGE_EXTS else ("sendAnimation" if ext == ".gif" else "sendDocument")
                    k = "photo" if ext in IMAGE_EXTS else ("animation" if ext == ".gif" else "document")
                    agent.toolbox.telegram_api(m, {"chat_id": chat_id, k: str(p)})
            self._send_json(200, {"ok": True, "text": reply_text, "message_id": daz_msg_id})
        except Exception as exc:
            logger.exception("Bridge /internal/ask failed")
            self._send_json(500, {"ok": False, "error": str(exc)})

    def log_message(self, format: str, *args: object) -> None:
        return


class _ReusableThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True


def _start_health_server(port: int) -> None:
    server = _ReusableThreadingHTTPServer(("0.0.0.0", port), _HealthHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    logger.info("Health server listening on 0.0.0.0:%s", port)


def is_owner(user_id: int | None, config: Config) -> bool:
    return user_id is not None and user_id in config.owner_ids


def markdown_to_telegram_html(text: str) -> str:
    """Convert standard Markdown to safe Telegram HTML without breaking snake_case or raw symbols."""
    placeholders: list[str] = []

    def _hold(rendered: str) -> str:
        idx = len(placeholders)
        placeholders.append(rendered)
        return f"\x00PH{idx}\x00"

    def _fenced(m: re.Match[str]) -> str:
        code = html.escape(m.group(1).strip("\n"))
        return _hold(f"<pre><code>{code}</code></pre>")

    text = re.sub(r"```(?:[a-zA-Z0-9_+-]*)\n?([\s\S]*?)```", _fenced, text)

    def _inline_code(m: re.Match[str]) -> str:
        return _hold(f"<code>{html.escape(m.group(1))}</code>")

    text = re.sub(r"`([^`\n]+)`", _inline_code, text)
    text = html.escape(text)
    text = re.sub(
        r"\[([^\]]+)\]\((https?://[^\s)]+)\)",
        lambda m: _hold(f'<a href="{m.group(2)}">{m.group(1)}</a>'),
        text,
    )
    text = re.sub(r"^#{1,6}\s+(.+)$", r"<b>\1</b>", text, flags=re.MULTILINE)
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text, flags=re.DOTALL)
    text = re.sub(r"__(.+?)__", r"<b>\1</b>", text, flags=re.DOTALL)
    text = re.sub(r"~~(.+?)~~", r"<s>\1</s>", text, flags=re.DOTALL)
    text = re.sub(r"(?<!\*)\*(?!\s)([^*\n]+?)(?<!\s)\*(?!\*)", r"<i>\1</i>", text)
    text = re.sub(r"(?<![A-Za-z0-9_])_(?!\s)([^_\n]+?)(?<!\s)_(?![A-Za-z0-9_])", r"<i>\1</i>", text)
    text = re.sub(r"^(\s*)[-*]\s+", r"\1• ", text, flags=re.MULTILINE)

    for idx, rendered in enumerate(placeholders):
        text = text.replace(f"\x00PH{idx}\x00", rendered)

    return text


def split_message(text: str, limit: int = TELEGRAM_MAX_LEN) -> list[str]:
    if len(text) <= limit:
        return [text]
    chunks: list[str] = []
    while text:
        if len(text) <= limit:
            chunks.append(text)
            break
        split_at = text.rfind("\n", 0, limit)
        if split_at == -1:
            split_at = limit
        chunks.append(text[:split_at])
        text = text[split_at:].lstrip("\n")
    return chunks


def _perform_restart() -> None:
    logger.info("Restarting Daz...")
    os.execv(sys.executable, [sys.executable] + sys.argv)


def _extract_provider_from_text(text: str) -> tuple[str, str, str] | None:
    match = URL_REGEX.search(text)
    if not match:
        return None
    base_url = match.group(0).rstrip(".,);]")

    api_key = ""
    key_match = re.search(r"(?:key\s*[:=]?\s*|bearer\s+)([A-Za-z0-9_\-\.]{8,})", text, re.IGNORECASE)
    if key_match:
        api_key = key_match.group(1)
    else:
        sk_match = re.search(r"\b(sk-[A-Za-z0-9_\-]{10,}|AIza[A-Za-z0-9_\-]{15,})\b", text)
        if sk_match:
            api_key = sk_match.group(1)

    model = ""
    model_match = re.search(r"model\s*[:=]?\s*([A-Za-z0-9_\-\./:]+)", text, re.IGNORECASE)
    if model_match:
        model = model_match.group(1)

    return base_url, model, api_key


async def _download_media_from_message(msg: Message, workspace_dir: Path, label: str) -> tuple[Path, str] | None:
    if msg.photo:
        largest = msg.photo[-1]
        tg_file = await largest.get_file()
        dest = workspace_dir / f"photo_{largest.file_unique_id}.jpg"
        await tg_file.download_to_drive(custom_path=dest)
        return dest, f"[{label} image file: {dest.name}]"
    if msg.document:
        tg_file = await msg.document.get_file()
        dest = workspace_dir / (msg.document.file_name or f"upload_{msg.document.file_unique_id}")
        await tg_file.download_to_drive(custom_path=dest)
        return dest, f"[{label} file: {dest.name}]"
    if msg.sticker:
        tg_file = await msg.sticker.get_file()
        ext = ".tgs" if msg.sticker.is_animated else (".webm" if msg.sticker.is_video else ".webp")
        dest = workspace_dir / f"sticker_{msg.sticker.file_unique_id}{ext}"
        await tg_file.download_to_drive(custom_path=dest)
        return dest, f"[{label} sticker file: {dest.name}]"
    if msg.voice:
        tg_file = await msg.voice.get_file()
        dest = workspace_dir / f"voice_{msg.voice.file_unique_id}.ogg"
        await tg_file.download_to_drive(custom_path=dest)
        return dest, f"[{label} audio file: {dest.name}]"
    if msg.audio:
        tg_file = await msg.audio.get_file()
        ext = Path(msg.audio.file_name).suffix if msg.audio.file_name else ".mp3"
        dest = workspace_dir / (msg.audio.file_name or f"audio_{msg.audio.file_unique_id}{ext}")
        await tg_file.download_to_drive(custom_path=dest)
        return dest, f"[{label} audio file: {dest.name}]"
    return None


async def send_agent_response(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
    result: AgentResponse,
) -> None:
    chat_id = update.effective_chat.id

    reply_markup = None
    if result.pending_confirmation:
        token = result.pending_confirmation["token"]
        reply_markup = InlineKeyboardMarkup(
            [
                [
                    InlineKeyboardButton("✅ Approve", callback_data=f"approve:{token}"),
                    InlineKeyboardButton("❌ Cancel", callback_data=f"deny:{token}"),
                ]
            ]
        )

    chunks = split_message(result.text)
    for idx, chunk in enumerate(chunks):
        markup = reply_markup if idx == len(chunks) - 1 else None
        reply_to = update.effective_message.message_id if update.effective_message and idx == 0 else None
        html_chunk = markdown_to_telegram_html(chunk)
        try:
            await context.bot.send_message(
                chat_id=chat_id,
                text=html_chunk,
                parse_mode=ParseMode.HTML,
                reply_to_message_id=reply_to,
                reply_markup=markup,
            )
        except BadRequest as exc:
            logger.warning("HTML parse fallback triggered: %s", exc)
            await context.bot.send_message(
                chat_id=chat_id,
                text=chunk,
                reply_to_message_id=reply_to,
                reply_markup=markup,
            )

    for attachment in result.attachments:
        file_path = Path(attachment["path"])
        if file_path.exists():
            ext = file_path.suffix.lower()
            caption = attachment.get("caption") or None
            rep_id = update.effective_message.message_id if update.effective_message else None
            with file_path.open("rb") as f:
                if ext in IMAGE_EXTS:
                    await context.bot.send_photo(chat_id=chat_id, photo=f, caption=caption, reply_to_message_id=rep_id)
                elif ext == ".gif":
                    await context.bot.send_animation(chat_id=chat_id, animation=f, caption=caption, reply_to_message_id=rep_id)
                else:
                    await context.bot.send_document(chat_id=chat_id, document=f, caption=caption, reply_to_message_id=rep_id)

    if result.restart_requested:
        await asyncio.sleep(1)
        _perform_restart()


async def cmd_start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    config: Config = context.bot_data["config"]
    memory: MemoryStore = context.bot_data["memory"]
    uid = update.effective_user.id if update.effective_user else None
    authorized = is_owner(uid, config)
    status = "Authorized Owner ✅" if authorized else "Unauthorized ❌ (Add your ID to OWNER_IDS)"
    active = memory.get_active_provider()
    api_status = f"Connected to {active['name']} ({active['model']})" if active else "No AI API connected yet — just paste an API URL in chat!"
    db_mode = "PostgreSQL (persistent)" if memory.is_postgres else "SQLite (local)"
    await update.effective_message.reply_text(
        f"Hey, I'm Daz {BOT_VERSION} — your autonomous AI agent.\n"
        f"Your User ID: {uid}\n"
        f"Status: {status}\n"
        f"Storage: {db_mode}\n"
        f"AI API: {api_status}\n\n"
        "Talk to me in plain English in private chat, or @mention/reply to me in groups."
    )


async def cmd_whoami(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    user = update.effective_user
    chat = update.effective_chat
    await update.effective_message.reply_text(
        f"User ID: {user.id if user else 'unknown'}\n"
        f"Username: @{user.username if user and user.username else 'none'}\n"
        f"Chat ID: {chat.id if chat else 'unknown'}\n"
        f"Chat Type: {chat.type if chat else 'unknown'}"
    )


async def cmd_debug(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    config: Config = context.bot_data["config"]
    agent: DazAgent = context.bot_data["agent"]
    if not is_owner(update.effective_user.id if update.effective_user else None, config):
        await update.effective_message.reply_text("⛔ Unauthorized.")
        return
    trace = json.dumps(agent.last_trace, indent=2, ensure_ascii=False) if agent.last_trace else "No tool trace yet."
    for chunk in split_message(f"Version: {BOT_VERSION}\nLast Trace:\n{trace}"):
        await update.effective_message.reply_text(chunk)


async def cmd_reset(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    config: Config = context.bot_data["config"]
    if not is_owner(update.effective_user.id if update.effective_user else None, config):
        await update.effective_message.reply_text("⛔ Only my owner can reset chat history.")
        return
    memory: MemoryStore = context.bot_data["memory"]
    memory.clear_history(update.effective_chat.id)
    await update.effective_message.reply_text("Cleared conversation history for this chat.")


async def cmd_env(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    config: Config = context.bot_data["config"]
    if not is_owner(update.effective_user.id if update.effective_user else None, config):
        await update.effective_message.reply_text("⛔ Unauthorized.")
        return
    profile = get_environment_profile(config.workspace_dir, config.base_dir)
    await update.effective_message.reply_text(f"Environment:\n{json.dumps(profile, indent=2)}")


async def cmd_memory(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    config: Config = context.bot_data["config"]
    if not is_owner(update.effective_user.id if update.effective_user else None, config):
        await update.effective_message.reply_text("⛔ Unauthorized.")
        return
    memory: MemoryStore = context.bot_data["memory"]
    facts = memory.recall()
    text = json.dumps(facts, indent=2, ensure_ascii=False) if facts else "No saved facts yet."
    await update.effective_message.reply_text(f"Saved Facts:\n{text}")


async def cmd_learnings(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    config: Config = context.bot_data["config"]
    if not is_owner(update.effective_user.id if update.effective_user else None, config):
        await update.effective_message.reply_text("⛔ Unauthorized.")
        return
    memory: MemoryStore = context.bot_data["memory"]
    items = memory.get_learnings(limit=30)
    text = json.dumps(items, indent=2, ensure_ascii=False) if items else "No learned lessons yet."
    for chunk in split_message(f"Learned Lessons:\n{text}"):
        await update.effective_message.reply_text(chunk)


async def cmd_methods(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    config: Config = context.bot_data["config"]
    memory: MemoryStore = context.bot_data["memory"]
    agent: DazAgent = context.bot_data["agent"]
    msg = update.effective_message
    chat = update.effective_chat
    user = update.effective_user
    if not msg or not chat or not user:
        return
    allowed, _ = memory.evaluate_access(user.id, chat.id, chat.type, config.owner_ids)
    if not allowed:
        return
    res = await asyncio.to_thread(agent.toolbox.export_telegram_methods, "telegram_methods_catalog.md", False)
    file_path = Path(res["path"])
    with file_path.open("rb") as fh:
        await msg.reply_document(
            document=fh,
            filename=file_path.name,
            caption=f"📋 {res['count']} registered Telegram Bot API methods (hardcoded + discovered + custom).",
        )


async def cmd_apis(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    config: Config = context.bot_data["config"]
    if not is_owner(update.effective_user.id if update.effective_user else None, config):
        await update.effective_message.reply_text("⛔ Unauthorized.")
        return
    memory: MemoryStore = context.bot_data["memory"]
    apis = memory.list_custom_apis(limit=30)
    text = json.dumps(apis, indent=2, ensure_ascii=False) if apis else "No saved external APIs yet."
    for chunk in split_message(f"Saved APIs:\n{text}"):
        await update.effective_message.reply_text(chunk)


async def cmd_providers(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    config: Config = context.bot_data["config"]
    if not is_owner(update.effective_user.id if update.effective_user else None, config):
        await update.effective_message.reply_text("⛔ Unauthorized.")
        return
    memory: MemoryStore = context.bot_data["memory"]
    providers = memory.list_providers()
    text = json.dumps(providers, indent=2, ensure_ascii=False, default=str) if providers else "No AI providers configured."
    for chunk in split_message(f"AI Providers:\n{text}"):
        await update.effective_message.reply_text(chunk)


async def cmd_addapi(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    config: Config = context.bot_data["config"]
    agent: DazAgent = context.bot_data["agent"]
    if not is_owner(update.effective_user.id if update.effective_user else None, config):
        await update.effective_message.reply_text("⛔ Unauthorized.")
        return
    args = context.args or []
    if not args:
        await update.effective_message.reply_text(
            "Usage: /addapi <base_url> [model] [api_key]\n"
            "Or just paste the URL in plain English!"
        )
        return
    base_url = args[0]
    model = args[1] if len(args) >= 2 else ""
    api_key = args[2] if len(args) >= 3 else ""
    asyncio.create_task(context.bot.send_chat_action(chat_id=update.effective_chat.id, action=ChatAction.TYPING))
    res = await asyncio.to_thread(
        agent.toolbox.add_ai_provider,
        base_url=base_url,
        api_key=api_key,
        model=model,
        activate=True,
    )
    await update.effective_message.reply_text(json.dumps(res, indent=2))


async def cmd_randomreply(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    config: Config = context.bot_data["config"]
    memory: MemoryStore = context.bot_data["memory"]
    if not update.effective_user or not is_owner(update.effective_user.id, config):
        return
    args = context.args or []
    if not args:
        cur = memory.get_random_reply_chance()
        await update.message.reply_text(f"Random group reply chance is currently {cur}% (120s cooldown). Use /randomreply <0-100> to change.")
        return
    try:
        val = memory.set_random_reply_chance(int(args[0]))
        await update.message.reply_text(f"✅ Random group reply chance set to {val}%.")
    except ValueError:
        await update.message.reply_text("Usage: /randomreply <0-100>")


async def cmd_restart(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    config: Config = context.bot_data["config"]
    if not is_owner(update.effective_user.id if update.effective_user else None, config):
        await update.effective_message.reply_text("⛔ Unauthorized.")
        return
    await update.effective_message.reply_text("🔄 Restarting Daz...")
    await asyncio.sleep(0.5)
    _perform_restart()


def _should_respond_in_group(
    update: Update,
    bot_username: str,
    bot_id: int,
    wake_words: list[str] | None = None,
) -> tuple[bool, str]:
    msg = update.effective_message
    if not msg:
        return False, ""
    text = (msg.text or msg.caption or "").strip()
    if not text:
        return False, ""
    mention = f"@{bot_username}" if bot_username else ""

    if mention and mention.lower() in text.lower():
        cleaned = re.sub(re.escape(mention), "", text, flags=re.IGNORECASE).strip()
        return True, cleaned or text

    if msg.reply_to_message and msg.reply_to_message.from_user:
        if msg.reply_to_message.from_user.id == bot_id:
            return True, text

    if text.startswith("/ask "):
        return True, text[5:].strip()
    if re.match(r"^/instruction\b", text, re.IGNORECASE):
        return True, text

    if re.match(r"^(?:trainer|agent\s*one)\b", text, re.IGNORECASE):
        return False, ""

    for word in (wake_words or ["daz", "dazai"]):
        w = word.strip()
        if w and re.search(rf"(?i)(?<!\w){re.escape(w)}(?!\w)", text):
            return True, text

    return False, ""



async def _notify_owners(bot, owner_ids: set[int], message: str) -> None:
    for oid in sorted(owner_ids):
        try:
            await bot.send_message(chat_id=oid, text=message)
        except Exception as exc:
            logger.warning("Failed to notify owner %s: %s", oid, exc)


def _render_auto_template(val: object, vars_map: dict[str, object]) -> object:
    if isinstance(val, str):
        out = val
        for k, v in vars_map.items():
            out = out.replace("{" + k + "}", str(v))
        return out
    if isinstance(val, dict):
        return {k: _render_auto_template(v, vars_map) for k, v in val.items()}
    if isinstance(val, list):
        return [_render_auto_template(x, vars_map) for x in val]
    return val


async def _run_extra_automation(
    rule: dict,
    bot,
    agent: DazAgent | None,
    memory: MemoryStore,
    config: Config,
    chat_id: int,
    chat_title: str,
    user,
    message_id: int = 0,
) -> bool:
    atype = str(rule.get("action_type") or "").strip().lower()
    if atype not in {"welcome_member", "send_message", "telegram_action"}:
        return False
    try:
        params = json.loads(rule.get("params_json") or "{}")
    except Exception:
        params = {}
    uname = (getattr(user, "username", "") or "").lstrip("@")
    disp = getattr(user, "full_name", None) or getattr(user, "first_name", None) or str(getattr(user, "id", ""))
    vars_map = {
        "chat_id": chat_id,
        "chat": chat_title or str(chat_id),
        "user_id": getattr(user, "id", 0) or 0,
        "username": f"@{uname}" if uname else disp,
        "name": disp,
        "message_id": message_id or 0,
    }
    try:
        if atype in {"welcome_member", "send_message"}:
            txt = str(_render_auto_template(params.get("message_text") or "Welcome to {chat}, {name}!", vars_map))
            await bot.send_message(chat_id=chat_id, text=txt)
        elif atype == "telegram_action" and agent is not None:
            t_method = str(params.get("telegram_method") or "").strip()
            t_params = _render_auto_template(params.get("telegram_params") or {}, vars_map)
            if isinstance(t_params, dict):
                t_params.setdefault("chat_id", chat_id)
                await asyncio.to_thread(agent.toolbox.telegram_api, t_method, t_params)
        memory.mark_automation_fired(rule["id"], deactivate=bool(rule.get("one_shot")))
        memory.log_activity(
            chat_id=chat_id,
            action_type=f"automation_{atype}",
            summary=f"Executed automation #{rule['id']} ({atype}) for {disp}",
            details={"rule_id": rule["id"], "user_id": vars_map["user_id"]},
            source="automation",
        )
        return True
    except Exception as exc:
        logger.warning("Automation #%s (%s) failed: %s", rule.get("id"), atype, exc)
        return False


async def _process_message_automations(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
    memory: MemoryStore,
    config: Config,
) -> None:
    msg = update.effective_message
    chat = update.effective_chat
    user = update.effective_user
    if not msg or not chat or not user or chat.type == ChatType.PRIVATE:
        return
    msg_text = (msg.text or msg.caption or "").strip()
    rules = await asyncio.to_thread(
        memory.get_matching_automations, "message", chat.id, user.id, user.username or ""
    )
    if not rules:
        return
    sender_label = user.full_name or user.first_name or str(user.id)
    if user.username:
        sender_label += f" (@{user.username})"
    chat_label = chat.title or str(chat.id)
    for rule in rules:
        kw = str(rule.get("keyword_filter") or "").strip()
        if kw and kw.lower() not in msg_text.lower():
            continue
        atype = str(rule.get("action_type") or "").strip().lower()
        if atype in {"welcome_member", "send_message", "telegram_action"}:
            agent_ref = context.bot_data.get("agent")
            await _run_extra_automation(
                rule, context.bot, agent_ref, memory, config,
                chat.id, chat.title or str(chat.id), user, message_id=msg.message_id,
            )
            continue
        await asyncio.to_thread(memory.mark_automation_fired, rule["id"], bool(rule.get("one_shot")))
        if rule.get("notify_owner", 1):
            preview = msg_text or "[media/non-text message]"
            await _notify_owners(
                context.bot,
                config.owner_ids,
                f"🔔 Update from {chat_label}\n{sender_label} (id={user.id}) texted:\n{preview}",
            )


async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    config: Config = context.bot_data["config"]
    memory: MemoryStore = context.bot_data["memory"]
    agent: DazAgent = context.bot_data["agent"]
    msg = update.effective_message
    chat = update.effective_chat
    user = update.effective_user
    if not msg or not chat or not user or user.id == context.bot.id:
        return
    prev_msg_id = _LAST_MSG_ID_BY_CHAT.get(chat.id, 0)
    _LAST_MSG_ID_BY_CHAT[chat.id] = msg.message_id
    if user.username:
        memory.remember(f"_seen_user_{user.username.lstrip('@').lower()}", str(user.id))

    is_trainer_bot = False
    if user.is_bot:
        trainer_id = memory.recall("_trainer_bot_id").get("value")
        is_trainer_bot = bool(
            (trainer_id and str(user.id) == str(trainer_id))
            or "trainer" in (user.username or "").lower()
        )
        if not is_trainer_bot:
            return

    is_private = chat.type == ChatType.PRIVATE
    prompt = (msg.text or msg.caption or "").strip()

    if is_trainer_bot:
        if prompt.startswith(("✅ ", "⚠️ ", "🧪 ", "⏸️ ", "⏱️ ", "🔄 ")):
            return
        lock_raw = memory.recall("_trainer_bridge_lock_until").get("value")
        try:
            if lock_raw and float(lock_raw) > time.time():
                return
        except ValueError:
            pass
        turns = _BOT_CONSECUTIVE_TURNS.get(chat.id, 0)
        if turns >= 4:
            return
        _BOT_CONSECUTIVE_TURNS[chat.id] = turns + 1
    else:
        _BOT_CONSECUTIVE_TURNS[chat.id] = 0

    if not is_private:
        if not is_trainer_bot:
            await _process_message_automations(update, context, memory, config)
        if is_trainer_bot:
            # Bot-to-bot: Daz replies to every Trainer update, even when not a reply to him
            pass
        elif memory.should_require_wake_word(chat.id):
            wake_words = memory.get_wake_words()
            should_reply, cleaned = _should_respond_in_group(
                update,
                context.bot.username or "",
                context.bot.id,
                wake_words=wake_words,
            )
            if not should_reply:
                obs_text = prompt or ("[media]" if (msg.photo or msg.voice or msg.audio or msg.document) else "")
                chance = memory.get_random_reply_chance()
                cooldown_ok = (chance >= 100) or (time.time() - _LAST_RANDOM_REPLY_AT.get(chat.id, 0.0) >= 120)
                can_ambient = (
                    chance > 0
                    and bool(prompt)
                    and len(prompt) >= 12
                    and not prompt.startswith("/")
                    and not re.match(r"^(?:trainer|agent\s*one)\b", prompt, re.IGNORECASE)
                    and cooldown_ok
                    and random.randint(1, 100) <= chance
                )
                if can_ambient:
                    allowed_amb, _ = memory.evaluate_access(user.id, chat.id, chat.type, config.owner_ids)
                    if allowed_amb:
                        _LAST_RANDOM_REPLY_AT[chat.id] = time.time()
                        cleaned = prompt
                        should_reply = True
                if not should_reply:
                    if obs_text:
                        sender_label = user.full_name or user.first_name or str(user.id)
                        await asyncio.to_thread(memory.observe_group_message, chat.id, sender_label, obs_text)
                    return
            prompt = cleaned

    if is_trainer_bot:
        allowed, is_own = True, True
    else:
        allowed, is_own = memory.evaluate_access(user.id, chat.id, chat.type, config.owner_ids)
    if not allowed:
        if is_private and not is_own:
            await msg.reply_text("⛔ Sorry, I only obey my owner.")
        return

    replied = msg.reply_to_message
    has_direct_media = bool(msg.document or msg.photo or msg.sticker or msg.voice or msg.audio)
    has_replied_media = bool(replied and (replied.document or replied.photo or replied.sticker or replied.voice or replied.audio))
    if (has_direct_media or has_replied_media) and not is_own:
        await msg.reply_text("⛔ Unauthorized: only my owner can send tasks or files.")
        return

    saved_notes: list[str] = []
    latest_media_path = ""
    if has_direct_media:
        dl = await _download_media_from_message(msg, config.workspace_dir, "Uploaded")
        if dl:
            dest, note = dl
            latest_media_path = str(dest)
            saved_notes.append(note)
            if not prompt:
                if msg.voice or msg.audio:
                    prompt = f"I sent {dest.name}. Transcribe and respond to it using understand_audio."
                else:
                    prompt = f"I sent {dest.name}. Analyze it with understand_image (if it's an image) and tell me what's in it."
    if has_replied_media and replied is not None:
        dl_rep = await _download_media_from_message(replied, config.workspace_dir, "Replied")
        if dl_rep:
            dest_rep, note_rep = dl_rep
            if not latest_media_path:
                latest_media_path = str(dest_rep)
            saved_notes.append(note_rep)
            if not prompt:
                prompt = f"I replied to {dest_rep.name}. Inspect it."

    if not prompt:
        return

    if replied:
        rep_text = (replied.text or replied.caption or "").strip()
        if replied.from_user and replied.from_user.id == context.bot.id:
            who = "Daz (you)"
        elif replied.from_user:
            ru = replied.from_user
            ru_name = ru.full_name or ru.first_name or "User"
            ru_tag = f"@{ru.username}" if ru.username else "no-username"
            who = f"{ru_name} ({ru_tag}, id={ru.id})"
        else:
            who = "a message"
        if rep_text:
            saved_notes.append(f"[Replying to {who}: {rep_text[:1000]}]")
        else:
            saved_notes.append(f"[Replying to {who}]")

    if memory.get_active_provider() is None:
        extracted = _extract_provider_from_text(prompt)
        if extracted:
            base_url, model, api_key = extracted
            asyncio.create_task(context.bot.send_chat_action(chat_id=chat.id, action=ChatAction.TYPING))
            res = await asyncio.to_thread(
                agent.toolbox.add_ai_provider,
                base_url=base_url,
                api_key=api_key,
                model=model,
                activate=True,
            )
            if res.get("status") == "saved_and_activated":
                await msg.reply_text(
                    f"✅ Connected and activated AI API!\n"
                    f"Name: {res['name']}\n"
                    f"Model: {res['model']}\n"
                    f"Keyless: {res['keyless']}\n\n"
                    "Now send me any task in plain English!"
                )
            else:
                await msg.reply_text(f"❌ Could not connect to that API:\n{json.dumps(res, indent=2)}")
            return

        await msg.reply_text(
            "No AI API is connected yet. Just send me your API URL here in chat "
            "(e.g. `https://your-api.com/v1` or `https://your-api.com/v1 model llama3 key sk-...`) "
            "and I'll connect to it automatically!"
        )
        return

    saved_upload_note = ("\n".join(saved_notes) + "\n") if saved_notes else ""
    full_prompt = f"{saved_upload_note}{prompt}"
    chat_ctx = {
        "chat_id": chat.id,
        "chat_type": chat.type,
        "chat_title": chat.title or chat.first_name or "Direct Message",
        "sender_id": user.id,
        "sender_name": user.full_name or user.first_name or "Owner",
        "sender_username": user.username or "",
        "is_owner": is_own,
        "message_id": msg.message_id,
        "reply_to_message_id": replied.message_id if replied else 0,
        "previous_message_id": prev_msg_id,
        "latest_media_path": latest_media_path,
    }
    asyncio.create_task(context.bot.send_chat_action(chat_id=chat.id, action=ChatAction.TYPING))

    try:
        result = await asyncio.to_thread(agent.run_turn, chat.id, full_prompt, chat.type, chat_ctx)
        await send_agent_response(update, context, result)
    except Exception as exc:
        logger.exception("Error handling message")
        await msg.reply_text(f"❌ Error: {exc}")


async def handle_confirmation(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    query = update.callback_query
    if not query or not query.data:
        return
    config: Config = context.bot_data["config"]
    agent: DazAgent = context.bot_data["agent"]

    if not is_owner(query.from_user.id, config):
        await query.answer("Only the owner can approve or cancel commands.", show_alert=True)
        return

    await query.answer()
    action, token = query.data.split(":", 1)
    approved = action == "approve"
    await query.edit_message_text(
        f"{'✅ Approved' if approved else '❌ Cancelled'} by owner. Continuing..."
    )

    result = await asyncio.to_thread(agent.resume_approved_command, token, approved)
    await send_agent_response(update, context, result)


async def handle_chat_join_request(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    req = update.chat_join_request
    if not req:
        return
    config: Config = context.bot_data["config"]
    memory: MemoryStore = context.bot_data["memory"]
    u = req.from_user
    if u.username:
        memory.remember(f"_seen_user_{u.username.lstrip('@').lower()}", str(u.id))
    memory.remember(
        f"_pending_join_{req.chat.id}",
        json.dumps({"user_id": u.id, "username": u.username or "", "name": u.full_name or u.first_name or ""}),
    )
    rules = memory.get_matching_automations("join_request", req.chat.id, u.id, u.username or "")
    for rule in rules:
        if str(rule.get("action_type") or "").lower() in {"welcome_member", "send_message", "telegram_action"}:
            await _run_extra_automation(
                rule, context.bot, context.bot_data.get("agent"), memory, config,
                req.chat.id, req.chat.title or str(req.chat.id), u,
            )
            continue
        if rule.get("action_type") == "approve_join_request":
            try:
                await context.bot.approve_chat_join_request(chat_id=req.chat.id, user_id=u.id)
                memory.mark_automation_fired(rule["id"], deactivate=bool(rule.get("one_shot")))
                memory.log_activity(
                    chat_id=req.chat.id,
                    action_type="join_request_approved",
                    summary=f"Auto-approved join request from {u.full_name or u.first_name} (id={u.id})",
                    details={"rule_id": rule["id"], "user_id": u.id, "username": u.username or ""},
                    source="automation",
                )
                if rule.get("notify_owner", 1):
                    who = f"{u.full_name or u.first_name} (@{u.username})" if u.username else f"{u.full_name or u.first_name} (id={u.id})"
                    await _notify_owners(
                        context.bot,
                        config.owner_ids,
                        f"✅ Approved join request from {who} in {req.chat.title or req.chat.id}.",
                    )
            except Exception as exc:
                logger.warning("Failed to approve join request in %s: %s", req.chat.id, exc)
                if rule.get("notify_owner", 1):
                    await _notify_owners(
                        context.bot,
                        config.owner_ids,
                        f"⚠️ Failed to approve join request for {u.id} in {req.chat.title or req.chat.id}: {exc}",
                    )
            break


async def handle_chat_member(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    cm = update.chat_member
    if not cm:
        return
    old_status = cm.old_chat_member.status
    new_status = cm.new_chat_member.status
    if not (old_status in {"left", "kicked", "restricted"} and new_status == "member"):
        return
    config: Config = context.bot_data["config"]
    memory: MemoryStore = context.bot_data["memory"]
    u = cm.new_chat_member.user
    if u.username:
        memory.remember(f"_seen_user_{u.username.lstrip('@').lower()}", str(u.id))
    rules = memory.get_matching_automations("member_join", cm.chat.id, u.id, u.username or "")
    for rule in rules:
        if str(rule.get("action_type") or "").lower() in {"welcome_member", "send_message", "telegram_action"}:
            await _run_extra_automation(
                rule, context.bot, context.bot_data.get("agent"), memory, config,
                cm.chat.id, cm.chat.title or str(cm.chat.id), u,
            )
            continue
        if rule.get("action_type") == "promote_admin":
            try:
                params = json.loads(rule.get("params_json") or "{}")
                rights = params.get("rights") or {"can_manage_chat": True}
                await context.bot.promote_chat_member(chat_id=cm.chat.id, user_id=u.id, **rights)
                memory.mark_automation_fired(rule["id"], deactivate=bool(rule.get("one_shot")))
                memory.log_activity(
                    chat_id=cm.chat.id,
                    action_type="member_promoted",
                    summary=f"Auto-promoted {u.full_name or u.first_name} (id={u.id}) to admin",
                    details={"rule_id": rule["id"], "user_id": u.id, "username": u.username or ""},
                    source="automation",
                )
                if rule.get("notify_owner", 1):
                    who = f"{u.full_name or u.first_name} (@{u.username})" if u.username else f"{u.full_name or u.first_name} (id={u.id})"
                    await _notify_owners(
                        context.bot,
                        config.owner_ids,
                        f"👑 Promoted {who} to admin in {cm.chat.title or cm.chat.id}.",
                    )
            except Exception as exc:
                logger.warning("Failed to promote %s in %s: %s", u.id, cm.chat.id, exc)
                if rule.get("notify_owner", 1):
                    await _notify_owners(
                        context.bot,
                        config.owner_ids,
                        f"⚠️ Failed to promote {u.id} in {cm.chat.title or cm.chat.id}: {exc}",
                    )


async def _reminder_worker(application: Application) -> None:
    memory: MemoryStore = application.bot_data["memory"]
    while True:
        try:
            now_ts = time.time()
            due = await asyncio.to_thread(memory.get_due_tasks, now_ts)
            for task in due:
                try:
                    tcid = int(task["target_chat_id"])
                    raw_msg = str(task["message"] or "")
                    if raw_msg.startswith("__TG_ACTION__:"):
                        act_payload = json.loads(raw_msg[len("__TG_ACTION__:"):])
                        agent_ref: DazAgent | None = application.bot_data.get("agent")
                        if agent_ref is not None:
                            t_method = str(act_payload.get("method") or "").strip()
                            t_params = dict(act_payload.get("params") or {})
                            t_params.setdefault("chat_id", tcid)
                            await asyncio.to_thread(agent_ref.toolbox.telegram_api, t_method, t_params)
                    else:
                        await application.bot.send_message(
                            chat_id=tcid,
                            text=f"⏰ {raw_msg}",
                        )
                    await asyncio.to_thread(memory.add_message, tcid, "assistant", f"[Scheduled reminder #{task['id']}]: ⏰ {task['message']}")
                    await asyncio.to_thread(
                        memory.log_activity,
                        chat_id=tcid,
                        action_type="scheduled_reminder_fired",
                        summary=f"Sent scheduled reminder #{task['id']}: {str(task['message'])[:150]}",
                        details={"task_id": task["id"], "message": task["message"], "repeat_interval_sec": int(task.get("repeat_interval_sec") or 0)},
                        source="reminder_worker",
                    )
                except Exception as send_exc:
                    logger.warning("Reminder %s send failed: %s", task["id"], send_exc)
                    memory.log_activity(
                        chat_id=int(task["target_chat_id"]),
                        action_type="scheduled_reminder_error",
                        summary=f"Scheduled reminder #{task['id']} failed: {send_exc}",
                        details={"task_id": task["id"], "error": str(send_exc)},
                        source="reminder_worker",
                    )
                repeat = int(task.get("repeat_interval_sec") or 0)
                next_run = (now_ts + repeat) if repeat > 0 else None
                memory.mark_task_done(int(task["id"]), next_run_at=next_run)
        except Exception as exc:
            logger.warning("Reminder worker error: %s", exc)
        await asyncio.sleep(2)


async def _post_init(application: Application) -> None:
    # Each agent turn occupies one worker thread for its whole duration (LLM calls, tools).
    # The default pool is only min(32, cpu+4) threads, which is ~5 on small hosts, so a few
    # long turns would queue everything else (reminders, DB lookups, other chats).
    asyncio.get_running_loop().set_default_executor(
        ThreadPoolExecutor(max_workers=32, thread_name_prefix="daz_worker")
    )
    # Load every method from Telegram's official Bot API index in the background so the bot can run any
    # action (including methods newer than its seed list) without per-request doc lookups.
    try:
        _agent = application.bot_data.get("agent")
        _registry = _agent.toolbox.tg_layer2.registry if _agent else None
        if _registry is not None:
            threading.Thread(target=_registry.bootstrap_official_methods, name="tg_method_index", daemon=True).start()
    except Exception:
        logger.exception("Could not start Bot API method index loader")
    await application.bot.delete_webhook(drop_pending_updates=True)
    memory: MemoryStore = application.bot_data["memory"]
    memory.remember("_daz_bot_id", str(application.bot.id))
    if application.bot.username:
        memory.remember("_daz_bot_username", application.bot.username)
    asyncio.create_task(_reminder_worker(application))
    logger.info("Cleared any existing Telegram webhook and started reminder worker.")


def main() -> None:
    try:
        sys.stdout.reconfigure(line_buffering=True)
        sys.stderr.reconfigure(line_buffering=True)
    except Exception:
        pass
    _start_health_server(int(os.getenv("PORT", "10000")))
    config = Config()
    config.validate()
    memory = MemoryStore(config.db_path, database_url=config.database_url)
    agent = DazAgent(config, memory)
    threading.Thread(target=agent.toolbox.warmup_mirage, daemon=True).start()

    import secrets as _secrets
    bridge_secret = memory.recall("_daz_bridge_secret").get("value")
    if not bridge_secret:
        bridge_secret = _secrets.token_urlsafe(24)
        memory.remember("_daz_bridge_secret", bridge_secret)
    ext_url = os.getenv("RENDER_EXTERNAL_URL", "").strip().rstrip("/")
    if ext_url:
        memory.remember("_daz_service_url", ext_url)
    _BRIDGE_CONTEXT["secret"] = bridge_secret
    _BRIDGE_CONTEXT["agent"] = agent
    _BRIDGE_CONTEXT["config"] = config

    app = (
        Application.builder()
        .token(config.telegram_bot_token)
        .concurrent_updates(True)
        .connection_pool_size(32)
        .pool_timeout(10.0)
        .connect_timeout(10.0)
        .read_timeout(20.0)
        .write_timeout(30.0)
        .get_updates_connection_pool_size(2)
        .get_updates_read_timeout(20.0)
        .post_init(_post_init)
        .build()
    )
    app.bot_data["config"] = config
    app.bot_data["memory"] = memory
    app.bot_data["agent"] = agent

    app.add_handler(CommandHandler("start", cmd_start))
    app.add_handler(CommandHandler("whoami", cmd_whoami))
    app.add_handler(CommandHandler("debug", cmd_debug))
    app.add_handler(CommandHandler("reset", cmd_reset))
    app.add_handler(CommandHandler("env", cmd_env))
    app.add_handler(CommandHandler("memory", cmd_memory))
    app.add_handler(CommandHandler("learnings", cmd_learnings))
    app.add_handler(CommandHandler("apis", cmd_apis))
    app.add_handler(CommandHandler("methods", cmd_methods))
    app.add_handler(CommandHandler("providers", cmd_providers))
    app.add_handler(CommandHandler("addapi", cmd_addapi))
    app.add_handler(CommandHandler("randomreply", cmd_randomreply))
    app.add_handler(CommandHandler("restart", cmd_restart))
    app.add_handler(CommandHandler("ask", handle_message))
    app.add_handler(CommandHandler("instruction", handle_message))
    app.add_handler(ChatJoinRequestHandler(handle_chat_join_request))
    app.add_handler(ChatMemberHandler(handle_chat_member, ChatMemberHandler.CHAT_MEMBER))
    app.add_handler(CallbackQueryHandler(handle_confirmation, pattern=r"^(approve|deny):"))
    app.add_handler(
        MessageHandler(
            (filters.TEXT | filters.PHOTO | filters.VOICE | filters.AUDIO | filters.Document.ALL | filters.Sticker.ALL) & ~filters.COMMAND,
            handle_message,
        )
    )

    logger.info("Daz %s starting polling...", BOT_VERSION)
    app.run_polling(
        poll_interval=0.0,
        timeout=10,
        drop_pending_updates=True,
        allowed_updates=Update.ALL_TYPES,
    )


if __name__ == "__main__":
    main()
