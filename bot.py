import asyncio
import json
import logging
import os
import threading
from collections import defaultdict, deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse, urlunparse

import requests
from dotenv import load_dotenv
from telegram import Update
from telegram.constants import ChatAction
from telegram.ext import Application, CommandHandler, ContextTypes, MessageHandler, filters

load_dotenv()

logging.basicConfig(
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger("Daz")

TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
AI_BASE_URL = os.getenv("AI_BASE_URL", "").strip()
AI_API_KEY = os.getenv("AI_API_KEY", "").strip()
AI_MODEL = os.getenv("AI_MODEL", "gpt-4o-mini").strip()
OWNER_IDS = {
    int(x.strip())
    for x in os.getenv("OWNER_IDS", "").split(",")
    if x.strip().lstrip("-").isdigit()
}
MAX_HISTORY = int(os.getenv("MAX_HISTORY_TURNS", "10"))
TELEGRAM_MAX_LEN = 4000

CHAT_HISTORY: dict[int, deque[tuple[str, str]]] = defaultdict(lambda: deque(maxlen=MAX_HISTORY))


class _HealthHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        payload = json.dumps({"status": "ok", "bot": "Daz", "mode": "simple-chatbot"}).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_HEAD(self) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()

    def log_message(self, format: str, *args: object) -> None:
        return


def _start_health_server() -> None:
    port = int(os.getenv("PORT", "10000"))
    server = ThreadingHTTPServer(("0.0.0.0", port), _HealthHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    logger.info("Health server listening on port %s", port)


def _extract_reply_text(data: object) -> str:
    if isinstance(data, str):
        return data.strip()
    if isinstance(data, list) and data:
        parts = [str(item).strip() for item in data if item is not None and str(item).strip()]
        if parts:
            return "\n".join(parts)
    if isinstance(data, dict):
        choices = data.get("choices")
        if isinstance(choices, list) and choices:
            msg = choices[0].get("message") or {}
            if isinstance(msg, dict) and msg.get("content"):
                return str(msg["content"]).strip()
            if isinstance(choices[0], dict) and choices[0].get("text"):
                return str(choices[0]["text"]).strip()
        for key in ("result", "response", "answer", "reply", "message", "text", "content", "output", "data"):
            val = data.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
            if isinstance(val, list) and val:
                nested = _extract_reply_text(val)
                if nested:
                    return nested
            if isinstance(val, dict):
                nested = _extract_reply_text(val)
                if nested:
                    return nested
        if data.get("error"):
            return f"API error: {data['error']}"
    return ""


def _call_ai(chat_id: int, user_text: str) -> str:
    if not AI_BASE_URL:
        return "AI_BASE_URL is not configured."

    history_lines = []
    for role, msg in CHAT_HISTORY[chat_id]:
        history_lines.append(f"{role}: {msg}")
    history_lines.append(f"User: {user_text}")
    full_prompt = (
        "You are Daz, a helpful, concise Telegram chatbot.\n\n"
        + "\n".join(history_lines)
        + "\nAssistant:"
    )

    headers = {
        "Accept": "application/json",
        "User-Agent": "DazAIAgent/1.0",
    }
    if AI_API_KEY:
        headers["Authorization"] = f"Bearer {AI_API_KEY}"

    parsed = urlparse(AI_BASE_URL)
    is_query_api = bool(parsed.query) or AI_BASE_URL.endswith("?")

    if is_query_api:
        qs = parse_qs(parsed.query, keep_blank_values=True)
        params: dict[str, str] = {}
        target_key = None
        for k, vals in qs.items():
            val = vals[0] if vals else ""
            if val == "" and target_key is None:
                target_key = k
            else:
                params[k] = val
        if target_key is None:
            target_key = "prompt"
        params[target_key] = full_prompt
        clean_url = urlunparse((parsed.scheme, parsed.netloc, parsed.path, "", "", ""))

        resp = requests.get(clean_url, params=params, headers=headers, timeout=45)
        if resp.status_code in (400, 404, 405, 414, 415, 422):
            resp = requests.post(clean_url, json=params, headers=headers, timeout=45)
            if resp.status_code in (400, 404, 405, 415, 422):
                resp = requests.post(clean_url, data=params, headers=headers, timeout=45)
    else:
        url = AI_BASE_URL.rstrip("/")
        if not url.endswith("/chat/completions"):
            url = f"{url}/chat/completions"
        messages = [{"role": "system", "content": "You are Daz, a helpful, concise Telegram chatbot."}]
        for role, msg in CHAT_HISTORY[chat_id]:
            messages.append({"role": "user" if role == "User" else "assistant", "content": msg})
        messages.append({"role": "user", "content": user_text})
        resp = requests.post(
            url,
            json={"model": AI_MODEL, "messages": messages},
            headers={**headers, "Content-Type": "application/json"},
            timeout=45,
        )

    resp.raise_for_status()
    try:
        reply = _extract_reply_text(resp.json())
    except ValueError:
        reply = resp.text.strip()

    if not reply:
        logger.warning("Empty reply extracted from AI response: %s", resp.text[:500])
        reply = "I didn't get a response from the AI endpoint."

    CHAT_HISTORY[chat_id].append(("User", user_text))
    CHAT_HISTORY[chat_id].append(("Assistant", reply))
    return reply


def _is_authorized(update: Update) -> bool:
    if not OWNER_IDS:
        return True
    user = update.effective_user
    return bool(user and user.id in OWNER_IDS)


async def cmd_start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not update.message:
        return
    await update.message.reply_text("Hey! I'm Daz. Send me a message to chat, or /clear to reset our conversation.")


async def cmd_clear(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not update.message or not update.effective_chat:
        return
    CHAT_HISTORY[update.effective_chat.id].clear()
    await update.message.reply_text("Conversation cleared.")


async def cmd_whoami(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not update.message or not update.effective_user:
        return
    await update.message.reply_text(f"Your Telegram user ID is `{update.effective_user.id}`.", parse_mode="Markdown")


async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not update.message or not update.effective_chat or not update.message.text:
        return
    if not _is_authorized(update):
        return

    chat_id = update.effective_chat.id
    user_text = update.message.text.strip()
    if not user_text:
        return

    await context.bot.send_chat_action(chat_id=chat_id, action=ChatAction.TYPING)
    try:
        reply = await asyncio.to_thread(_call_ai, chat_id, user_text)
    except Exception as exc:
        logger.exception("AI request failed")
        reply = f"Error calling AI endpoint: {exc}"

    for i in range(0, len(reply), TELEGRAM_MAX_LEN):
        await update.message.reply_text(reply[i : i + TELEGRAM_MAX_LEN])


def main() -> None:
    if not TELEGRAM_BOT_TOKEN:
        raise RuntimeError("TELEGRAM_BOT_TOKEN is required")

    _start_health_server()
    app = Application.builder().token(TELEGRAM_BOT_TOKEN).build()
    app.add_handler(CommandHandler("start", cmd_start))
    app.add_handler(CommandHandler("clear", cmd_clear))
    app.add_handler(CommandHandler("whoami", cmd_whoami))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))

    logger.info("Starting Daz simple chatbot...")
    app.run_polling(drop_pending_updates=True)


if __name__ == "__main__":
    main()
