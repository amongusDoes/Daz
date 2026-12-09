import asyncio
import json
import logging
import os
import sys
from pathlib import Path

from telegram import InlineKeyboardButton, InlineKeyboardMarkup, Update
from telegram.constants import ChatAction, ChatType
from telegram.ext import (
    Application,
    CallbackQueryHandler,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

from agent import AgentResponse, DazAgent
from config import Config
from memory import MemoryStore
from tools import get_environment_profile

logging.basicConfig(
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger("Daz")

TELEGRAM_MAX_LEN = 4000


def is_owner(user_id: int | None, config: Config) -> bool:
    return user_id is not None and user_id in config.owner_ids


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
        await context.bot.send_message(
            chat_id=chat_id,
            text=chunk,
            reply_to_message_id=update.effective_message.message_id if update.effective_message and idx == 0 else None,
            reply_markup=markup,
        )

    for attachment in result.attachments:
        file_path = Path(attachment["path"])
        if file_path.exists():
            with file_path.open("rb") as f:
                await context.bot.send_document(
                    chat_id=chat_id,
                    document=f,
                    caption=attachment.get("caption") or None,
                )

    if result.restart_requested:
        await asyncio.sleep(1)
        _perform_restart()


async def cmd_start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    config: Config = context.bot_data["config"]
    uid = update.effective_user.id if update.effective_user else None
    authorized = is_owner(uid, config)
    status = "Authorized Owner ✅" if authorized else "Unauthorized ❌ (Add your ID to OWNER_IDS in .env)"
    await update.effective_message.reply_text(
        f"Hey, I'm Daz — your autonomous AI agent.\n"
        f"Your User ID: {uid}\n"
        f"Status: {status}\n\n"
        "Talk to me in plain English in private chat, or @mention/reply to me in groups. "
        "You can also send me any keyless or keyed AI API URL to add/switch providers."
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


async def cmd_providers(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    config: Config = context.bot_data["config"]
    if not is_owner(update.effective_user.id if update.effective_user else None, config):
        await update.effective_message.reply_text("⛔ Unauthorized.")
        return
    memory: MemoryStore = context.bot_data["memory"]
    providers = memory.list_providers()
    text = json.dumps(providers, indent=2, ensure_ascii=False) if providers else "No AI providers configured."
    await update.effective_message.reply_text(f"AI Providers:\n{text}")


async def cmd_addapi(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Quick command: /addapi <base_url> [model] [api_key]"""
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
    await context.bot.send_chat_action(chat_id=update.effective_chat.id, action=ChatAction.TYPING)
    res = await asyncio.to_thread(
        agent.toolbox.add_ai_provider,
        base_url=base_url,
        api_key=api_key,
        model=model,
        activate=True,
    )
    await update.effective_message.reply_text(json.dumps(res, indent=2))


async def cmd_restart(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    config: Config = context.bot_data["config"]
    if not is_owner(update.effective_user.id if update.effective_user else None, config):
        await update.effective_message.reply_text("⛔ Unauthorized.")
        return
    await update.effective_message.reply_text("🔄 Restarting Daz...")
    await asyncio.sleep(0.5)
    _perform_restart()


def _should_respond_in_group(update: Update, bot_username: str, bot_id: int) -> tuple[bool, str]:
    msg = update.effective_message
    if not msg or not msg.text:
        return False, ""
    text = msg.text.strip()
    mention = f"@{bot_username}" if bot_username else ""

    if mention and mention.lower() in text.lower():
        cleaned = text.replace(mention, "").replace(mention.lower(), "").strip()
        return True, cleaned or text

    if msg.reply_to_message and msg.reply_to_message.from_user:
        if msg.reply_to_message.from_user.id == bot_id:
            return True, text

    if text.startswith("/ask "):
        return True, text[5:].strip()

    return False, ""


async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    config: Config = context.bot_data["config"]
    agent: DazAgent = context.bot_data["agent"]
    msg = update.effective_message
    chat = update.effective_chat
    user = update.effective_user
    if not msg or not chat or not user:
        return

    is_private = chat.type == ChatType.PRIVATE
    prompt = (msg.text or msg.caption or "").strip()

    saved_upload_note = ""
    if msg.document and is_private:
        if not is_owner(user.id, config):
            await msg.reply_text("⛔ Unauthorized: only my owner can send tasks or files.")
            return
        tg_file = await msg.document.get_file()
        dest = config.workspace_dir / (msg.document.file_name or f"upload_{msg.document.file_unique_id}")
        await tg_file.download_to_drive(custom_path=dest)
        saved_upload_note = f"[Uploaded file saved to workspace: {dest.name}]\n"
        if not prompt:
            prompt = f"I uploaded {dest.name}. Inspect it and summarize what's inside."

    if not is_private:
        should_reply, cleaned = _should_respond_in_group(
            update,
            context.bot.username or "",
            context.bot.id,
        )
        if not should_reply:
            return
        prompt = cleaned

    if not prompt:
        return

    if not is_owner(user.id, config):
        await msg.reply_text("⛔ Sorry, I only obey my owner.")
        return

    full_prompt = f"{saved_upload_note}{prompt}"
    await context.bot.send_chat_action(chat_id=chat.id, action=ChatAction.TYPING)

    try:
        result = await asyncio.to_thread(agent.run_turn, chat.id, full_prompt, chat.type)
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


def main() -> None:
    config = Config()
    config.validate()
    memory = MemoryStore(config.db_path)
    agent = DazAgent(config, memory)

    app = Application.builder().token(config.telegram_bot_token).build()
    app.bot_data["config"] = config
    app.bot_data["memory"] = memory
    app.bot_data["agent"] = agent

    app.add_handler(CommandHandler("start", cmd_start))
    app.add_handler(CommandHandler("whoami", cmd_whoami))
    app.add_handler(CommandHandler("reset", cmd_reset))
    app.add_handler(CommandHandler("env", cmd_env))
    app.add_handler(CommandHandler("memory", cmd_memory))
    app.add_handler(CommandHandler("providers", cmd_providers))
    app.add_handler(CommandHandler("addapi", cmd_addapi))
    app.add_handler(CommandHandler("restart", cmd_restart))
    app.add_handler(CommandHandler("ask", handle_message))
    app.add_handler(CallbackQueryHandler(handle_confirmation, pattern=r"^(approve|deny):"))
    app.add_handler(MessageHandler((filters.TEXT | filters.Document.ALL) & ~filters.COMMAND, handle_message))

    logger.info("Daz Telegram AI Agent starting...")
    app.run_polling(allowed_updates=Update.ALL_TYPES)


if __name__ == "__main__":
    main()
