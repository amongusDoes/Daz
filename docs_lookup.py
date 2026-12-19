from functools import lru_cache
import json
import logging
import re
from typing import Any
from urllib.parse import quote_plus

import requests
from requests.adapters import HTTPAdapter
from bs4 import BeautifulSoup

_HTTP = requests.Session()
_HTTP.mount("https://", HTTPAdapter(pool_connections=5, pool_maxsize=10))

logger = logging.getLogger("Daz.Docs")

DOCS_SEARCH_BASE = "https://docs-bot-ycm4.onrender.com/api/search?format=html&limit=100&q="

# Curated core methods so Layer 1 stays tiny, accurate, and deterministic
CORE_METHODS: dict[str, dict[str, Any]] = {
    "sendMessage": {"params": ["chat_id", "text", "reply_parameters?", "ephemeral_message_parameters?"], "desc": "Send a text message (use ephemeral_message_parameters: {receiver_user_id} for invisible user-only ephemeral msg)"},
    "sendRichMessage": {"params": ["chat_id", "rich_message", "reply_parameters?", "ephemeral_message_parameters?"], "desc": "Send a native Telegram Bot API 10.1+ RichMessage with {markdown|html|blocks} (supports tables, <details> collapsibles, checklists, headings, quotes, <tg-reference>, math, up to 32k chars)"},
    "editMessageText": {"params": ["chat_id", "message_id", "text"], "desc": "Edit a message previously sent by the bot"},
    "pinChatMessage": {"params": ["chat_id", "message_id", "disable_notification?"], "desc": "Pin a message in a group/channel"},
    "unpinChatMessage": {"params": ["chat_id", "message_id?"], "desc": "Unpin a specific or latest pinned message"},
    "deleteMessage": {"params": ["chat_id", "message_id"], "desc": "Delete a message"},
    "deleteEphemeralMessage": {"params": ["chat_id", "ephemeral_message_id"], "desc": "Delete an ephemeral message"},
    "setMessageReaction": {"params": ["chat_id", "message_id", "reaction"], "desc": "React to a message with emoji array [{\"type\":\"emoji\",\"emoji\":\"😂\"}]"},
    "setChatTitle": {"params": ["chat_id", "title"], "desc": "Change group/channel title"},
    "setChatDescription": {"params": ["chat_id", "description?"], "desc": "Change group/channel description"},
    "setChatPhoto": {"params": ["chat_id", "photo"], "desc": "Set group photo (requires attached/replied photo file_id)"},
    "deleteChatPhoto": {"params": ["chat_id"], "desc": "Delete the group/channel photo"},
    "banChatMember": {"params": ["chat_id", "user_id", "until_date?"], "desc": "Kick/ban a user from the group"},
    "unbanChatMember": {"params": ["chat_id", "user_id", "only_if_banned?"], "desc": "Unban a user"},
    "approveChatJoinRequest": {"params": ["chat_id", "user_id"], "desc": "Approve a pending join request"},
    "declineChatJoinRequest": {"params": ["chat_id", "user_id"], "desc": "Decline a pending join request"},
    "promoteChatMember": {"params": ["chat_id", "user_id", "can_manage_chat?", "can_delete_messages?", "can_pin_messages?", "can_invite_users?", "can_restrict_members?", "can_change_info?"], "desc": "Promote or demote a member"},
    "restrictChatMember": {"params": ["chat_id", "user_id", "permissions"], "desc": "Mute or restrict a member"},
    "createChatInviteLink": {"params": ["chat_id", "name?", "member_limit?"], "desc": "Create a group invite link"},
    "getChat": {"params": ["chat_id"], "desc": "Get chat info, pinned message/rules, description, or a user bio"},
    "getChatAdministrators": {"params": ["chat_id"], "desc": "List admins and the group owner/creator (status='creator') — call for owner/creator/admin/call-owner questions"},
    "getChatMemberCount": {"params": ["chat_id"], "desc": "Count members in the chat"},
    "getChatMember": {"params": ["chat_id", "user_id"], "desc": "Get info about a member"},
    "sendPoll": {"params": ["chat_id", "question", "options"], "desc": "Send a poll (options is list of {\"text\": \"...\"})"},
    "setMyName": {"params": ["name?"], "desc": "Change bot's own name"},
    "setMyDescription": {"params": ["description?"], "desc": "Change bot's own description"},
}


@lru_cache(maxsize=1)
def format_core_methods_for_prompt() -> str:
    lines = []
    for name, info in CORE_METHODS.items():
        params = ", ".join(info["params"])
        lines.append(f"- {name}({params}): {info['desc']}")
    return "\n".join(lines)


def search_bot_api_docs(query: str, timeout: int = 12) -> list[dict[str, Any]]:
    """Query the live Bot API docs search endpoint and extract method names + descriptions."""
    q = (query or "").strip()
    if not q:
        return []
    url = f"{DOCS_SEARCH_BASE}{quote_plus(q)}"
    try:
        resp = _HTTP.get(url, timeout=timeout, headers={"User-Agent": "DazBot/2.0"})
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")
        results: list[dict[str, Any]] = []
        seen: set[str] = set()

        # Extract candidate method headings / code blocks / list items
        for tag in soup.find_all(["h1", "h2", "h3", "h4", "li", "tr", "div", "p", "a"]):
            text = " ".join(tag.get_text(" ", strip=True).split())
            if not text or len(text) < 4:
                continue
            m = re.match(r"^([a-z][a-zA-Z0-9]{3,45})\b(.*)$", text)
            if not m:
                continue
            method_name = m.group(1)
            # Bot API methods are camelCase (e.g., sendMessage, setChatTitle)
            if not any(c.isupper() for c in method_name):
                continue
            if method_name in seen:
                continue
            seen.add(method_name)
            summary = m.group(2).strip(" -:\u2014")[:240]
            results.append({"method": method_name, "summary": summary, "source_url": url})
            if len(results) >= 15:
                break

        return results
    except Exception as exc:
        logger.warning("Docs search failed for %r: %s", q, exc)
        return []


def build_methods_export_text(saved_commands: list[dict[str, Any]], cached_methods: list[dict[str, Any]]) -> str:
    """Build a clean, readable text file listing all core, cached, and saved custom commands."""
    lines = [
        "DAZ — TELEGRAM BOT API METHODS & SAVED COMMANDS",
        "=" * 52,
        "",
        "1. CORE BOT API METHODS",
        "-" * 24,
    ]
    for name, info in CORE_METHODS.items():
        params = ", ".join(info["params"])
        lines.append(f"{name}({params})")
        lines.append(f"  -> {info['desc']}")

    lines.extend(["", "2. SAVED CUSTOM COMMANDS", "-" * 24])
    if saved_commands:
        for cmd in saved_commands:
            lines.append(f"Trigger: {cmd['trigger']}")
            lines.append(f"  Method: {cmd['method']}")
            lines.append(f"  Params: {json.dumps(cmd.get('params', {}), ensure_ascii=False)}")
            if cmd.get("description"):
                lines.append(f"  Desc: {cmd['description']}")
    else:
        lines.append("(No custom commands saved yet.)")

    lines.extend(["", "3. DISCOVERED / CACHED BOT API METHODS", "-" * 38])
    if cached_methods:
        for m in cached_methods:
            lines.append(f"{m['method_name']}: {m.get('summary', '')}")
    else:
        lines.append("(None cached yet — Daz caches methods automatically as you use docs lookup.)")

    return "\n".join(lines) + "\n"
