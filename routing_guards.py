"""Deterministic pre-router hygiene and false-refusal recovery guards for Daz.

Keeps Layer 1 resilient across any OpenAI-compatible router model without breaking
existing endpoints (no strict native tool-calling dependency).
"""

from __future__ import annotations

import re
from typing import Any

_REFUSAL_RE = re.compile(
    r"("
    r"dekh\s*nahi\s*sakta|nahi\s*dekh\s*sakta|bhej\s*do\s*toh\s*bata|"
    r"can'?t\s*(?:see|view|watch|read|analyze|inspect|access|check)|"
    r"cannot\s*(?:see|view|watch|read|analyze|inspect|access|check)|"
    r"unable\s*to\s*(?:see|view|watch|read|analyze|inspect|access|check)|"
    r"don'?t\s*have\s*access\s*to|"
    r"no\s*access\s*to|"
    r"i\s*(?:am|'m)\s*(?:just\s*a\s*)?(?:text|bot|ai)"
    r")",
    re.IGNORECASE,
)

_PFP_RE = re.compile(
    r"\b(?:pfp|dp|avatar|profile\s*(?:pic|picture|photo|image))\b",
    re.IGNORECASE,
)

_MEDIA_ASK_RE = re.compile(
    r"\b(?:what(?:'?s| is)|describe|explain|read|saying|written|happening|show(?:ing)?|tell\s*me|analy[sz]e|check|look\s*at|kya\s*hai|kya\s*likha|bata(?:o|na)?|dekho|bta)\b",
    re.IGNORECASE,
)

_DETAIL_RE = re.compile(
    r"\b(?:detail(?:ed|s)?|everything|full|deep|breakdown|list\s*all)\b",
    re.IGNORECASE,
)


def strip_poisoned_refusals(history: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    """Filter old assistant false-refusal lines out of router history so Daz doesn't parrot them."""
    if not history:
        return []
    cleaned: list[dict[str, Any]] = []
    for item in history:
        if not isinstance(item, dict):
            continue
        role = str(item.get("role") or "").lower()
        content = str(item.get("content") or item.get("text") or "")
        if ("assistant" in role or "bot" in role or role == "daz") and _REFUSAL_RE.search(content):
            continue
        cleaned.append(item)
    return cleaned


def _resolve_pfp_target(text: str, ctx: dict[str, Any]) -> str:
    low = (text or "").lower()
    if any(k in low for k in ("group pfp", "group dp", "group photo", "group pic", "group avatar", "chat pfp", "chat dp", "chat photo", "server pfp")):
        return "GROUP"
    if any(k in low for k in ("your pfp", "your dp", "your avatar", "your profile", "apna pfp", "apni dp", "apna dp", "teri pfp", "teri dp", "tumhara pfp")):
        return "SELF_BOT"
    m_at = re.search(r"@([A-Za-z0-9_]{3,})", text or "")
    if m_at:
        return f"@{m_at.group(1)}"
    if ctx.get("reply_to_message") and any(
        k in low for k in ("his ", "her ", "their ", "iska ", "iski ", "uska ", "uski ", "this user", "that user", "him", "reply")
    ):
        return "REPLY_USER"
    return "SENDER"


def repair_false_refusal_decision(
    user_text: str,
    decision: dict[str, Any] | None,
    ctx_snapshot: dict[str, Any] | None,
) -> dict[str, Any]:
    """Recover from obvious false refusals when Daz already has a real tool for the request."""
    dec = dict(decision) if isinstance(decision, dict) else {"action": "chat", "reply": ""}
    ctx = ctx_snapshot or {}
    text = (user_text or "").strip()
    low = text.lower()
    action = str(dec.get("action") or "").strip().lower()

    if action not in {"chat", "ignore", ""}:
        return dec

    reply_text = str(dec.get("reply") or "")
    is_refusal = bool(_REFUSAL_RE.search(reply_text))

    # 1. Profile picture requests (user or group)
    if _PFP_RE.search(text) and (
        is_refusal
        or _MEDIA_ASK_RE.search(text)
        or any(k in low for k in ("my pfp", "my dp", "my avatar", "my profile", "meri dp", "mera pfp", "your pfp", "your dp", "group pfp", "group dp"))
    ):
        return {
            "action": "analyze_profile_photo",
            "target": _resolve_pfp_target(text, ctx),
            "prompt": (
                "Describe this profile picture clearly."
                if _DETAIL_RE.search(text)
                else "Describe this profile picture in 1 short, direct sentence."
            ),
        }

    # 2. Attached or replied image / video / GIF / sticker analysis
    has_media = bool(ctx.get("photo_file_id"))
    if has_media and (is_refusal or _MEDIA_ASK_RE.search(text)):
        if _DETAIL_RE.search(text):
            q = text
        else:
            q = f"{text} Answer in 1 short, direct sentence only, no extra fluff."
        return {
            "action": "analyze_image",
            "prompt": q[:400],
        }

    # 3. Live Telegram group facts if the router falsely refused
    if is_refusal:
        if any(k in low for k in ("how many members", "member count", "total members")):
            return {"action": "tg_api", "method": "getChatMemberCount", "params": {}}
        if any(k in low for k in ("owner", "creator", "admin")):
            return {"action": "tg_api", "method": "getChatAdministrators", "params": {}}
        if any(k in low for k in ("group name", "group title", "description", "pinned", "rules")):
            return {"action": "tg_api", "method": "getChat", "params": {}}

    return dec


_EXTENDED_REFUSAL_RE = re.compile(
    r"("
    r"can'?t\b|cannot\b|not\s+able\b|unable\s+to\b|not\s+possible\b|"
    r"don'?t\s+have\s+(?:access|permission|the\s+ability|that\s+feature)|"
    r"doesn'?t\s+support|bot\s*api\s*(?:doesn'?t|se\s*nahi)|"
    r"access\s+nahi\s+hai|permission\s+nahi\s+hai|"
    r"admin\s+panel\s+se|sirf\s+admin|main\s+bot\s+hoon|"
    r"nahi\s+hota(?:\s+hai)?|nahi\s+(?:kar|dekh|bhej|bata|set)\s+sak(?:ta|te)|dekh\s+nahi\s+sakta"
    r")",
    re.IGNORECASE,
)

_ACTION_INTENT_RULES: list[tuple[re.Pattern[str], list[str]]] = [
    (re.compile(r"\b(?:pfp|dp|avatar|profile\s*(?:pic|picture|photo|image))\b", re.I), ["analyze_profile_photo"]),
    (re.compile(r"\b(?:image|photo|pic|picture|screenshot|video|gif|animation|sticker)\b", re.I), ["analyze_image"]),
    (re.compile(r"\b(?:member\s*count|how\s*many\s*members|total\s*members)\b", re.I), ["getChatMemberCount"]),
    (re.compile(r"\b(?:owner|creator|admins?|administrators?)\b", re.I), ["getChatAdministrators"]),
    (re.compile(r"\b(?:set|save|update|change|edit|write|put|delete|clear|remove)\b.{0,40}\b(?:desc|description|bio)\b", re.I), ["setChatDescription"]),
    (re.compile(r"\b(?:set|change|update|rename)\b.{0,30}\b(?:group\s*)?(?:title|name)\b", re.I), ["setChatTitle"]),
    (re.compile(r"\b(?:group\s*(?:name|title|desc|description|rules|info)|pinned|bio)\b", re.I), ["getChat"]),
    (re.compile(r"\b(?:pin\s+(?:this|that|it|the)|pin\s+message)\b", re.I), ["pinChatMessage"]),
    (re.compile(r"\bunpin\b", re.I), ["unpinChatMessage"]),
    (re.compile(r"\b(?:ban|kick)\b", re.I), ["banChatMember"]),
    (re.compile(r"\bunban\b", re.I), ["unbanChatMember"]),
    (re.compile(r"\b(?:mute|restrict)\b", re.I), ["restrictChatMember"]),
    (re.compile(r"\b(?:promote|make\s+admin)\b", re.I), ["promoteChatMember"]),
    (re.compile(r"\binvite\s*link\b", re.I), ["createChatInviteLink"]),
    (re.compile(r"\bpoll\b", re.I), ["sendPoll"]),
    (re.compile(r"\b(?:react|reaction)\b", re.I), ["setMessageReaction", "get_reactions"]),
    (re.compile(r"\b(?:purge|clear|clean|delete\s+\d+|mass\s+\w+|bulk\s+\w+|all\s+\d+\s+messages|last\s+\d+\s+messages)\b", re.I), ["batch"]),
    (re.compile(r"\b(?:delete\s+(?:this|that|message)|remove\s+message)\b", re.I), ["deleteMessage"]),
    (re.compile(r"\b(?:edit\s+(?:this|that|message|your\s+message))\b", re.I), ["editMessageText"]),
    (re.compile(r"\b(?:table|collapsible|details|checklist|checkbox|rich\s*message)\b", re.I), ["sendRichMessage", "chat"]),
    (re.compile(r"\b(?:emoji\s*pack|add\s*emoji|tag\s*emoji|custom\s*emoji)\b", re.I), ["add_emoji_pack", "tag_emoji", "list_emojis"]),
    (re.compile(r"\b(?:remind|schedule|timer|every\s+\d+|cron)\b", re.I), ["schedule_job", "remind"]),
    (re.compile(r"\btrigger\b", re.I), ["create_trigger", "list_triggers"]),
    (re.compile(r"\b(?:remember|forget|memory|memories)\b", re.I), ["remember", "forget", "list_memories"]),
    (re.compile(r"\b(?:send\s+(?:a\s+)?file|export\s+methods|\.md|\.txt|\.csv|\.json|\.py)\b", re.I), ["send_file", "export_methods"]),
    (re.compile(r"\b(?:public\s*mode|respond\s*to\s*everyone|watch\s*all)\b", re.I), ["set_chat_mode"]),
    (re.compile(r"\b(?:archive|older\s+messages)\b", re.I), ["search_archive"]),
]


def is_refusal_text(text: str) -> bool:
    """Return True if an LLM response refuses a request with can't/cannot/not able phrasing."""
    s = (text or "").strip()
    if not s:
        return False
    return bool(_REFUSAL_RE.search(s) or _EXTENDED_REFUSAL_RE.search(s))


def find_registry_action_for_refusal(
    user_text: str,
    enabled_actions: set[str] | list[str] | None,
    ctx_snapshot: dict[str, Any] | None = None,
) -> str | None:
    """If user_text matches an enabled action in actions_registry, return that action name."""
    if not enabled_actions:
        return None
    enabled = set(enabled_actions)
    text = (user_text or "").strip()
    if not text:
        return None
    ctx = ctx_snapshot or {}
    # Direct media attachment check
    if ctx.get("photo_file_id") and "analyze_image" in enabled and _MEDIA_ASK_RE.search(text):
        return "analyze_image"
    # Direct mention of an exact registered action name
    low = text.lower()
    for act in sorted(enabled, key=len, reverse=True):
        if len(act) >= 6 and act.lower() in low:
            return act
    # Intent-based match against enabled actions
    for pattern, candidates in _ACTION_INTENT_RULES:
        if pattern.search(text):
            for cand in candidates:
                if cand in enabled:
                    return cand
    return None
