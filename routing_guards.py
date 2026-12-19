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
