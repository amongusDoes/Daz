import json
import logging
import re
from typing import Any

from layer1 import call_llm

logger = logging.getLogger("Daz.Learning")


def _format_transcript(messages: list[dict[str, Any]], max_chars: int = 4500) -> str:
    lines: list[str] = []
    total = 0
    for m in messages[-60:]:
        author = m.get("author") or (f"@{m['username']}" if m.get("username") else "User")
        if m.get("is_bot"):
            author = f"{author} (bot)"
        reply_to = m.get("reply_to") or ""
        text = (m.get("text") or "").strip().replace("\n", " ")[:220]
        if not text:
            continue
        if reply_to:
            line = f"{author} [replying to {reply_to[:80]}]: {text}"
        else:
            line = f"{author}: {text}"
        if total + len(line) + 1 > max_chars:
            break
        lines.append(line)
        total += len(line) + 1
    return "\n".join(lines)


def _extract_json_obj(raw: str) -> dict[str, Any]:
    text = (raw or "").strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    if fence:
        text = fence.group(1).strip()
    else:
        brace = re.search(r"(\{.*\})", text, flags=re.DOTALL)
        if brace:
            text = brace.group(1).strip()
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except ValueError:
        pass
    return {}


def distill_conversation_to_draft(
    base_url: str,
    messages: list[dict[str, Any]],
    source_label: str,
    api_key: str = "",
    model: str = "gpt-4o-mini",
) -> dict[str, Any]:
    """Organize observed messages into a reviewable knowledgebase draft (does NOT auto-save)."""
    transcript = _format_transcript(messages)
    if not transcript:
        return {
            "summary": "No readable text messages to learn from.",
            "when_to_reply": [],
            "how_to_reply": [],
            "conversation_style": [],
            "knowledge_items": [],
        }

    prompt = (
        "You are Daz's Training & Knowledge Organizer.\n"
        "Analyze the conversation transcript below and organize it into a clean, reusable knowledgebase draft.\n"
        "Pay special attention to:\n"
        "- WHEN to stay silent vs reply, including which topics/help questions Daz should jump in on and what action to take (e.g. rules/pinned-msg questions, follow-ups to Daz, vs. never meddling when two humans are just chatting).\n"
        "- HOW humans in this chat naturally talk and behave (language mix like Hinglish/English, slang, pacing, message length, emoji/punctuation style, humor/banter, and social cues).\n"
        "Output ONLY one valid JSON object with these exact keys:\n"
        "{\n"
        '  "summary": "1-2 sentence overview of what this chat/conversation is about",\n'
        '  "when_to_reply": ["concise rule on when Daz should reply vs stay silent in this chat"],\n'
        '  "how_to_reply": ["concise rule on tone, length, or phrasing for Daz"],\n'
        '  "conversation_style": ["observation about how humans here talk, react, banter, and behave naturally"],\n'
        '  "knowledge_items": [{"key": "short_snake_case_key", "value": "concise fact, Q&A pattern, or group norm"}]\n'
        "}\n"
        "Keep at most 4 items in `when_to_reply`, 3 in `how_to_reply`, 4 in `conversation_style`, and 6 in `knowledge_items`. "
        "Only include genuinely useful patterns/facts—skip filler.\n\n"
        f"SOURCE: {source_label}\n"
        f"TRANSCRIPT:\n{transcript}\n"
    )
    raw = call_llm(base_url, prompt, api_key=api_key, model=model, timeout=45)
    parsed = _extract_json_obj(raw)
    if not parsed:
        return {
            "summary": raw.strip()[:600],
            "when_to_reply": [],
            "how_to_reply": [],
            "conversation_style": [],
            "knowledge_items": [],
        }

    return {
        "summary": str(parsed.get("summary") or "").strip()[:800],
        "when_to_reply": [str(x).strip() for x in (parsed.get("when_to_reply") or []) if str(x).strip()][:5],
        "how_to_reply": [str(x).strip() for x in (parsed.get("how_to_reply") or []) if str(x).strip()][:5],
        "conversation_style": [str(x).strip() for x in (parsed.get("conversation_style") or []) if str(x).strip()][:5],
        "knowledge_items": [
            {
                "key": str(it.get("key") or "").strip().lower().replace(" ", "_")[:48],
                "value": str(it.get("value") or "").strip()[:400],
            }
            for it in (parsed.get("knowledge_items") or [])
            if isinstance(it, dict) and str(it.get("key") or "").strip() and str(it.get("value") or "").strip()
        ][:8],
    }


def format_draft_for_review(draft: dict[str, Any]) -> str:
    """Format a pending learning draft for owner review (before saving to memories)."""
    did = draft.get("id", "?")
    source = draft.get("source_label") or "current chat"
    status = draft.get("status", "pending")
    items = draft.get("items") or {}
    summary = draft.get("summary") or items.get("summary") or "No summary."

    lines = [
        f"**Learning Draft #{did}** ({status})",
        f"Source: `{source}`",
        f"**Summary:** {summary}",
    ]

    when_rules = items.get("when_to_reply") or []
    if when_rules:
        lines.append("\n**When to reply / stay silent:**")
        for r in when_rules:
            lines.append(f"• {r}")

    how_rules = items.get("how_to_reply") or []
    if how_rules:
        lines.append("\n**How to reply (tone/style):**")
        for r in how_rules:
            lines.append(f"• {r}")

    style_notes = items.get("conversation_style") or []
    if style_notes:
        lines.append("\n**Conversation style & human behavior:**")
        for r in style_notes:
            lines.append(f"• {r}")

    kb = items.get("knowledge_items") or []
    if kb:
        lines.append("\n**Knowledgebase items:**")
        for it in kb:
            lines.append(f"• `{it['key']}`: {it['value']}")

    if status == "pending":
        lines.append(f"\nReview and run `/learn approve {did}` to save to Daz's knowledgebase, or `/learn reject {did}` to discard.")
    return "\n".join(lines)


def apply_draft_to_memories(db: Any, chat_id: int, draft: dict[str, Any]) -> int:
    """Save an approved learning draft's rules, style, and knowledge items into Daz's memories."""
    items = draft.get("items") or {}
    saved_count = 0
    did = draft.get("id", 0)

    when_rules = items.get("when_to_reply") or []
    if when_rules:
        db.save_memory(chat_id, f"rule_when_to_reply_{did}", " | ".join(when_rules), ttl_seconds=None)
        saved_count += 1

    how_rules = items.get("how_to_reply") or []
    if how_rules:
        db.save_memory(chat_id, f"rule_how_to_reply_{did}", " | ".join(how_rules), ttl_seconds=None)
        saved_count += 1

    style_notes = items.get("conversation_style") or []
    if style_notes:
        db.save_memory(chat_id, f"style_human_behavior_{did}", " | ".join(style_notes), ttl_seconds=None)
        saved_count += 1

    for it in items.get("knowledge_items") or []:
        k = str(it.get("key") or "").strip()
        v = str(it.get("value") or "").strip()
        if k and v:
            db.save_memory(chat_id, f"kb_{k}", v, ttl_seconds=None)
            saved_count += 1

    db.update_learning_draft_status(chat_id, int(did), "approved")
    return saved_count
