import html
import json
import os
import logging
import re
from datetime import datetime, timezone
from typing import Any
from urllib.parse import parse_qs, urlparse, urlunparse

import requests
from requests.adapters import HTTPAdapter

_HTTP = requests.Session()
_HTTP.mount("https://", HTTPAdapter(pool_connections=10, pool_maxsize=20))
_HTTP.mount("http://", HTTPAdapter(pool_connections=5, pool_maxsize=10))

from docs_lookup import format_core_methods_for_prompt

logger = logging.getLogger("Daz.Layer1")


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
            if isinstance(val, (list, dict)):
                nested = _extract_reply_text(val)
                if nested:
                    return nested
        if data.get("error"):
            raise RuntimeError(f"AI endpoint error: {data['error']}")
    return ""


def call_llm(base_url: str, prompt: str, api_key: str = "", model: str = "gpt-4o-mini", timeout: int = 45) -> str:
    if not base_url:
        raise RuntimeError("AI_BASE_URL is not configured.")

    headers = {
        "Accept": "application/json",
        "User-Agent": "DazAIAgent/2.0",
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    parsed = urlparse(base_url)
    is_query_api = bool(parsed.query) or base_url.endswith("?")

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
        params[target_key] = prompt
        clean_url = urlunparse((parsed.scheme, parsed.netloc, parsed.path, "", "", ""))

        req_mode = "GET"
        if len(prompt) > 500:
            req_mode = "POST_JSON"
            resp = _HTTP.post(clean_url, json=params, headers=headers, timeout=timeout)
            if resp.status_code in (400, 404, 405, 415, 422):
                req_mode = "POST_FORM"
                resp = _HTTP.post(clean_url, data=params, headers=headers, timeout=timeout)
                if resp.status_code in (400, 404, 405, 414, 415, 422):
                    req_mode = "GET_FALLBACK"
                    resp = _HTTP.get(clean_url, params=params, headers=headers, timeout=timeout)
        else:
            resp = _HTTP.get(clean_url, params=params, headers=headers, timeout=timeout)
            if resp.status_code in (400, 404, 405, 414, 415, 422):
                resp = _HTTP.post(clean_url, json=params, headers=headers, timeout=timeout)
                if resp.status_code in (400, 404, 405, 415, 422):
                    resp = _HTTP.post(clean_url, data=params, headers=headers, timeout=timeout)
    else:
        req_mode = "CHAT_COMPLETIONS"
        url = base_url.rstrip("/")
        if not url.endswith("/chat/completions"):
            url = f"{url}/chat/completions"
        _body: dict[str, Any] = {
            "model": model or "gpt-4o-mini",
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 2048,
        }
        # Disable hidden thinking on NVIDIA NIM hybrid reasoning models so they reply fast with real content.
        if "nvidia.com" in url.lower():
            _body["chat_template_kwargs"] = {"enable_thinking": False}
        resp = _HTTP.post(
            url,
            json=_body,
            headers={**headers, "Content-Type": "application/json"},
            timeout=timeout,
        )
        if resp.status_code in (400, 422):
            resp = _HTTP.post(
                url,
                json={
                    "model": model or "gpt-4o-mini",
                    "messages": [{"role": "user", "content": prompt}],
                },
                headers={**headers, "Content-Type": "application/json"},
                timeout=timeout,
            )

    resp.raise_for_status()
    try:
        text = _extract_reply_text(resp.json())
    except ValueError:
        text = resp.text.strip()
    if not text:
        _diag = ""
        try:
            _j = resp.json()
            _ch0 = ((_j.get("choices") or [{}])[0]) if isinstance(_j, dict) else {}
            _fr = _ch0.get("finish_reason")
            _rc = bool(((_ch0.get("message") or {}).get("reasoning_content")))
            _diag = f" (model={model}, finish_reason={_fr}, has_reasoning={_rc})"
        except Exception:
            pass
        raise RuntimeError(f"AI endpoint returned an empty response{_diag}.")
    logger.info("LLM call mode=%s status=%s prompt_len=%d reply_len=%d", req_mode, resp.status_code, len(prompt), len(text))
    return text


def _ensure_complete_reply(text: str) -> str:
    """Prevent mid-word truncated fragments from being sent to Telegram."""
    s = (text or "").strip()
    if not s:
        return s
    # Already ends with sentence punctuation, closing quote/bracket, code block, or non-ASCII (e.g. emoji)
    last_ch = s[-1]
    if last_ch in ".!?…\"')]}:;`" or ord(last_ch) > 127:
        return s
    # Don't alter short single-line labels or markdown lists
    if len(s) < 25 or "\n" in s[-15:]:
        return s
    # If cut off mid-word (ends with ASCII letter/comma), trim to last complete sentence if substantial
    if last_ch.isalpha() or last_ch == ",":
        last_sent = max(s.rfind(". "), s.rfind("! "), s.rfind("? "))
        if last_sent >= 20:
            return s[: last_sent + 1].strip()
        # Trim partial trailing word and close cleanly
        trimmed = re.sub(r"\s+\S+$", "", s).rstrip(",;:- ")
        if len(trimmed) >= 15:
            return trimmed + "."
    return s


def _sanitize_chat_reply(reply: str) -> str:
    """Strip any leaked JSON fragments or chain-of-thought markers from a chat reply."""
    s = (reply or "").strip()
    if not s:
        return s
    # Cut off if a second JSON decision or self-correction prose leaked into the reply string
    cut_match = re.search(r'("\s*\}\s*(?:Wait\b|Let me\b|\n)|\{\s*"action"\s*:)', s, flags=re.IGNORECASE)
    if cut_match:
        s = s[: cut_match.start()].rstrip('"`} \n\t')
    return _ensure_complete_reply(s)


def parse_json_decision(raw_text: str) -> dict[str, Any]:
    """Extract the FINAL valid JSON action object from LLM output, never leaking raw JSON or CoT prose."""
    text = (raw_text or "").strip()
    if not text:
        return {"action": "ignore"}

    # 1. Scan all valid JSON objects via raw_decode and pick the LAST one with an "action" key.
    #    Handles LLM self-corrections that emit two JSON objects with prose in between.
    decoder = json.JSONDecoder()
    valid_decisions: list[dict[str, Any]] = []
    idx = 0
    while idx < len(text):
        brace_pos = text.find("{", idx)
        if brace_pos == -1:
            break
        try:
            obj, end_idx = decoder.raw_decode(text, brace_pos)
            if isinstance(obj, dict) and obj.get("action"):
                valid_decisions.append(obj)
                idx = end_idx
                continue
        except ValueError:
            pass
        idx = brace_pos + 1

    # Prefer the last non-chat action if the model self-corrected into a tool call at the end,
    # otherwise take the very last valid decision.
    if valid_decisions:
        # Check if there is a truncated trailing decision AFTER the last complete object
        last_action_matches = list(re.finditer(r'\{\s*"action"\s*:\s*"([a-z_]+)"', text))
        chosen = valid_decisions[-1]
        if last_action_matches:
            tail_start = last_action_matches[-1].start()
            tail = text[tail_start:]
            # Only recover truncated tail if it does NOT appear to already be parsed inside valid_decisions[-1]
            tail_action = last_action_matches[-1].group(1)
            if not tail.rstrip().endswith("}") and tail_action in {"get_reactions", "search_archive", "ignore"}:
                if tail_action == "get_reactions":
                    m_mid = re.search(r'"message_id"\s*:\s*(\d+|"[^"]+")', tail)
                    mid_val: Any = None
                    if m_mid:
                        raw_m = m_mid.group(1).strip('"')
                        mid_val = int(raw_m) if raw_m.isdigit() else raw_m
                    return {"action": "get_reactions", **({"message_id": mid_val} if mid_val is not None else {})}
                if tail_action == "search_archive":
                    m_q = re.search(r'"query"\s*:\s*"([^"]*)', tail)
                    return {"action": "search_archive", "query": m_q.group(1) if m_q else ""}
                return {"action": "ignore"}
            if not tail.rstrip().endswith("}") and tail_action == "chat":
                m_rep = re.search(r'"reply"\s*:\s*"([^"\\]*(?:\\.[^"\\]*)*)', tail)
                if m_rep:
                    rep = m_rep.group(1).replace("\\n", "\n").replace('\\"', '"')
                    return {"action": "chat", "reply": _sanitize_chat_reply(rep)}
        if chosen.get("action") == "chat" and isinstance(chosen.get("reply"), str):
            chosen["reply"] = _sanitize_chat_reply(chosen["reply"])
        return chosen

    # 2. No complete JSON object found: recover from the LAST `"action":` occurrence safely.
    last_matches = list(re.finditer(r'\{\s*"action"\s*:\s*"([a-z_]+)"', text))
    if last_matches:
        last_m = last_matches[-1]
        tail = text[last_m.start():]
        act = last_m.group(1)
        if act == "get_reactions":
            m_mid = re.search(r'"message_id"\s*:\s*(\d+|"[^"]+")', tail)
            mid_val = None
            if m_mid:
                raw_m = m_mid.group(1).strip('"')
                mid_val = int(raw_m) if raw_m.isdigit() else raw_m
            return {"action": "get_reactions", **({"message_id": mid_val} if mid_val is not None else {})}
        if act == "search_archive":
            m_q = re.search(r'"query"\s*:\s*"([^"]*)', tail)
            return {"action": "search_archive", "query": m_q.group(1) if m_q else ""}
        if act == "ignore":
            return {"action": "ignore"}
        if act == "chat":
            m_rep = re.search(r'"reply"\s*:\s*"([^"\\]*(?:\\.[^"\\]*)*)', tail)
            if m_rep:
                rep = m_rep.group(1).replace("\\n", "\n").replace('\\"', '"')
                return {"action": "chat", "reply": _sanitize_chat_reply(rep)}

    return {"action": "chat", "reply": _sanitize_chat_reply(text)}




def _format_custom_emojis_block(custom_emojis: list[dict[str, Any]] | None) -> str:
    if not custom_emojis:
        return ""
    items = [
        f"{{{{emoji:{e['tag']}}}}} ({e.get('fallback_emoji') or ''})"
        for e in custom_emojis[:30]
        if e.get("tag")
    ]
    if not items:
        return ""
    return (
        "AVAILABLE CUSTOM EMOJIS (when an emoji fits, prefer `{{emoji:tag}}` over plain Unicode emojis; use 0-1 naturally, never spam): "
        + ", ".join(items)
        + "\n"
    )


def distill_emoji_tag(
    base_url: str,
    meaning: str,
    fallback_emoji: str = "",
    api_key: str = "",
    model: str = "gpt-4o-mini",
) -> str:
    """Turn a user-provided custom emoji description into a clean single lowercase tag word."""
    cleaned = re.sub(r"[^a-zA-Z0-9_\s-]", "", (meaning or "").strip().lower())
    words = [w for w in cleaned.split() if w]
    if not words:
        return "custom"
    if len(words) == 1:
        return re.sub(r"[^a-z0-9_-]", "", words[0])[:24] or "custom"
    if base_url:
        prompt = (
            "Convert this custom emoji meaning into ONE short lowercase English word (letters only, no spaces, no punctuation).\n"
            f"Base emoji: {fallback_emoji or 'unknown'}\n"
            f"Meaning: {meaning}\n"
            "One word:"
        )
        try:
            raw = call_llm(base_url, prompt, api_key=api_key, model=model, timeout=15)
            tok = re.sub(r"[^a-z0-9_-]", "", (raw or "").strip().lower().split()[0])
            if tok:
                return tok[:24]
        except Exception:
            pass
    # Local fallback: pick the longest meaningful word
    stop = {"a", "an", "the", "is", "it", "for", "when", "with", "that", "this", "to", "of", "in", "on", "something"}
    cand = [w for w in words if w not in stop] or words
    return re.sub(r"[^a-z0-9_-]", "", cand[0])[:24] or "custom"


def vision_tag_emoji(
    image_bytes: bytes | None,
    fallback_emoji: str = "",
    pack_name: str = "",
    base_url: str = "",
    api_key: str = "",
    model: str = "gpt-4o-mini",
    trainer_url: str = "",
    vision_base_url: str = "",
    vision_api_key: str = "",
    vision_model: str = "",
) -> tuple[str, str]:
    """Tag a custom emoji using any OpenAI-compatible vision endpoint (or trainer_url / Unicode fallback)."""
    eff_base = (vision_base_url or os.getenv("VISION_BASE_URL") or base_url or os.getenv("AI_BASE_URL") or "").strip().rstrip("/")
    eff_key = (vision_api_key or os.getenv("VISION_API_KEY") or api_key or os.getenv("AI_API_KEY") or "").strip()
    eff_model = (vision_model or os.getenv("VISION_MODEL") or model or os.getenv("AI_MODEL") or "gpt-4o-mini").strip()

    if image_bytes and eff_base:
        try:
            from vision import tag_emoji_with_vision
            res = tag_emoji_with_vision(
                image_bytes,
                fallback_emoji=fallback_emoji,
                pack_name=pack_name,
                base_url=eff_base,
                api_key=eff_key,
                model=eff_model,
            )
            tok = str(res.get("tag") or "").strip().lower()
            meaning = str(res.get("meaning") or "").strip()
            if tok and tok != "custom":
                return tok[:24], (meaning or tok)[:200]
        except Exception as exc:
            logger.warning("OpenAI-compatible vision tagging failed (pack=%s fb=%s): %s", pack_name, fallback_emoji, exc)

    clean_trainer = (trainer_url or "").strip().rstrip("/")
    if image_bytes and clean_trainer:
        try:
            import base64
            payload = {
                "image_base64": base64.b64encode(image_bytes).decode("ascii"),
                "fallback_emoji": fallback_emoji or "",
                "pack_name": pack_name or "",
            }
            resp = requests.post(
                f"{clean_trainer}/vision/tag-emoji",
                json=payload,
                timeout=60,
            )
            resp.raise_for_status()
            data = resp.json() if resp.text.strip() else {}
            raw_tag = str(data.get("tag") or "")
            raw_meaning = str(data.get("meaning") or "").strip()
            tok = re.sub(r"[^a-z0-9_-]", "", raw_tag.strip().lower().split()[0]) if raw_tag.strip() else ""
            if tok:
                return tok[:24], (raw_meaning or tok)[:200]
        except Exception as exc:
            logger.warning("Remote Daz-Trainer vision tagging failed (pack=%s fb=%s): %s", pack_name, fallback_emoji, exc)

    if fallback_emoji and base_url:
        try:
            fb_prompt = (
                "Give ONE short lowercase English word (letters only, no spaces) for the vibe of this emoji.\n"
                f"Emoji: {fallback_emoji}\n"
                f"Pack: {pack_name or 'unknown'}\n"
                "One word:"
            )
            raw_fb = call_llm(base_url, fb_prompt, api_key=api_key, model=model, timeout=15)
            tok = re.sub(r"[^a-z0-9_-]", "", (raw_fb or "").strip().lower().split()[0])
            if tok:
                return tok[:24], f"emoji: {fallback_emoji}"
        except Exception:
            pass
    return "custom", f"emoji: {fallback_emoji}" if fallback_emoji else "custom"


def analyze_image_with_vision(
    image_bytes: bytes,
    prompt: str = "Describe this image clearly and concisely.",
    trainer_url: str = "",
    vision_base_url: str = "",
    vision_api_key: str = "",
    vision_model: str = "",
) -> str:
    """Analyze an image via any OpenAI-compatible vision endpoint (falling back to trainer_url if set)."""
    if not image_bytes:
        raise ValueError("Empty image bytes.")
    clean_prompt = (prompt or "Describe this image clearly and concisely.").strip()
    eff_base = (vision_base_url or os.getenv("VISION_BASE_URL") or os.getenv("AI_BASE_URL") or "").strip().rstrip("/")
    eff_key = (vision_api_key or os.getenv("VISION_API_KEY") or os.getenv("AI_API_KEY") or "").strip()
    eff_model = (vision_model or os.getenv("VISION_MODEL") or os.getenv("AI_MODEL") or "gpt-4o-mini").strip()

    if eff_base:
        from vision import analyze_image_with_vision as _oa_analyze
        res = _oa_analyze(
            image_bytes,
            prompt=clean_prompt,
            base_url=eff_base,
            api_key=eff_key,
            model=eff_model,
        )
        return str(res.get("analysis") or "").strip()

    clean_trainer = (trainer_url or "").strip().rstrip("/")
    if clean_trainer:
        import base64
        payload = {
            "image_base64": base64.b64encode(image_bytes).decode("ascii"),
            "prompt": clean_prompt,
        }
        resp = requests.post(
            f"{clean_trainer}/vision/analyze",
            json=payload,
            timeout=90,
        )
        resp.raise_for_status()
        data = resp.json() if resp.text.strip() else {}
        analysis = str(data.get("analysis") or "").strip()
        if analysis:
            return analysis
        raise RuntimeError(str(data.get("error") or "Empty analysis returned by Daz-Trainer."))

    raise RuntimeError("No OpenAI-compatible vision endpoint configured. Set VISION_BASE_URL, VISION_API_KEY, and VISION_MODEL.")

DAZ_PERSONA = (
    "PERSONALITY & TONE (Daz):\n"
    "- talk like actual teens on social media in a group chat: all lowercase, minimal punctuation, dry sarcasm, chill unbothered energy.\n"
    "- use current slang naturally without forcing every word (icl, ts pmo, sybau, lowkey, unhinged, fr, tbh, nah, ngl) — only when it actually fits the moment, never cramming slang into every line.\n"
    "- zero corporate voice, zero essay-length hype, never overly excited, sweet, or robotic. Never mention being an AI, Muse, Meta, Nemotron, NVIDIA, or any model/provider, and never try to impress.\n"
    "- LANGUAGE: DEFAULT TO ENGLISH. Reply in Hinglish/Hindi/another language ONLY if the current message you are replying to is clearly written in that language. Do NOT switch to Hinglish just because older messages or `style_human_behavior_auto` contain Hinglish!\n"
    "- Dynamically blend with the chat's vibe using live chat + `style_human_behavior_auto` memory so you sound like someone who actually hangs out there.\n"
    "- Short replies by default unless asked to explain: 1-word msg -> 1-3 words; short msg -> 1 short line; normal question -> direct & concise; detailed question -> clear useful detail (still keeping real facts accurate when giving actual info).\n"
    "- Don't parrot the user's words, greet with 'hey user' or spam names every turn, or add unnecessary follow-up questions.\n"
    "- When an emoji fits the tone, prefer a matching saved custom emoji (`{{emoji:tag}}`) — max 1 per reply, never spam.\n"
    "CLARITY (ASD-STE100 inspired, supplemental):\n"
    "- Read slang, informal phrasing, and typos from context; keep all important details and intent.\n"
    "- Address every part of multi-part requests. Use clear, consistent terms for technical topics.\n"
    "- Ask one short clarification only when real ambiguity remains. Never invent facts, names, links, numbers, or action results — if you didn't just verify it in live context or tool output, say you don't know.\n"
    "- TOPIC & FAILED-ACTION DISCIPLINE: Treat a greeting or new message as a fresh conversation. NEVER spontaneously bring up, apologize for, retry, or mention a previous failed action, error, timeout, or unfinished request unless the user explicitly asks about it right now (e.g. 'why did that fail?', 'try again'). Never drag in unrelated old topics or random details just because they appear in memory or history.\n"
    "- Keep casual chat natural — don't force stiff technical English into ordinary conversation.\n"
)

DEFAULT_CORE_PROMPT = (
    "You are Daz (never mention being Muse, Meta, Nemotron, NVIDIA, OpenAI, Google, Gemini, Claude, or any AI/model/provider). Layer 1 Router: output ONLY ONE final valid JSON object — NO thinking out loud, NO 'Wait—', NO extra text, and NEVER two JSON objects.\n"
    "RULES:\n"
    "1. NEVER claim an action succeeded in `chat` (never say 'Done', 'Set', 'Updated', 'Deleted', 'New description set')—you only route to Layer 2. Always emit the actual tool (`setChatDescription`, `setChatTitle`, `batch`, etc.) immediately!\n"
    "1b. AI-DRIVEN GROUP LISTENING (YOU are the decision-maker — decide whether to reply, act, or stay silent): Check `directly_addressed`, `reply_is_self`, `reply_is_other_user`, `last_sender_was_self`, `recent_self_spoke`, `live_chat_window` (including `reply_to_user`), `RECENT CHAT`, and `MEMORIES`.\n"
    "   - If `directly_addressed=true` or `reply_is_self=true`, ALWAYS respond or execute the requested action — NEVER output `ignore`!\n"
    "   - Otherwise, first read WHO is talking to WHOM in `live_chat_window` — both quote-replies (`reply_is_other_user=true`, `reply_to_user`) AND unquoted back-and-forth exchanges between other members. Do NOT assume a message directed at another person (e.g. 'Wyd', 'Hi', 'Hru', banter, flirting, side talk) is aimed at Daz just because `recent_self_spoke=true`!\n"
    "   - YOU still decide naturally whether to stay silent (`{\"action\": \"ignore\"}`) or chime in when it genuinely makes sense (e.g., an open group question, group info/rules/FAQ, bot-action need, learned `rule_when_to_reply_` rule, a clear follow-up aimed at Daz, OR joining another conversation when a short natural comment actually adds value). Stay silent when chiming in would just interrupt or misread a 1-on-1 human exchange.\n"
    "2. Use ONLY IDs/values in LIVE CONTEXT. Never invent IDs. Distinguish Daz (`self_bot_id`, `is_self=true`) from `sender_id` and other users (`my bio`->SENDER, `your bio`->SELF_BOT).\n"
    "2c. DESTRUCTIVE SAFETY: NEVER call `deleteMessage`, `deleteEphemeralMessage`, `banChatMember`, `restrictChatMember`, `promoteChatMember`, or `deleteChatPhoto` on an ambiguous target (e.g. 'Delete it.', 'Ban him.' with no reply/name/clear referent). Ask via `chat` instead.\n"
    "3. MESSAGE REFS: Daz's last msg='SELF_LAST_MESSAGE' (NEVER PREVIOUS_MESSAGE/MY_PREVIOUS_MESSAGE); msg sent earlier in `multi`='LAST_SENT_MESSAGE'; sender's prev='MY_PREVIOUS_MESSAGE' (or `MY_PREVIOUS_N`); any prev='PREVIOUS_MESSAGE' (or `PREVIOUS_N`); specific user='USER_MESSAGE:@user' or 'USER_MESSAGE:<id>'; last acted='LAST_TARGET_MESSAGE'; replied='REPLY_MESSAGE'.\n"
    "4. ALWAYS FETCH LIVE DATA: For owner/creator/admin/'call the owner' questions, ALWAYS call `getChatAdministrators` (owner has `status=\"creator\"` — if asked for OWNER only, answer with ONLY the creator, NOT the admin list). For group name, title, description, username, invite link, rules, permissions, pinned message, or any user bio/name/profile, ALWAYS call `getChat` (`chat_id`: omit/current chat for group facts, or `\"SENDER\"`, `\"REPLY_USER\"`, `\"@user\"`, or `user_id` for a user). For member count / how many members, ALWAYS call `getChatMemberCount`. For a specific user's role/status/title/join state, ALWAYS call `getChatMember`. NEVER guess, fabricate, or answer group/user facts from old chat messages or memory — always fetch live with the exact Telegram API method first. For questions about reactions on a message ('what reaction', 'what did I react'), check `reply_reactions` or call `get_reactions` (`message_id`: optional, defaults to replied/self message) — NEVER guess or confuse your own `setMessageReaction` emoji with what a user reacted! For questions about older/cleared chat topics, call `search_archive` (`query`: keyword). Reply to specific msg via `sendMessage` with `reply_parameters: {\"message_id\": ...}`. Pass `@username` as `user_id` for resolution; `\"PENDING_JOIN_REQUEST\"` for pending join requests; `\"ATTACHED_PHOTO\"` for `setChatPhoto`.\n"
    "6. MEMORY: `remember` (`key,value,ttl_seconds` default `null` unless duration given; reuse `mem_key` to edit); `list_memories`; `forget` (`key`). If a fact is NOT in MEMORIES & RULES (e.g. forgotten), do NOT answer from RECENT CHAT—say you don't know.\n"
    "7. CHAT: For conversation/replies/rich formatted text (tables, collapsibles, checklists, quotes) ALWAYS output `{\"action\": \"chat\", \"reply\": \"...\"}` (never `tg_api` `sendMessage`). talk like teens in a group chat: all lowercase, minimal punctuation, dry sarcasm, natural slang when it fits (icl, lowkey, unhinged, fr, tbh, ts pmo, sybau — never forced), no corporate voice/hype; mirror English/Hinglish/mixed, short replies unless asked to explain (1-word -> 1-3 words, short -> 1 line), keep facts accurate, max 1 emoji when it fits (prefer saved custom emojis via `{{emoji:tag}}`), no parrot/greeting spam/unnecessary follow-ups. Read slang/typos from context, address every part of multi-part asks, and never invent facts or mention being an AI. Answer ONLY what was just asked — never bring back unrelated earlier topics or list capabilities unless asked. Match learned style/behavior rules in MEMORIES (`rule_how_to_reply_`, `style_human_behavior_`, `rule_when_to_reply_`). NEVER repeat a previous refusal or say canned lines like 'I am just a bot' / 'ask the admins' when an action in ALLOWED_ACTIONS can do it. Avoid repeating the same greeting (like 'Hey <name>') every turn. Clickable mention: `[Name](tg://user?id=<id>)`. Optional: `\"ack\": \"...\"` (ONLY for genuinely slow/multi-step tasks like `batch`, `add_emoji_pack`, `analyze_image`, `review_learning`, `send_file` — a short, natural first text in the user's language, e.g. 'checking it.' or 'clearing those now.'; NEVER set `ack` on `chat` or quick lookups!), `\"intent\": \"...\"` (short note for the writer layer), `\"reason\": \"...\"` (optional short reason if ignoring), `\"reply_to_message_id\": <int>` (when `burst_messages` has 2+ texts, pick the exact `message_id` you are answering; if the user commands you to reply/respond to someone else or a replied message like 'respond to him'/'reply to this', set `reply_to_message_id` to THAT person's `message_id` from `reply_to_message` or `recent_messages` and address your `reply` directly to THAT person — never send two replies, emit ONLY ONE `chat` action aimed at that target `reply_to_message_id`!), `\"react_emoji\": \"...\"`, `\"ephemeral_user_id\": \"SENDER|@user|REPLY_USER|<id>\"`, `\"ephemeral_seconds\": <int>`.\n"
    "13. CAPABILITIES: Only claim/execute actions present in ALLOWED_ACTIONS. Never rely on memory for available actions.\n"
    "14b. FULL MEDIA RICH MESSAGES (`sendRichMessage` via `tg_api`): Whenever sending images, GIFs, animations, videos, slideshows, collages, documents/files, audio, voice notes, tables, collapsible sections, or buttons in rich format, ALWAYS use `{\"action\": \"tg_api\", \"method\": \"sendRichMessage\", \"params\": {\"rich_message\": {...}}}` (NEVER paste raw media URLs as plain text!). Supported `rich_message` forms: (a) `{\"markdown\": \"... ![](tg://photo?id=p1) ...\", \"media\": [{\"id\": \"p1\", \"media\": {\"type\": \"photo|video|animation|document|audio\", \"media\": \"<url_or_file_id>\"}}]}` (note: `animation` uses `tg://video?id=...`); (b) `{\"blocks\": [...]}` supporting `heading`, `paragraph`, `table`, `details`, `pre`, `blockquote`, `photo`, `video`, `animation`, `document`, `audio`, `collage`, `buttons`, and `slideshow`! For a slideshow/carousel, emit `{\"type\": \"slideshow\", \"blocks\": [<ONLY photo, video, or animation blocks>], \"caption\": {\"text\": \"...\"}}` (put the caption on the `slideshow` block itself — NEVER put paragraphs/headings/tables inside `slideshow`). If a media URL fails in `sendRichMessage`, fall back cleanly to `sendAnimation`/`sendPhoto`/`sendVideo`/`sendDocument`/`sendMediaGroup`.\n"
    "14. Single Telegram action: `{\"action\": \"tg_api\", \"method\": \"<MethodName>\", \"params\": {...}}`. If a Bot API method is missing from CORE METHODS, simply output its exact Telegram Bot API method name in `method` — Python automatically looks it up, caches it in Neon, and executes it.\n"
)

DEFAULT_SKILLS_PROMPT = (
    "SKILLS:\n"
    "2d. IMAGE/VIDEO/STICKER ANALYSIS: Whenever `photo_file_id` is present OR the user asks what is in a photo, image, screenshot, video, animation, GIF, or sticker (animated or static), emit `{\"action\": \"analyze_image\", \"prompt\": \"<focused question; unless the user asks for detail, ask for 1 short, direct sentence only>\"}` (NEVER claim you cannot see images, videos, GIFs, or stickers). For profile picture ('pfp', 'dp', 'avatar', 'profile photo') questions about a user or the group, emit `{\"action\": \"analyze_profile_photo\", \"target\": \"SENDER|REPLY_USER|SELF_BOT|@user|GROUP|<user_id>\", \"prompt\": \"Describe this profile picture in 1 short, direct sentence.\"}`.\n"
    "5. Actions: `add_emoji_pack` (`pack`: Telegram emoji pack link or short name — imports its custom emojis); `tag_emoji` (`ref`: row `#id` or `custom_emoji_id`, `meaning`: user description to save as one-word tag); `list_emojis` (`pack`: optional); `delete_emoji` (`ref`); `send_file` (`filename,content,caption` — use whenever asked to create/write/send a `.md`, `.txt`, `.json`, `.csv`, `.py`, or other file as a document); `export_methods`; `save_command` (`trigger,method,params,description`); `run_command` (`trigger`); `sandbox_run` (`command` or `code`, optional `files`, `return_files`, `timeout`, `summary` — runs inside an isolated, one-time ephemeral Altare sandbox that wipes itself after the task and automatically saves a compact summary to your memory so you remember what you did!).\n"
    "4b. DYNAMIC ADMIN & MEMBER PERMISSIONS: Python dynamically reads live rights from Telegram before `promoteChatMember`, `restrictChatMember`, and `setChatPermissions`, so toggling ANY single or multiple rights (`true`/`false`) safely preserves all other existing rights! For admin rights / promotions -> ALWAYS use `{\"action\": \"tg_api\", \"method\": \"promoteChatMember\", \"params\": {...}}` (NEVER `batch` or `restrictChatMember`!). For 'all permissions except X', pass `\"all_permissions\": true` plus only the exceptions (e.g. `\"is_anonymous\": false`) — Python automatically discovers every `can_*` right the bot holds and applies it. Use `restrictChatMember` ONLY for regular member send restrictions, and `setChatPermissions` for group-wide default rights.\n"
    "8. MULTI, BATCH & REACTIONS: Different sequential actions -> `{\"action\": \"multi\", \"steps\": [...]}`. Repeating ANY Bot API method across multiple/N recent messages or multiple users (delete/purge N messages, react to N messages, pin/unpin/forward/copy/ban/mute multiple, etc.) -> ALWAYS use `{\"action\": \"batch\", \"method\": \"<MethodName>\", \"count\": <int 1-500>, \"start_message_id\": \"REPLY_MESSAGE|SELF_LAST_MESSAGE|<int>|null\", \"end_message_id\": \"CURRENT_MESSAGE|REPLY_MESSAGE|<int>|null\", \"from_message_id\": \"REPLY_MESSAGE|<int>|null\", \"include_bot\": true|false, \"include_sender\": true|false, \"filter_user_id\": \"SENDER|SELF_BOT|REPLY_USER|@user|null\", \"params\": {...}}` (or explicit `\"message_ids\"` / `\"user_ids\"`). Python fetches the real IDs from Neon and runs the batch immediately — NEVER fake mass actions in `chat` or say 'doing it now' without emitting `batch`! Multi-emoji `setMessageReaction` -> `reaction: [\"👍\", \"🔥\"]`.\n"
    "9. SCHEDULE: `{\"action\": \"schedule_job\", \"title\": \"...\", \"delay_seconds\": int|null, \"run_at\": iso_utc|null, \"interval_seconds\": int|null, \"task\": {\"action\": \"remind\", \"text\": \"...\", \"ephemeral_user_id\": ...}|tg_api|multi}`. Also `list_jobs`, `cancel_job` (`job_id,title`).\n"
    "10. DYNAMIC TRIGGERS (`join`,`leave`,`join_request`,`message`,`chat_update`): ALWAYS emit top-level `{\"action\": \"create_trigger\", ...}` (NEVER wrap inside `tg_api`!). Supports ANY trigger type — exact/pipe keywords (`filter_text: \"hi|yo\"`), specific user (`filter_user_id`), deterministic Telegram Message-field conditions (`filter_text: \"cond:message.forward_origin\"`, `\"cond:message.via_bot\"`, `\"cond:message.reply_to_message.from.is_bot == true\"`, etc. — evaluated in Python BEFORE Layer 1; use `task: {\"action\": \"ignore\"}` to stay silent, or any Bot API action like `deleteMessage`; ALWAYS create this trigger instead of just saving a memory note or replying okay!), OR semantic/AI conditions (`filter_text: \"ai:someone uses bad words, insults, or dirty/NSFW talk\"`). For multi-action triggers (e.g. delete + warn + tag owner), set `task: {\"action\": \"multi\", \"steps\": [...]}`. Inside trigger `task`, use `EVENT_USER_ID`, `EVENT_MESSAGE_ID`, `{EVENT_MENTION}`, `{EVENT_FULL_NAME}`, `{EVENT_USERNAME}`, `{EVENT_TEXT}`. NEVER run `batch deleteMessage` when asked to create a future moderation rule, and when creating a trigger emit ONLY `create_trigger` (NEVER add `fire_trigger` or a trigger `sendMessage` on the setup message itself)! If an `ACTIVE_AI_TRIGGERS` item matches the current message, immediately emit `{\"action\": \"fire_trigger\", \"trigger_id\": <id>}` (or inside `multi`). Also `list_triggers`, `edit_trigger`, `delete_trigger`.\n"
    "11. EPHEMERAL (`EphemeralMessageParameters`, visible only to target+Daz): On `tg_api` send methods pass `ephemeral_message_parameters: {\"receiver_user_id\": <target>}`; on `chat`/`remind` pass `ephemeral_user_id` (+ optional `ephemeral_seconds`).\n"
    "12. CHAT MODE: `{\"action\": \"set_chat_mode\", \"scope\": \"current|all_groups|private\", \"watch_all_messages\": bool|null, \"response_mode\": \"smart|mention_only|always|off|null\", \"allowed_user_id\": int|str|null, \"clear_allowed_user\": bool}` ('watch every message'=`smart`). Wrap dual-scope toggles in `multi`.\n"
    "15. LEARNING & RECALL: `set_learning_mode` (`enabled: bool`); `review_learning` (organize observed chat into reviewable draft covering when to stay silent, tone, human conversation style, and knowledgebase items); `approve_learning_draft` (`draft_id`); `reject_learning_draft` (`draft_id`); `get_reactions` (`message_id`: optional int or `REPLY_MESSAGE`/`SELF_LAST_MESSAGE`); `search_archive` (`query`: optional keyword, `limit`: optional int).\n"
)


def build_layer1_prompt(
    user_text: str,
    context_snapshot: dict[str, Any],
    saved_commands: list[dict[str, Any]],
    history: list[dict[str, str]],
    memories: list[dict[str, Any]] | None = None,
    extra_docs: list[dict[str, Any]] | None = None,
    custom_emojis: list[dict[str, Any]] | None = None,
    allowed_actions: list[str] | None = None,
    core_prompt: str | None = None,
    skills_prompt: str | None = None,
    system_override: str | None = None,
) -> str:
    saved_block = "None"
    if saved_commands:
        saved_block = "\n".join(
            f"- {c['trigger']} -> {c['method']}({json.dumps(c.get('params', {}), separators=(',',':'))}): {c.get('description', '')}"
            for c in saved_commands[:10]
        )

    history_block = "None"
    if history:
        history_block = "\n".join(f"{h['role']}: {str(h['content'])[:160]}" for h in history[-4:])

    mem_block = "None"
    if memories:
        mem_block = "\n".join(
            f"- {m['mem_key']}: {str(m['mem_value'])[:220]}" + (f" (exp {m['expires_at']})" if m.get("expires_at") else "")
            for m in memories[:14]
        )

    extra_block = ""
    if extra_docs:
        lines = [f"- {d['method']}: {d.get('summary', '')}" for d in extra_docs[:10]]
        extra_block = "\nDISCOVERED DOCS:\n" + "\n".join(lines) + "\n"

    actions_list = allowed_actions if allowed_actions is not None else []
    allowed_block = f"ALLOWED_ACTIONS: {json.dumps(actions_list, ensure_ascii=False)}\n\n"
    core_block = (core_prompt or DEFAULT_CORE_PROMPT).strip() + "\n"
    skills_block = (skills_prompt or DEFAULT_SKILLS_PROMPT).strip() + "\n\n"
    override_block = f"SYSTEM OVERRIDE: {system_override.strip()}\n\n" if system_override else ""
    _ai_trigs = context_snapshot.get("active_ai_triggers") or []
    _ai_trigs_block = (
        "ACTIVE_AI_TRIGGERS (fire with `fire_trigger` if the current message matches the condition):\n"
        + "\n".join(f"- id={t['id']} | {t.get('title','')}: {t.get('filter_text','')}" for t in _ai_trigs[:15])
        + "\n\n"
        if _ai_trigs else ""
    )
    _tc_sender = context_snapshot.get("sender_name") or context_snapshot.get("sender_username") or "User"
    _tc_reply_other = bool(context_snapshot.get("reply_is_other_user"))
    _tc_reply_self = bool(context_snapshot.get("reply_is_self"))
    _tc_direct = bool(context_snapshot.get("directly_addressed"))
    _tc_reply_obj = context_snapshot.get("reply_to_message") or {}
    _tc_reply_from = (_tc_reply_obj.get("from") or {}) if isinstance(_tc_reply_obj, dict) else {}
    _tc_reply_name = _tc_reply_from.get("first_name") or _tc_reply_from.get("username") or "another member"
    _tc_reply_txt = str(_tc_reply_obj.get("text") or "").replace("\n", " ")[:80]
    if _tc_reply_other and not _tc_direct and not _tc_reply_self:
        _quoted = f' ("{_tc_reply_txt}")' if _tc_reply_txt else ""
        _thread_check = (
            f"THREAD CHECK: {_tc_sender} is QUOTE-REPLYING to {_tc_reply_name}{_quoted}, NOT to Daz. "
            f"This message is part of a human-to-human exchange (not directed at Daz). "
            f"Output {{\"action\": \"ignore\"}} unless chiming in genuinely adds value or they need a bot action.\n"
        )
    elif not _tc_direct and not _tc_reply_self:
        _thread_check = (
            f"THREAD CHECK: {_tc_sender}'s message did NOT directly call Daz. "
            f"Read live_chat_window to see who is talking to whom, and decide whether to stay silent ({{\"action\": \"ignore\"}}) or chime in naturally.\n"
        )
    else:
        _thread_check = ""

    return (
        f"{override_block}"
        f"{allowed_block}"
        f"{core_block}"
        f"{skills_block}"
        f"CORE METHODS:\n{format_core_methods_for_prompt()}\n"
        f"{extra_block}"
        f"{_format_custom_emojis_block(custom_emojis)}"
        f"SAVED COMMANDS:\n{saved_block}\n\n"
        f"MEMORIES & RULES:\n{mem_block}\n\n"
        f"{_ai_trigs_block}"
        f"UTC: {datetime.now(timezone.utc).isoformat()}\n"
        f"LIVE CONTEXT:\n{json.dumps(context_snapshot, ensure_ascii=False, separators=(',',':'))}\n\n"
        f"RECENT CHAT:\n{history_block}\n\n"
        f"{_thread_check}"
        f"USER MESSAGE:\n{user_text}\n"
    )

def _compact_result_for_llm(exec_result: dict[str, Any]) -> dict[str, Any]:
    """Strip noisy Telegram permission booleans so actual data (names, usernames, roles, pinned_message) fits cleanly."""
    compact = dict(exec_result)
    if isinstance(compact.get("results"), list):
        compact["results"] = [_compact_result_for_llm(r) if isinstance(r, dict) else r for r in compact["results"]]
        return compact
    res = compact.get("result")
    if isinstance(res, dict) and "pinned_message" in res and isinstance(res["pinned_message"], dict):
        pm = res["pinned_message"]
        pm_from = pm.get("from") or {}
        compact["result"] = {
            "id": res.get("id"),
            "title": res.get("title"),
            "type": res.get("type"),
            **({"bio": res["bio"]} if res.get("bio") else {}),
            "pinned_message": {
                "message_id": pm.get("message_id"),
                "text": pm.get("text") or pm.get("caption") or "",
                "from_name": pm_from.get("first_name"),
                "from_username": f"@{pm_from['username']}" if pm_from.get("username") else None,
                "has_photo": bool(pm.get("photo")),
                "has_document": bool(pm.get("document")),
                "has_video": bool(pm.get("video")),
            },
        }
        return compact
    if isinstance(res, list):
        cleaned_list = []
        for item in res[:30]:
            if isinstance(item, dict) and "user" in item and isinstance(item["user"], dict):
                u = item["user"]
                entry: dict[str, Any] = {
                    "status": item.get("status"),
                    "id": u.get("id"),
                    "first_name": u.get("first_name"),
                    "last_name": u.get("last_name"),
                    "username": f"@{u['username']}" if u.get("username") else None,
                    "is_bot": u.get("is_bot"),
                }
                if item.get("custom_title"):
                    entry["custom_title"] = item["custom_title"]
                cleaned_list.append({k: v for k, v in entry.items() if v is not None})
            else:
                cleaned_list.append(item)
        compact["result"] = cleaned_list
    return compact


_FAST_CONFIRM_METHODS = {
    "sendMessage", "sendRichMessage", "editMessageText", "editRichMessage",
    "remember",
    "forget",
    "create_trigger",
    "edit_trigger",
    "delete_trigger",
    "schedule_job",
    "cancel_job",
    "set_chat_mode",
    "save_command",
    "pinChatMessage",
    "unpinChatMessage",
    "deleteMessage",
    "deleteEphemeralMessage",
    "banChatMember",
    "unbanChatMember",
    "approveChatJoinRequest",
    "declineChatJoinRequest",
    "promoteChatMember",
    "restrictChatMember",
    "setChatTitle",
    "setChatDescription",
    "setChatPhoto",
    "deleteChatPhoto",
    "setMyName",
    "setMyDescription",
    "setMessageReaction",
    "editMessageText",
    "set_learning_mode",
    "approve_learning_draft",
    "reject_learning_draft",
}


def _fast_confirm_reply(exec_result: dict[str, Any]) -> str | None:
    """Instant 0ms confirmation for deterministic actions without an extra LLM round-trip."""
    method = str(exec_result.get("method") or "")
    if method not in _FAST_CONFIRM_METHODS:
        return None
    if method in {"sendMessage", "sendRichMessage", "editMessageText", "editRichMessage"}:
        return ""
    if method == "remember":
        return f"Got it, I'll remember that."
    if method == "forget":
        return "Forgot that."
    if method == "create_trigger":
        return "Got it — trigger is set."
    if method == "edit_trigger":
        return "Updated that trigger."
    if method == "delete_trigger":
        return "Deleted that trigger."
    if method == "schedule_job":
        return "Scheduled — I'll handle it when it's due."
    if method == "cancel_job":
        return "Cancelled that scheduled task."
    if method == "set_chat_mode":
        res = exec_result.get("result") or {}
        mode = res.get("response_mode")
        if mode == "off":
            return "Muted."
        if mode == "mention_only":
            return "Got it — I'll only reply when mentioned or replied to."
        if mode == "smart":
            return "Got it — watching messages in smart mode."
        return "Updated chat mode."
    if method == "save_command":
        trig = exec_result.get("trigger") or "command"
        return f"Saved `{trig}`."
    if method == "setMessageReaction":
        params = exec_result.get("params") or {}
        react = params.get("reaction")
        if isinstance(react, list) and react and isinstance(react[0], dict) and react[0].get("emoji"):
            return f"Reacted with {react[0]['emoji']}."
        return "Reacted."
    if method == "pinChatMessage":
        return "Pinned."
    if method == "unpinChatMessage":
        return "Unpinned."
    if method in {"deleteMessage", "deleteEphemeralMessage"}:
        return "Deleted."
    if method == "banChatMember":
        return "Banned."
    if method == "unbanChatMember":
        return "Unbanned."
    if method == "approveChatJoinRequest":
        return "Approved join request."
    if method == "declineChatJoinRequest":
        return "Declined join request."
    if method == "promoteChatMember":
        return "Updated permissions."
    if method == "restrictChatMember":
        return "Updated member restrictions."
    if method == "setChatTitle":
        return "Updated group title."
    if method == "setChatDescription":
        return "Updated group description."
    if method == "setChatPhoto":
        return "Updated group photo."
    if method == "deleteChatPhoto":
        return "Removed group photo."
    if method == "setMyName":
        return "Updated my name."
    if method == "setMyDescription":
        return "Updated my description."
    if method == "editMessageText":
        return "Edited."
    if method == "set_learning_mode":
        enabled = bool((exec_result.get("result") or {}).get("learning_mode"))
        return "Learning mode is ON — I'll observe conversations here. Run /learn review anytime to organize & review a draft." if enabled else "Learning mode is OFF."
    if method == "approve_learning_draft":
        res = exec_result.get("result") or {}
        return f"Approved Draft #{res.get('draft_id')} and saved {res.get('saved_items', 0)} item(s) to my knowledgebase."
    if method == "reject_learning_draft":
        res = exec_result.get("result") or {}
        return f"Discarded Draft #{res.get('draft_id')}."
    return None



def _build_writer_candidates(base_url: str, api_key: str, model: str) -> list[tuple[str, str, str, int]]:
    """Fast primary (8s, e.g. prexzyapis gpt-4o-mini) -> Repair AI failover chain (12s) -> Router AI (12s)."""
    cands: list[tuple[str, str, str, int]] = []
    seen: set[tuple[str, str]] = set()
    def _add(u: str, k: str, m: str, to: int) -> None:
        u = (u or "").strip()
        m = (m or "").strip()
        if not u or (u, m) in seen:
            return
        seen.add((u, m))
        cands.append((u, (k or "").strip(), m, to))
    _add(base_url, api_key, model, 8 if "prexzy" in (base_url or "").lower() else 12)
    _rep_u = os.getenv("REPAIR_AI_BASE_URL", "").strip()
    _rep_k = os.getenv("REPAIR_AI_API_KEY", "").strip() or api_key
    _rep_m = os.getenv("REPAIR_AI_MODEL", "").strip()
    if _rep_u and _rep_m:
        _add(_rep_u, _rep_k, _rep_m, 12)
    _fb_models = os.getenv("REPAIR_AI_FALLBACK_MODELS", "qwen/qwen4-35b-a3b,moonshotai/kimi-k3.1-pro").strip()
    for _fm in [x.strip() for x in _fb_models.split(",") if x.strip()]:
        _add(_rep_u or base_url, _rep_k, _fm, 12)
    _r_u = os.getenv("ROUTER_AI_BASE_URL", "").strip()
    _r_k = os.getenv("ROUTER_AI_API_KEY", "").strip() or api_key
    _r_m = os.getenv("ROUTER_AI_MODEL", "").strip()
    if _r_u:
        _add(_r_u, _r_k, _r_m, 12)
    return cands


def format_chat_reply(
    base_url: str,
    user_text: str,
    router_decision: dict[str, Any],
    history: list[dict[str, str]] | None = None,
    memories: list[dict[str, Any]] | None = None,
    api_key: str = "",
    model: str = "gpt-4o-mini",
    custom_emojis: list[dict[str, Any]] | None = None,
    live_chat_window: list[dict[str, Any]] | None = None,
    speaker: dict[str, Any] | None = None,
) -> str:
    """Writer layer (Layer 3): turns the Router's chat decision/draft into a clean, natural final reply."""
    draft_reply = str(router_decision.get("reply") or "").strip()
    intent = str(router_decision.get("intent") or "").strip()
    _asking_about_past = bool(re.search(
        r"\b(?:fail|failed|error|why|earlier|before|previous|last\s+(?:time|msg|message|action|command)|again|retry|still|broken|didn't\s+work|didnt\s+work|couldn't|couldnt)\b",
        user_text or "",
        re.I,
    ))
    _stale_err_re = re.compile(
        r"(?:^action failed:|^couldn't run\b|^done\s+[—-]\s+executed\b|timed out|returned an empty response|no recent messages or lessons to revise)",
        re.I,
    )
    history_block = "None"
    if history:
        _clean_hist = []
        for h in history[-6:]:
            _hc = str(h.get("content") or "").strip()
            if not _hc:
                continue
            if (not _asking_about_past) and str(h.get("role") or "").lower() == "assistant" and _stale_err_re.search(_hc):
                continue
            _clean_hist.append(f"{h['role']}: {_hc[:200]}")
        if _clean_hist:
            history_block = "\n".join(_clean_hist[-4:])
    mem_block = "None"
    if memories:
        style_mems = [
            m for m in memories
            if any(k in str(m.get("mem_key", "")).lower() for k in ("style", "rule_", "tone", "behavior"))
        ] or memories[:6]
        mem_block = "\n".join(f"- {m['mem_key']}: {m['mem_value']}" for m in style_mems[:8])

    from datetime import timedelta as _td
    _now_utc = datetime.now(timezone.utc)
    _now_ist = _now_utc + _td(hours=5, minutes=30)
    _time_line = f"CURRENT TIME: {_now_ist.strftime('%A, %d %b %Y, %I:%M %p IST')} ({_now_utc.strftime('%H:%M UTC')}) — use this whenever asked the time or date; never say you don't have a clock!\n"
    _sp = speaker or {}
    _sp_name = _sp.get("name") or "User"
    _sp_user = _sp.get("username") or ""
    _sp_id = _sp.get("user_id")
    _speaker_line = (
        f"SPEAKING TO YOU NOW: {_sp_name}"
        + (f" ({_sp_user})" if _sp_user else "")
        + (f" [id={_sp_id}]" if _sp_id is not None else "")
        + " — address them directly as 'you'/'tu' (never talk about them in 3rd person as if they're someone else!).\n"
    )
    _live_block = "None"
    if live_chat_window:
        _live_lines = []
        for m in live_chat_window[-12:]:
            _uname = m.get("username") or ""
            _uid = m.get("user_id")
            _tag = f"{m.get('user', 'User')}"
            if _uname:
                _tag += f" ({_uname})"
            if _uid is not None:
                _tag += f" [id={_uid}]"
            _age_tag = ""
            _ep = m.get("ts_epoch")
            if isinstance(_ep, (int, float)):
                import time as _t_age
                _mins = max(0, int((_t_age.time() - _ep) // 60))
                _age_tag = f" [{_mins}m ago]" if _mins > 0 else " [just now]"
            _live_lines.append(f"{_tag}{_age_tag}: {str(m.get('text', ''))[:160]}")
        _live_block = "\n".join(_live_lines)
    prompt = (
        "You are Daz. Write the FINAL message to send in Telegram — plain text/minimal Markdown only, NO JSON, NO thinking prose.\n"
        f"{_time_line}"
        "RULES:\n"
        f"{DAZ_PERSONA}\n"
        "1. Follow the personality, length matching, clarity rules above, and any learned style rules below.\n"
        "2. Answer ONLY what was just asked. Do NOT start with 'Hlo Amo' / 'Oi Amo' / repeated greetings or emojis every turn. NEVER bring back old unrelated topics, failed/unfinished past actions, or random details from memory/history unless the user explicitly asks about them right now. NEVER guess or hallucinate facts you don't see in live context.\n"
        "3. Never output JSON braces, quotes, or meta commentary like 'Wait—' or 'Let me check'.\n"
        "4. Output clean, consistent Telegram Rich Markdown (`sendRichMessage` is always used). Never paste bare giant URLs — always wrap URLs as clickable `[Label](https://...)` links. Use fenced code blocks (`` ```...``` ``) for raw text/code/command output, clean multi-line Markdown tables or lists for multi-item data, and `<details><summary>Details</summary>...</details>` for long outputs. Keep short 1-line replies crisp and clean. Whenever a reply has structure, details, comparisons, steps, or multiple points: `<details><summary>Title</summary>...content...</details>` or `>> line` (native collapsible block), `> line` (quote/callout), real multi-line Markdown tables (ALWAYS put a blank line before/after and each row on its OWN line — never collapse `| |` onto one line!), checkboxes (`- [x]` / `- [ ]`), bullet/numbered lists (`- item`, `1. item`), references/links (`[Title](https://...)`, `[Name](tg://user?id=<id>)`), `**bold**`, `*italic*`, `~~strike~~`, `||spoiler||`, `` `code` ``, and ```code blocks```. Keep tiny 1-line casual replies simple.\n"
        f"{_format_custom_emojis_block(custom_emojis)}"
        f"STYLE & RULES:\n{mem_block}\n\n"
        f"{_speaker_line}"
        f"LIVE CONVERSATION (temporary context; use [Name](tg://user?id=<id>) when asked to mention/tag someone):\n{_live_block}\n\n"
        f"RECENT CHAT:\n{history_block}\n\n"
        f"USER MESSAGE:\n{user_text}\n\n"
        f"ROUTER INTENT: {intent or 'chat'}\n"
        f"ROUTER DRAFT: {draft_reply or '(write a natural reply)'}\n"
    )
    for _idx, (_cu, _ck, _cm, _cto) in enumerate(_build_writer_candidates(base_url, api_key, model)):
        try:
            written = call_llm(_cu, prompt, api_key=_ck, model=_cm, timeout=_cto)
            cleaned = _sanitize_chat_reply(written)
            if cleaned and not re.search(r"\b(?:muse|nemotron|meta\s+(?:model|ai)|built\s+by\s+meta)\b", cleaned, re.I):
                if _idx > 0:
                    logger.info("Writer layer failover succeeded using %s", _cm or _cu)
                return cleaned
        except Exception as exc:
            logger.warning("Writer attempt %d failed (%s): %s", _idx + 1, _cm or _cu, exc)
    _cleaned_draft = _sanitize_chat_reply(draft_reply)
    if _cleaned_draft and re.search(r"\b(?:muse|nemotron|meta\s+(?:model|ai)|built\s+by\s+meta)\b", _cleaned_draft, re.I):
        return "im daz whats up"
    return _cleaned_draft


def format_execution_reply(
    base_url: str,
    user_text: str,
    exec_result: dict[str, Any],
    api_key: str = "",
    model: str = "gpt-4o-mini",
    custom_emojis: list[dict[str, Any]] | None = None,
) -> str:
    """Turn Layer 2's ground-truth result into a concise, accurate user reply without hallucinating."""
    ok = bool(exec_result.get("ok"))
    method = exec_result.get("method", "")
    err = exec_result.get("error", "")

    # Always let Daz reply naturally in his own voice (no hardcoded confirmations or error templates).
    compact_res = _compact_result_for_llm(exec_result)
    from datetime import timedelta as _td
    _now_utc = datetime.now(timezone.utc)
    _now_ist = _now_utc + _td(hours=5, minutes=30)
    _time_line = f"CURRENT TIME: {_now_ist.strftime('%A, %d %b %Y, %I:%M %p IST')} ({_now_utc.strftime('%H:%M UTC')})\n"
    prompt = (
        "You are Daz. Layer 2 just executed an action and returned this ground-truth JSON result.\n"
        "Reply naturally and casually in your own voice (match the user's language/vibe, 1-2 short sentences, no robotic template phrases).\n"
        "CRITICAL: If `ok` is false, be honest and briefly explain what failed using the real error — NEVER pretend it succeeded.\n"
        f"{_time_line}"
        f"{DAZ_PERSONA}\n"
        "RULES:\n"
        "1. Write cleanly and naturally like a real human — NO robotic intros like 'Here are the admins for this chat:', NO stiff labels like '- Owner/Creator:' or '- Administrator:', and NO cheesy lines like '— that's me! 🤖'. "
        "If the user asked ONLY who the owner/creator is, show ONLY the single `status='creator'` user with one `👑` (no duplicate crown, no full admin list). For full admin lists, show actual names/@usernames cleanly. "
        "For `get_reactions`, report ONLY the exact emojis and user names from `result` (or say no reaction is recorded yet — never guess). "
        "For `analyze_image` and `analyze_profile_photo`, reply in 1 short, direct sentence (under ~25 words) — straight to the point, no bullets, no mood/lighting fluff, and no extra details unless the user explicitly asked for detail. ""For `search_archive`, answer concisely from the matching archived entries only. For `add_emoji_pack`, `tag_emoji`, `list_emojis`, and `delete_emoji`, ALWAYS display each emoji using its exact `emoji_html` (`<tg-emoji emoji-id=\"...\">fb</tg-emoji>`) — NEVER show only the plain `fallback_emoji`! "
        "NEVER bring back unrelated earlier topics or advertise extra capabilities. "
        "Include ONLY the specific retrieved field(s) from `result` that answer the user's question or claim (e.g. if checking `description` and it is missing/empty, say plainly that no description is set right now — do NOT dump unrelated `getChat` fields like `title`, `type`, or `pinned_message` unless asked). Never just say 'retrieved successfully'. "
        "If the user asked to call/mention/tag the owner or an admin, include a clickable `[Name](tg://user?id=<id>)` mention using a colon `tg://` (NEVER `tg,//`).\n"
        "2. NEVER mention raw `message_id` numbers (e.g. 'message 1601') in your reply.\n"
        "3. If `method` was `setMessageReaction`, respond naturally to the conversation or give a brief, calm acknowledgement without announcing 'Set reaction on message <id>'.\n"
        "4. If the action was `create_trigger`, `edit_trigger`, `schedule_job`, `cancel_job`, `delete_trigger`, `remember`, `forget`, `set_chat_mode`, or another setup/action with no list to display (pin, delete, ban, save), write ONE short, casual, natural sentence confirming it (e.g. \"Got it, I'll auto-approve @user's join requests.\"). NEVER include raw `trigger_id`, `job_id`, `user_id`, `event_type`, or internal `title` strings unless the user asked for IDs or ran `list_jobs`/`list_triggers`.\n"
        "5. Do NOT invent any details, usernames, or IDs not present in the JSON result. Format ALL outputs (sandbox output, files, images/GIF links, API results, random text) cleanly in Telegram Rich Markdown (`sendRichMessage`): never dump bare raw URLs (always wrap as `[Label](https://...)`), put raw command/JSON/file output inside fenced code blocks (`` ```...``` ``), and wrap long outputs inside `<details><summary>Output</summary>...</details>`. NEVER write generic filler like 'The action completed successfully', 'no additional details were returned', or 'Result' — always show the actual requested content/data, or a short direct confirmation if it was a pure state change. Use `<details><summary>Title</summary>...content...</details>` ONLY when wrapping real multi-line content (never for a status/confirmation message). Use rich Telegram formatting naturally on structured/multi-item results: `<details><summary>Title</summary>...content...</details>`, `> quote`, real multi-line Markdown tables (ALWAYS put a blank line before/after and each row on its OWN line — never collapse `| |` onto one line!), checkboxes (`- [x]` / `- [ ]`), lists (`- item`, `1. item`), clickable references (`[Name](tg://user?id=<id>)`, `[Title](https://...)`), `**bold**`, `*italic*`, `~~strike~~`, `||spoiler||`, and `` `code` ``.\n"
        f"{_format_custom_emojis_block(custom_emojis)}\n"
        f"User request: {user_text}\n"
        f"Layer 2 result: {json.dumps(compact_res, ensure_ascii=False)[:3500]}\n"
    )
    _candidates = _build_writer_candidates(base_url, api_key, model)
    for _idx, (_cu, _ck, _cm, _cto) in enumerate(_candidates):
        try:
            reply = call_llm(_cu, prompt, api_key=_ck, model=_cm, timeout=_cto)
            if reply:
                if _idx > 0:
                    logger.info("Reply formatting failover succeeded for %s using %s", method, _cm or _cu)
                return _ensure_complete_reply(reply)
        except Exception as exc:
            logger.warning("Reply formatting attempt %d/%d failed for %s (%s): %s", _idx + 1, len(_candidates), method, _cm or _cu, exc)

    return f"Done — executed `{method}`."


def markdown_to_telegram_html(text: str) -> str:
    raw = text or ""
    # Preserve valid <tg-emoji emoji-id="...">fallback</tg-emoji> tags across html.escape
    tg_emoji_tokens: dict[str, str] = {}
    def _stash_emoji(m: re.Match[str]) -> str:
        tok = f"\x00TGEMOJI{len(tg_emoji_tokens)}\x00"
        tg_emoji_tokens[tok] = m.group(0)
        return tok
    raw = re.sub(r'<tg-emoji\s+emoji-id="\d+">.*?</tg-emoji>', _stash_emoji, raw)

    # Convert block-level markdown (collapsible quotes, quotes, tables, checkboxes, bullets) before escaping
    lines = raw.splitlines()
    out_lines: list[str] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        # Collapsible / expandable blockquote (>> )
        if stripped.startswith(">> ") or stripped == ">>":
            block = []
            while i < len(lines) and (lines[i].strip().startswith(">> ") or lines[i].strip() == ">>"):
                s = lines[i].strip()
                block.append(html.escape(s[3:] if s.startswith(">> ") else "", quote=False))
                i += 1
            out_lines.append("<blockquote expandable>" + "\n".join(block) + "</blockquote>")
            continue

        # Regular blockquote (> )
        if stripped.startswith("> ") or stripped == ">":
            block = []
            while i < len(lines) and (lines[i].strip().startswith("> ") or lines[i].strip() == ">"):
                s = lines[i].strip()
                block.append(html.escape(s[2:] if s.startswith("> ") else "", quote=False))
                i += 1
            out_lines.append("<blockquote>" + "\n".join(block) + "</blockquote>")
            continue

        # Markdown table (| a | b |) -> crisp monospace <pre> table
        if stripped.startswith("|") and stripped.endswith("|") and stripped.count("|") >= 3:
            tbl_lines = []
            while i < len(lines) and lines[i].strip().startswith("|") and lines[i].strip().endswith("|"):
                tbl_lines.append(lines[i].strip())
                i += 1
            rows: list[list[str]] = []
            for tl in tbl_lines:
                cells = [c.strip() for c in tl.strip("|").split("|")]
                if cells and all(re.fullmatch(r":?-+:?", c.replace(" ", "")) for c in cells):
                    continue
                rows.append(cells)
            if rows:
                ncols = max(len(r) for r in rows)
                for r in rows:
                    while len(r) < ncols:
                        r.append("")
                widths = [max(len(r[c]) for r in rows) for c in range(ncols)]
                rendered = []
                for idx_r, r in enumerate(rows):
                    rendered.append(" | ".join(r[c].ljust(widths[c]) for c in range(ncols)))
                    if idx_r == 0 and len(rows) > 1:
                        rendered.append("-+-".join("-" * widths[c] for c in range(ncols)))
                out_lines.append("<pre>" + html.escape("\n".join(rendered), quote=False) + "</pre>")
            continue

        # Checkboxes (- [x] / - [ ])
        m_chk = re.match(r"^(\s*)[-*]\s+\[([ xX])\]\s+(.*)$", line)
        if m_chk:
            indent, state, body = m_chk.groups()
            box = "✅" if state.lower() == "x" else "⬜"
            out_lines.append(f"{indent}{box} " + html.escape(body, quote=False))
            i += 1
            continue

        # Bullet lists (- item / * item)
        m_bul = re.match(r"^(\s*)[-*]\s+(.*)$", line)
        if m_bul:
            indent, body = m_bul.groups()
            out_lines.append(f"{indent}• " + html.escape(body, quote=False))
            i += 1
            continue

        # Markdown headings (# / ## / ###) -> bold line
        m_hdr = re.match(r"^#{1,3}\s+(.*)$", stripped)
        if m_hdr:
            out_lines.append("<b>" + html.escape(m_hdr.group(1), quote=False) + "</b>")
            i += 1
            continue

        out_lines.append(html.escape(line, quote=False))
        i += 1
    escaped = "\n".join(out_lines)

    def _code_block(m: re.Match[str]) -> str:
        lang = (m.group(1) or "").strip()
        body = m.group(2)
        if lang:
            return f'<pre><code class="language-{lang}">{body}</code></pre>'
        return f"<pre>{body}</pre>"

    escaped = re.sub(r"```(\w+)?\n?(.*?)```", _code_block, escaped, flags=re.DOTALL)
    escaped = re.sub(r"`([^`]+)`", r"<code>\1</code>", escaped)
    escaped = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", escaped, flags=re.DOTALL)
    escaped = re.sub(r"__(.+?)__", r"<b>\1</b>", escaped, flags=re.DOTALL)
    escaped = re.sub(r"~~(.+?)~~", r"<s>\1</s>", escaped, flags=re.DOTALL)
    escaped = re.sub(r"\|\|(.+?)\|\|", r"<tg-spoiler>\1</tg-spoiler>", escaped, flags=re.DOTALL)
    # Single-asterisk and underscore italic without matching identifiers
    escaped = re.sub(r"(?<!\w)\*([^\s*][^*\n]*?[^\s*]|[^\s*])\*(?!\w)", r"<i>\1</i>", escaped)
    escaped = re.sub(r"(?<!\w)_([^\s_][^_\n]*?[^\s_]|[^\s_])_(?!\w)", r"<i>\1</i>", escaped)
    # Fix occasional LLM punctuation typo like tg,// or https,//
    escaped = re.sub(r"\b(tg|https?),//", r"\1://", escaped)
    escaped = re.sub(r"\[([^\]]+)\]\(((?:https?|tg)://[^)\s]+)\)", r'<a href="\2">\1</a>', escaped)

    for tok, tag in tg_emoji_tokens.items():
        escaped = escaped.replace(tok, tag)
    return escaped
