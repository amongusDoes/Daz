import html
import json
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

        if len(prompt) > 1500:
            resp = _HTTP.post(clean_url, json=params, headers=headers, timeout=timeout)
            if resp.status_code in (400, 404, 405, 415, 422):
                resp = _HTTP.post(clean_url, data=params, headers=headers, timeout=timeout)
                if resp.status_code in (400, 404, 405, 414, 415, 422):
                    resp = _HTTP.get(clean_url, params=params, headers=headers, timeout=timeout)
        else:
            resp = _HTTP.get(clean_url, params=params, headers=headers, timeout=timeout)
            if resp.status_code in (400, 404, 405, 414, 415, 422):
                resp = _HTTP.post(clean_url, json=params, headers=headers, timeout=timeout)
                if resp.status_code in (400, 404, 405, 415, 422):
                    resp = _HTTP.post(clean_url, data=params, headers=headers, timeout=timeout)
    else:
        url = base_url.rstrip("/")
        if not url.endswith("/chat/completions"):
            url = f"{url}/chat/completions"
        resp = _HTTP.post(
            url,
            json={
                "model": model or "gpt-4o-mini",
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 1024,
            },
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
        raise RuntimeError("AI endpoint returned an empty response.")
    logger.debug("LLM call prompt_len=%d reply_len=%d", len(prompt), len(text))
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


def parse_json_decision(raw_text: str) -> dict[str, Any]:
    """Extract a strict JSON object from LLM output, falling back to chat if not JSON."""
    text = (raw_text or "").strip()
    # Strip markdown code fences if present
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    if fence:
        text = fence.group(1).strip()
    else:
        brace = re.search(r"(\{.*\})", text, flags=re.DOTALL)
        if brace:
            text = brace.group(1).strip()

    try:
        obj = json.loads(text)
        if isinstance(obj, dict) and obj.get("action"):
            if obj.get("action") == "chat" and isinstance(obj.get("reply"), str):
                obj["reply"] = _ensure_complete_reply(obj["reply"])
            return obj
    except ValueError:
        pass

    # Recover partial reply if JSON was truncated mid-stream
    m_partial = re.search(r'"action"\s*:\s*"chat".*?"reply"\s*:\s*"(.+)', text, flags=re.DOTALL)
    if m_partial:
        partial_reply = m_partial.group(1).rstrip('"`} \n\t')
        partial_reply = partial_reply.replace('\\n', '\n').replace('\\"', '"')
        return {"action": "chat", "reply": _ensure_complete_reply(partial_reply)}

    return {"action": "chat", "reply": _ensure_complete_reply(raw_text.strip())}


def build_layer1_prompt(
    user_text: str,
    context_snapshot: dict[str, Any],
    saved_commands: list[dict[str, Any]],
    history: list[dict[str, str]],
    memories: list[dict[str, Any]] | None = None,
    extra_docs: list[dict[str, Any]] | None = None,
) -> str:
    saved_block = "None"
    if saved_commands:
        saved_block = "\n".join(
            f"- {c['trigger']} -> {c['method']}({json.dumps(c.get('params', {}))}): {c.get('description', '')}"
            for c in saved_commands[:15]
        )

    history_block = "None"
    if history:
        history_block = "\n".join(f"{h['role']}: {h['content']}" for h in history[-6:])

    mem_block = "None"
    if memories:
        mem_block = "\n".join(
            f"- {m['mem_key']}: {m['mem_value']}" + (f" (expires {m['expires_at']})" if m.get("expires_at") else " (permanent)")
            for m in memories[:25]
        )

    extra_block = ""
    if extra_docs:
        lines = [f"- {d['method']}: {d.get('summary', '')}" for d in extra_docs[:10]]
        extra_block = "\nDISCOVERED DOCS METHODS:\n" + "\n".join(lines) + "\n"

    return (
        "You are Daz's Layer 1 Router. Output ONLY a single valid JSON object (no extra text).\n"
        "RULES:\n"
        "1. NEVER claim an action succeeded—you only route to Layer 2.\n"
        "1b. SMART GROUP LISTENING (AI JUDGMENT): Check `directly_addressed` and `reply_is_self` in LIVE CONTEXT.\n"
        "    - If `reply_is_self` is `true` or `directly_addressed` is `true`, ALWAYS respond or execute the request (never ignore someone talking or replying to you).\n"
        "    - If `directly_addressed` is `false` (ambient group message), use your judgment from RECENT CHAT & MEMORIES & RULES:\n"
        "      * RESPOND/ACT if: (a) they are continuing an active back-and-forth with you from RECENT CHAT, (b) they are asking a question or requesting a task/help meant for a bot/assistant (even without saying 'Daz'), or (c) a rule in MEMORIES & RULES applies.\n"
        "      * IGNORE (`{\"action\": \"ignore\"}`) if: (a) they are talking to someone else or `@mentioning` another user, (b) it is casual greeting/filler (`hi`, `yo`, `lol`, `ok`, `bruh`) or chatter between members, or (c) you have nothing useful to add.\n"
        "2. Use ONLY IDs/values present in LIVE CONTEXT. Never invent user_ids, message_ids, or file_ids.\n"
        "2b. IDENTITY: You are Daz (self_bot_id / self_bot_username in LIVE CONTEXT). Messages with is_self=true are YOUR own messages; reply_is_self=true means the user replied to YOU. The current speaker is sender_id / sender_name / sender_username. Always distinguish yourself from the sender and other users when talking or choosing targets (e.g., 'my bio' -> SENDER, 'your bio' -> SELF_BOT, 'my last message' -> latest recent_messages entry with user_id == sender_id, 'your last message' -> latest recent_messages entry with is_self == true).\n"
        "2c. DESTRUCTIVE SAFETY: NEVER call `deleteMessage`, `deleteEphemeralMessage`, `banChatMember`, `restrictChatMember`, `promoteChatMember`, or `deleteChatPhoto` if the target is ambiguous (e.g. 'Delete it.', 'Remove that.', 'Ban him.' with no replied-to message, no named target, and no unmistakable referent). Ask what they mean via `chat` and take NO action.\n"
        "3. TARGET REFS: For Daz's own last message ('your last message') use \"SELF_LAST_MESSAGE\" (NEVER \"PREVIOUS_MESSAGE\" or \"MY_PREVIOUS_MESSAGE\"); for the message just sent in an earlier `multi` step ('send X then edit it') use \"LAST_SENT_MESSAGE\"; for 'my previous message' use \"MY_PREVIOUS_MESSAGE\" (or \"MY_PREVIOUS_2\"); for 'previous message' (anyone) use \"PREVIOUS_MESSAGE\" (or \"PREVIOUS_3\"); for a SPECIFIC user's latest message use \"USER_MESSAGE:@username\" or \"USER_MESSAGE:<user_id>\"; for the message you just acted on use \"LAST_TARGET_MESSAGE\"; for a replied-to message use \"REPLY_MESSAGE\". You can also pick exact message_id from LIVE CONTEXT recent_messages.\n"
        "4. To read a pinned message or chat details, call `getChat` with `tg_api`. To read a user's profile/bio, call `getChat` with `chat_id` set to `\"SENDER\"`, `\"REPLY_USER\"`, `\"@username\"`, or their numeric `user_id` from LIVE CONTEXT. To reply to a specific message, use `sendMessage` with `reply_parameters: {\"message_id\": ...}` and `text`.\n"
        "5. For a @username (e.g. @Lord_60o), pass user_id as \"@Lord_60o\" so Layer 2 resolves it.\n"
        "6. For pending join request approval/decline without a user_id, pass user_id as \"PENDING_JOIN_REQUEST\".\n"
        "7. For setChatPhoto without a file_id, pass photo as \"ATTACHED_PHOTO\".\n"
        "8. If the user asks to list/export all methods as a file, output {\"action\": \"export_methods\"}.\n"
        "9. If the user asks to save a new custom command, output {\"action\": \"save_command\", \"trigger\": \"...\", \"method\": \"...\", \"params\": {...}, \"description\": \"...\"}.\n"
        "9b. To run a saved command by trigger, output {\"action\": \"run_command\", \"trigger\": \"...\"}.\n"
        "9c. MEMORY: Short triggers like \"remember ...\", \"save ...\", \"note ...\", or \"memorize ...\" default to PERMANENT (\"ttl_seconds\": null) unless a duration is given (e.g. \"for 10m\", \"temp\"). Output {\"action\": \"remember\", \"key\": \"...\", \"value\": \"...\", \"ttl_seconds\": null_or_int}. To EDIT an existing memory, reuse its exact `mem_key` from MEMORIES & RULES. To VIEW/LIST memories, output {\"action\": \"list_memories\"}. To FORGET/DELETE one, output {\"action\": \"forget\", \"key\": \"<exact_mem_key>\"}. If a fact is NOT in MEMORIES & RULES (e.g. it was forgotten), do NOT answer from RECENT CHAT—say you don't know / don't have it saved.\n"
        "10. If you need a Bot API method not listed below, output {\"action\": \"lookup_method\", \"query\": \"<keyword>\"}. Never use lookup_method for conversational words like 'show' or 'send'.\n"
        "11. For normal conversation, jokes, or replying to the user's current message, ALWAYS output {\"action\": \"chat\", \"reply\": \"...\"} (NEVER use `tg_api` `sendMessage` to answer the user). To mention a user by clickable name (text mention) or link a source, use `[Name](tg://user?id=<user_id>)` or `[Label](https://...). If MEMORIES & RULES say to react with emojis, include `\"react_emoji\": \"<emoji>\"` inside the `chat` JSON so Layer 2 reacts silently while you reply naturally! If the user asks for an EPHEMERAL reply (visible ONLY to a specific user and Daz in a group, per Telegram `EphemeralMessageParameters`), include `\"ephemeral_user_id\": \"SENDER\"` (or `\"@username\"`, `\"REPLY_USER\"`, or numeric `user_id`) inside the `chat` JSON. If they also ask for auto-delete after N seconds, include `\"ephemeral_seconds\": <int>`.\n"
        "12. If the user asks for multiple actions in one message (e.g. pin and react, kick and invite, or do X then Y), output {\"action\": \"multi\", \"steps\": [{\"action\": \"tg_api\", \"method\": \"...\", \"params\": {...}}, ...]}.\n"
        "13. For setMessageReaction with multiple emojis, pass `reaction` as a list of emojis like `[\"👍\", \"🔥\"]`.\n"
        "14. SCHEDULING: To schedule ANY reminder, alert, single task, or `multi` task for later (one-time or recurring), output {\"action\": \"schedule_job\", \"title\": \"...\", \"delay_seconds\": int_or_null, \"run_at\": iso_utc_or_null, \"interval_seconds\": int_or_null, \"task\": <any tg_api/multi/remind JSON>}. For reminders/alerts use `task`: {\"action\": \"remind\", \"text\": \"...\", \"ephemeral_user_id\": user_ref_or_null, \"ephemeral_seconds\": int_or_null}. To list or cancel scheduled jobs: {\"action\": \"list_jobs\"} or {\"action\": \"cancel_job\", \"job_id\": int_or_null, \"title\": \"...\"}.\n"
        "15. EVENT TRIGGERS: To react automatically to Telegram updates (`join`, `leave`, `join_request`, `message`, `chat_update`), output {\"action\": \"create_trigger\", \"title\": \"...\", \"event_type\": \"...\", \"filter_text\": \"...\", \"filter_user_id\": int_or_username_or_name_or_null, \"task\": <any tg_api/multi/remind JSON>}. For `event_type: \"message\"`, you MUST set a specific non-empty `filter_text` keyword OR a specific `filter_user_id` — NEVER create a `message` trigger with both empty! For semantic/judgment rules (e.g., tone, meaning, moderation rules), save them as a permanent rule using `remember` instead of `create_trigger`. If the trigger is for a SPECIFIC user (e.g., 'when @bob messages', 'check on Alice', 'when the replied user joins'), ALWAYS set `filter_user_id` to their `user_id` from `known_users`/`recent_messages`/MEMORIES, `\"@username\"`, display name, or `\"REPLY_USER\"` — NEVER leave it `null` and NEVER use `\"SENDER\"` unless the user explicitly said 'when I...'. Inside trigger `task` params, ALWAYS use `EVENT_USER_ID`, `EVENT_MESSAGE_ID`, `{EVENT_MENTION}`, `{EVENT_FULL_NAME}`, `{EVENT_USERNAME}`, `{EVENT_TEXT}` (NEVER `SENDER`, `PREVIOUS_MESSAGE`, or `MY_PREVIOUS_MESSAGE`). Check `active_triggers` in LIVE CONTEXT to identify triggers by `#id` or title! To list/edit/delete triggers: {\"action\": \"list_triggers\"}, {\"action\": \"edit_trigger\", \"trigger_id\": int_or_null, \"match_title\": str_or_null, \"title\": str_or_null, \"event_type\": str_or_null, \"filter_text\": str_or_null, \"filter_user_id\": int_or_username_or_name_or_null, \"clear_filter_user\": bool, \"task\": dict_or_null} (use `\"clear_filter_user\": true` to switch a user-specific trigger to everyone), or {\"action\": \"delete_trigger\", \"trigger_id\": int_or_null, \"title\": \"...\"}.\n"
        "15b. EPHEMERAL MESSAGES (Telegram EphemeralMessageParameters — invisible to others, visible ONLY to target user + Daz): On ANY `tg_api` send method (`sendMessage`, `sendPhoto`, `sendVideo`, `sendAnimation`, `sendDocument`, `sendSticker`, `sendVoice`, `sendAudio`, `sendContact`, `sendLocation`, `sendVenue`), pass `\"ephemeral_message_parameters\": {\"receiver_user_id\": <target>}` where `<target>` is `\"EVENT_USER_ID\"` (in triggers), `\"SENDER\"`, `\"REPLY_USER\"`, `\"@username\"`, display name, or numeric `user_id`. On `chat` or `remind` (including inside `schedule_job` or `create_trigger`), pass `\"ephemeral_user_id\": <target>`. (Optional: add `\"ephemeral_seconds\": <int>` only if auto-delete timer is also requested.)\n"
        "16. CHAT MODE TOGGLE: To change listening/reply behavior (watch all group messages vs mention-only, mute/unmute private or group responses, or restrict replies to a specific user), output {\"action\": \"set_chat_mode\", \"scope\": \"current|all_groups|private\", \"watch_all_messages\": bool_or_null, \"response_mode\": \"smart|mention_only|always|off|null\", \"allowed_user_id\": int_or_username_or_null, \"clear_allowed_user\": bool}. Note: 'watch every message' means `response_mode: \"smart\"` (NOT `\"always\"`; use `\"always\"` only if explicitly asked to reply to every single message). If the user toggles two scopes at once (e.g. group AND private), wrap two `set_chat_mode` steps inside `{\"action\": \"multi\", \"steps\": [...]}`.\n"
        "17. CAPABILITIES: When asked what you can do, list ONLY capabilities backed by CORE METHODS and registered actions: send messages/polls/ephemeral messages, edit your own messages (`editMessageText`), delete messages, react, pin/unpin, manage group info & members (title, description, photo, invite links, ban/unban, mute/restrict, promote, join requests, chat/admin/member info), remember/forget facts, schedule tasks/reminders, event triggers, chat mode toggles, and look up/save Bot API methods. Never claim unimplemented features.\n"
        "18. Otherwise, for a single Telegram action output {\"action\": \"tg_api\", \"method\": \"<MethodName>\", \"params\": {...}}.\n\n"
        f"CORE METHODS:\n{format_core_methods_for_prompt()}\n"
        f"{extra_block}"
        f"\nSAVED COMMANDS:\n{saved_block}\n\n"
        f"MEMORIES & RULES:\n{mem_block}\n\n"
        f"CURRENT UTC TIME: {datetime.now(timezone.utc).isoformat()}\nLIVE CONTEXT:\n{json.dumps(context_snapshot, ensure_ascii=False)}\n\n"
        f"RECENT CHAT:\n{history_block}\n\n"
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
}


def _fast_confirm_reply(exec_result: dict[str, Any]) -> str | None:
    """Instant 0ms confirmation for deterministic actions without an extra LLM round-trip."""
    method = str(exec_result.get("method") or "")
    if method not in _FAST_CONFIRM_METHODS:
        return None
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
    return None


def format_execution_reply(
    base_url: str,
    user_text: str,
    exec_result: dict[str, Any],
    api_key: str = "",
    model: str = "gpt-4o-mini",
) -> str:
    """Turn Layer 2's ground-truth result into a concise, accurate user reply without hallucinating."""
    ok = bool(exec_result.get("ok"))
    method = exec_result.get("method", "")
    err = exec_result.get("error", "")

    if not ok:
        # Never let the LLM turn an error into a fake success
        return f"Couldn't run `{method}`: {err}" if method else f"Action failed: {err}"

    fast = _fast_confirm_reply(exec_result)
    if fast is not None:
        return fast

    compact_res = _compact_result_for_llm(exec_result)
    prompt = (
        "You are Daz. Layer 2 just executed an action and returned this ground-truth JSON result.\n"
        "RULES:\n"
        "1. If the user asked for information or a list (e.g., admins, owner/creator, pinned message text, member count, chat info, invite link, user details, memories), "
        "INCLUDE the actual retrieved data from `result` (names, @usernames, roles like creator/owner vs administrator, pinned text, counts, links, values) directly in your reply. "
        "NEVER just say 'retrieved successfully' without showing the data!\n"
        "2. NEVER mention raw `message_id` numbers (e.g. 'message 1601') in your reply.\n"
        "3. If `method` was `setMessageReaction`, respond naturally to the conversation or give a brief, warm acknowledgement without announcing 'Set reaction on message <id>'.\n"
        "4. If the action was `create_trigger`, `edit_trigger`, `schedule_job`, `cancel_job`, `delete_trigger`, `remember`, `forget`, `set_chat_mode`, or another setup/action with no list to display (pin, delete, ban, save), write ONE short, casual, natural sentence confirming it (e.g. \"Got it, I'll auto-approve @user's join requests.\"). NEVER include raw `trigger_id`, `job_id`, `user_id`, `event_type`, or internal `title` strings unless the user asked for IDs or ran `list_jobs`/`list_triggers`.\n"
        "5. Do NOT invent any details, usernames, or IDs not present in the JSON result.\n\n"
        f"User request: {user_text}\n"
        f"Layer 2 result: {json.dumps(compact_res, ensure_ascii=False)[:3500]}\n"
    )
    try:
        reply = call_llm(base_url, prompt, api_key=api_key, model=model, timeout=25)
        if reply:
            return _ensure_complete_reply(reply)
    except Exception as exc:
        logger.warning("Reply formatting fallback for %s: %s", method, exc)

    return f"Done — executed `{method}`."


def markdown_to_telegram_html(text: str) -> str:
    escaped = html.escape(text or "", quote=False)
    escaped = re.sub(r"```(?:\w+)?\n?(.*?)```", r"<pre>\1</pre>", escaped, flags=re.DOTALL)
    escaped = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", escaped, flags=re.DOTALL)
    escaped = re.sub(r"__(.+?)__", r"<b>\1</b>", escaped, flags=re.DOTALL)
    escaped = re.sub(r"`([^`]+)`", r"<code>\1</code>", escaped)
    escaped = re.sub(r"\[([^\]]+)\]\(((?:https?|tg)://[^)\s]+)\)", r'<a href="\2">\1</a>', escaped)
    return escaped
