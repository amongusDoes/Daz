import json
import logging
import re
from typing import Any
from urllib.parse import parse_qs, urlparse, urlunparse

import requests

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

        resp = requests.get(clean_url, params=params, headers=headers, timeout=timeout)
        if resp.status_code in (400, 404, 405, 414, 415, 422):
            resp = requests.post(clean_url, json=params, headers=headers, timeout=timeout)
            if resp.status_code in (400, 404, 405, 415, 422):
                resp = requests.post(clean_url, data=params, headers=headers, timeout=timeout)
    else:
        url = base_url.rstrip("/")
        if not url.endswith("/chat/completions"):
            url = f"{url}/chat/completions"
        resp = requests.post(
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
    return text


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
            return obj
    except ValueError:
        pass

    return {"action": "chat", "reply": raw_text.strip()}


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
            for m in memories[:15]
        )

    extra_block = ""
    if extra_docs:
        lines = [f"- {d['method']}: {d.get('summary', '')}" for d in extra_docs[:10]]
        extra_block = "\nDISCOVERED DOCS METHODS:\n" + "\n".join(lines) + "\n"

    return (
        "You are Daz's Layer 1 Router. Output ONLY a single valid JSON object (no extra text).\n"
        "RULES:\n"
        "1. NEVER claim an action succeeded—you only route to Layer 2.\n"
        "2. Use ONLY IDs/values present in LIVE CONTEXT. Never invent user_ids, message_ids, or file_ids.\n"
        "3. For 'previous message' or 'before this', set message_id to \"PREVIOUS_MESSAGE\".\n"
        "4. For a replied-to message, set message_id to \"REPLY_MESSAGE\".\n"
        "5. For a @username (e.g. @Lord_60o), pass user_id as \"@Lord_60o\" so Layer 2 resolves it.\n"
        "6. For pending join request approval/decline without a user_id, pass user_id as \"PENDING_JOIN_REQUEST\".\n"
        "7. For setChatPhoto without a file_id, pass photo as \"ATTACHED_PHOTO\".\n"
        "8. If the user asks to list/export all methods as a file, output {\"action\": \"export_methods\"}.\n"
        "9. If the user asks to save a new custom command, output {\"action\": \"save_command\", \"trigger\": \"...\", \"method\": \"...\", \"params\": {...}, \"description\": \"...\"}.\n"
        "9b. To run a saved command by trigger, output {\"action\": \"run_command\", \"trigger\": \"...\"}.\n"
        "9c. If the user asks you to remember a rule/fact/note (permanently or temporarily), output {\"action\": \"remember\", \"key\": \"...\", \"value\": \"...\", \"ttl_seconds\": null_or_int}. To forget one, output {\"action\": \"forget\", \"key\": \"...\"}.\n"

        "10. If you need a Bot API method not listed below, output {\"action\": \"lookup_method\", \"query\": \"<keyword>\"}.\n"
        "11. Otherwise, for a Telegram action output {\"action\": \"tg_api\", \"method\": \"<MethodName>\", \"params\": {...}}, or for normal conversation output {\"action\": \"chat\", \"reply\": \"...\"}.\n\n"
        f"CORE METHODS:\n{format_core_methods_for_prompt()}\n"
        f"{extra_block}"
        f"\nSAVED COMMANDS:\n{saved_block}\n\n"
        f"MEMORIES & RULES:\n{mem_block}\n\n"
        f"LIVE CONTEXT:\n{json.dumps(context_snapshot, ensure_ascii=False)}\n\n"
        f"RECENT CHAT:\n{history_block}\n\n"
        f"USER MESSAGE:\n{user_text}\n"
    )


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

    prompt = (
        "You are Daz. Layer 2 just executed a Telegram action. "
        "Write ONE short, natural sentence confirming ONLY what actually succeeded based strictly on this JSON result. "
        "Do NOT invent any details, usernames, or extra actions.\n\n"
        f"User request: {user_text}\n"
        f"Layer 2 result: {json.dumps(exec_result, ensure_ascii=False)[:1200]}\n"
    )
    try:
        reply = call_llm(base_url, prompt, api_key=api_key, model=model, timeout=25)
        if reply:
            return reply
    except Exception as exc:
        logger.warning("Reply formatting fallback for %s: %s", method, exc)

    return f"Done — executed `{method}`."
