import logging
from typing import Any

import requests

from db import Database
from docs_lookup import build_methods_export_text, search_bot_api_docs

logger = logging.getLogger("Daz.Layer2")



REACTION_FALLBACKS: dict[str, str] = {
    "😂": "🤣",
    "😊": "😁",
    "😅": "😁",
    "🙌": "👏",
    "✨": "🎉",
    "✅": "👍",
    "❌": "👎",
    "💯": "🔥",
}

class Layer2Executor:
    """
    Layer 2 (3 Tasks):
    1. Retrieve & resolve the formatted action + live Telegram IDs (never guessing).
    2. Execute it directly against the Telegram Bot API (or local DB/docs action).
    3. Return the ground-truth result to Layer 1.
    """

    def __init__(self, bot_token: str, db: Database) -> None:
        self.bot_token = bot_token.strip()
        self.db = db

    def _resolve_params(self, method: str, raw_params: dict[str, Any], ctx: dict[str, Any]) -> tuple[dict[str, Any], str | None]:
        params = dict(raw_params or {})
        chat_id = ctx["chat_id"]

        # Always ground chat_id
        if "chat_id" not in params or params["chat_id"] in (None, "", "current", "CURRENT_CHAT"):
            if method not in {"setMyName", "setMyDescription", "getMe"}:
                params["chat_id"] = chat_id

        # Resolve message_id placeholders
        msg_id = params.get("message_id")
        if isinstance(msg_id, str):
            token = msg_id.strip().upper()
            if token in {"REPLY_MESSAGE", "REPLIED_MESSAGE"}:
                resolved = ctx.get("reply_message_id")
                if not resolved:
                    return params, "No replied-to message found. Reply to the message you want me to target."
                params["message_id"] = resolved
            elif token in {"PREVIOUS_MESSAGE", "PREV_MESSAGE", "LAST_MESSAGE"}:
                resolved = ctx.get("previous_message_id")
                if not resolved:
                    return params, "No previous message found in recent chat history."
                params["message_id"] = resolved
            elif token.lstrip("-").isdigit():
                params["message_id"] = int(token)

        # Resolve user_id placeholders (@username or PENDING_JOIN_REQUEST)
        user_id = params.get("user_id")
        if isinstance(user_id, str):
            token = user_id.strip()
            upper = token.upper()
            if upper in {"PENDING_JOIN_REQUEST", "JOIN_REQUEST"}:
                pending = self.db.get_pending_join_requests(chat_id)
                if not pending:
                    return params, "No pending join requests recorded for this group."
                params["user_id"] = pending[0]["user_id"]
            elif token.startswith("@"):
                found = self.db.find_user_by_username(chat_id, token)
                if not found:
                    return params, f"I haven't seen {token} in this chat yet, so I don't have their numeric user ID."
                params["user_id"] = found["user_id"]
            elif token.lstrip("-").isdigit():
                params["user_id"] = int(token)

        # Resolve photo placeholder for setChatPhoto
        if method == "setChatPhoto":
            photo = params.get("photo")
            if not photo or (isinstance(photo, str) and photo.strip().upper() == "ATTACHED_PHOTO"):
                file_id = ctx.get("photo_file_id")
                if not file_id:
                    return params, "No photo was attached or replied to. Send or reply to a photo and ask again."
                params["photo"] = file_id

        # Normalize setMessageReaction format if LLM passed a plain emoji string
        if method == "setMessageReaction" and isinstance(params.get("reaction"), str):
            emoji = params["reaction"].strip()
            params["reaction"] = [{"type": "emoji", "emoji": emoji}]

        return params, None

    def _call_telegram_api(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        url = f"https://api.telegram.org/bot{self.bot_token}/{method}"
        try:
            resp = requests.post(url, json=params, timeout=20)
            data = resp.json()
        except Exception as exc:
            return {"ok": False, "method": method, "params": params, "error": f"HTTP error: {exc}"}

        if not data.get("ok"):
            return {
                "ok": False,
                "method": method,
                "params": params,
                "error": data.get("description") or f"Telegram error {data.get('error_code')}",
                "telegram_response": data,
            }

        return {
            "ok": True,
            "method": method,
            "params": params,
            "result": data.get("result"),
        }

    def execute(self, decision: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        action = decision.get("action", "chat")

        if action == "remember":
            key = str(decision.get("key") or "").strip()
            value = str(decision.get("value") or "").strip()
            ttl_raw = decision.get("ttl_seconds")
            ttl = int(ttl_raw) if isinstance(ttl_raw, (int, float)) and ttl_raw > 0 else None
            if not key or not value:
                return {"ok": False, "action": action, "error": "Both key and value are required to remember something."}
            self.db.save_memory(ctx["chat_id"], key, value, ttl_seconds=ttl)
            return {"ok": True, "action": action, "method": "remember", "key": key, "value": value, "ttl_seconds": ttl}

        if action == "forget":
            key = str(decision.get("key") or "").strip()
            if not key:
                return {"ok": False, "action": action, "error": "Key is required to forget a memory."}
            self.db.delete_memory(ctx["chat_id"], key)
            return {"ok": True, "action": action, "method": "forget", "key": key}

        if action == "run_command":
            trigger = str(decision.get("trigger") or "").strip().lower()
            saved = next((c for c in self.db.list_saved_commands() if c["trigger"] == trigger), None)
            if not saved:
                return {"ok": False, "action": action, "error": f"Saved command '{trigger}' not found."}
            return self.execute({"action": "tg_api", "method": saved["method"], "params": saved.get("params", {})}, ctx)

        if action == "save_command":
            trigger = str(decision.get("trigger") or "").strip()
            method = str(decision.get("method") or "").strip()
            params = decision.get("params") if isinstance(decision.get("params"), dict) else {}
            desc = str(decision.get("description") or "").strip()
            if not trigger or not method:
                return {"ok": False, "action": action, "error": "Both trigger and method are required to save a command."}
            self.db.save_command(trigger, method, params, desc)
            return {"ok": True, "action": action, "method": "save_command", "trigger": trigger, "saved_method": method}

        if action == "export_methods":
            saved = self.db.list_saved_commands()
            cached = self.db.list_cached_methods()
            content = build_methods_export_text(saved, cached)
            return {"ok": True, "action": action, "method": "export_methods", "file_content": content, "filename": "daz_methods.txt"}

        if action == "lookup_method":
            query = str(decision.get("query") or "").strip()
            docs = search_bot_api_docs(query)
            for d in docs:
                self.db.cache_method(d["method"], d.get("summary", ""), [], d.get("source_url", ""))
            return {"ok": bool(docs), "action": action, "query": query, "docs": docs}

        if action == "tg_api":
            method = str(decision.get("method") or "").strip()
            raw_params = decision.get("params") if isinstance(decision.get("params"), dict) else {}
            if not method:
                return {"ok": False, "action": action, "error": "Missing Bot API method name."}
            resolved_params, err = self._resolve_params(method, raw_params, ctx)
            if err:
                return {"ok": False, "action": action, "method": method, "error": err}
            res = self._call_telegram_api(method, resolved_params)
            if (
                not res.get("ok")
                and method == "setMessageReaction"
                and "REACTION_INVALID" in str(res.get("error", ""))
                and isinstance(resolved_params.get("reaction"), list)
                and resolved_params["reaction"]
            ):
                orig_emoji = str(resolved_params["reaction"][0].get("emoji", ""))
                fb_emoji = REACTION_FALLBACKS.get(orig_emoji)
                if fb_emoji:
                    fb_params = dict(resolved_params)
                    fb_params["reaction"] = [{"type": "emoji", "emoji": fb_emoji}]
                    fb_res = self._call_telegram_api(method, fb_params)
                    if fb_res.get("ok"):
                        fb_res["fallback_from"] = orig_emoji
                        fb_res["fallback_to"] = fb_emoji
                        res = fb_res
            # Clean up pending join request if approved/declined
            if res.get("ok") and method in {"approveChatJoinRequest", "declineChatJoinRequest"}:
                uid = resolved_params.get("user_id")
                if isinstance(uid, int):
                    self.db.remove_join_request(ctx["chat_id"], uid)
            return res

        return {"ok": True, "action": "chat", "reply": decision.get("reply", "")}
