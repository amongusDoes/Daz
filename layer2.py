import ast
import html
import logging
import threading
import re
from datetime import datetime, timedelta, timezone
from typing import Any

import requests
from requests.adapters import HTTPAdapter

_ORIG_REQUESTS_POST = requests.post
_ORIG_REQUESTS_GET = requests.get
_HTTP = requests.Session()
_HTTP.mount("https://", HTTPAdapter(pool_connections=10, pool_maxsize=20))

from db import Database
from docs_lookup import build_methods_export_text, search_bot_api_docs
from learning import apply_draft_to_memories
from layer1 import markdown_to_telegram_html

logger = logging.getLogger("Daz.Layer2")



EPHEMERAL_SEND_METHODS = {
    "sendMessage",
    "sendPhoto",
    "sendVideo",
    "sendAnimation",
    "sendDocument",
    "sendSticker",
    "sendVoice",
    "sendAudio",
    "sendPoll",
    "sendLocation",
    "copyMessage",
    "forwardMessage",
}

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

CUSTOM_ACTIONS: dict[str, dict[str, Any]] = {
    "multi": {"params": ["steps"], "desc": "Execute multiple actions sequentially"},
    "batch": {"params": ["method", "count?", "start_message_id?", "end_message_id?", "from_message_id?", "message_ids?", "user_ids?", "include_bot?", "include_sender?", "exclude_current?", "filter_user_id?", "params?"], "desc": "Run any Telegram Bot API method across ANY range (start_message_id..end_message_id), ANY count of recent messages (up to 500 in 100-chunks), or explicit message_ids/user_ids"},
    "remind": {"params": ["text", "ephemeral_user_id?"], "desc": "Send a reminder message"},
    "schedule_job": {"params": ["title", "delay_seconds?", "run_at?", "interval_seconds?", "task"], "desc": "Schedule a one-off or recurring job"},
    "list_jobs": {"params": [], "desc": "List active scheduled jobs"},
    "cancel_job": {"params": ["job_id?", "title?"], "desc": "Cancel a scheduled job"},
    "create_trigger": {"params": ["title", "event_type", "filter_text?", "filter_user_id?", "task"], "desc": "Create an event trigger"},
    "list_triggers": {"params": [], "desc": "List active event triggers"},
    "edit_trigger": {"params": ["trigger_id?", "match_title?", "title?", "event_type?", "filter_text?", "filter_user_id?", "task?"], "desc": "Edit an existing event trigger"},
    "delete_trigger": {"params": ["trigger_id?", "title?"], "desc": "Delete an event trigger"},
    "remember": {"params": ["key", "value", "ttl_seconds?"], "desc": "Save a memory or rule in Neon"},
    "list_memories": {"params": [], "desc": "List saved memories and rules"},
    "forget": {"params": ["key"], "desc": "Delete a saved memory by key"},
    "run_command": {"params": ["trigger"], "desc": "Execute a saved custom command"},
    "save_command": {"params": ["trigger", "method", "params?", "description?"], "desc": "Save a reusable custom command"},
    "export_methods": {"params": [], "desc": "Export all available and saved methods as a file"},
    "send_file": {"params": ["filename", "content", "caption?"], "desc": "Send a generated text/code/data file as a document"},
    "sandbox_run": {"params": ["command?", "code?", "files?", "return_files?", "timeout?", "summary?"], "desc": "Run shell commands (curl, bash, python3, git) or Python code in an isolated ephemeral Altare sandbox and auto-save a run summary to memory"},
    "set_chat_mode": {"params": ["scope?", "watch_all_messages?", "response_mode?", "allowed_user_id?", "clear_allowed_user?"], "desc": "Update chat listening/public mode"},
    "set_learning_mode": {"params": ["enabled"], "desc": "Toggle learning observation mode"},
    "review_learning": {"params": [], "desc": "Organize observed chat into a reviewable learning draft"},
    "approve_learning_draft": {"params": ["draft_id"], "desc": "Approve a learning draft"},
    "reject_learning_draft": {"params": ["draft_id"], "desc": "Reject a learning draft"},
    "get_reactions": {"params": ["message_id?"], "desc": "Read user reactions recorded on a message"},
    "search_archive": {"params": ["query?", "limit?"], "desc": "Search archived older chat messages"},
    "analyze_image": {"params": ["prompt"], "desc": "Analyze an attached or replied image, video, GIF, or sticker via vision"},
    "analyze_profile_photo": {"params": ["target?", "prompt?"], "desc": "Analyze a user's or group's profile photo via vision"},
    "add_emoji_pack": {"params": ["pack"], "desc": "Import custom emojis from a Telegram emoji pack"},
    "list_emojis": {"params": ["pack?"], "desc": "List saved custom emojis"},
    "tag_emoji": {"params": ["ref", "meaning"], "desc": "Tag a saved custom emoji with a meaning"},
    "delete_emoji": {"params": ["ref"], "desc": "Delete a saved custom emoji"},
    "chat": {"params": ["reply?", "intent?", "reply_to_message_id?", "react_emoji?"], "desc": "Send a natural or rich formatted reply"},
    "ignore": {"params": ["reason?"], "desc": "Stay silent when no response is needed"},
}


def build_actions_registry_seed() -> list[dict[str, Any]]:
    from docs_lookup import CORE_METHODS
    seed: list[dict[str, Any]] = []
    for name, info in CORE_METHODS.items():
        seed.append({
            "action_name": name,
            "category": "core_method",
            "description": info.get("desc", ""),
            "params": info.get("params", []),
            "source": "docs_lookup.CORE_METHODS",
            "enabled": True,
        })
    for name, info in CUSTOM_ACTIONS.items():
        seed.append({
            "action_name": name,
            "category": "custom_action",
            "description": info.get("desc", ""),
            "params": info.get("params", []),
            "source": "layer2.CUSTOM_ACTIONS",
            "enabled": True,
        })
    return seed



def _normalize_cond_expr(expr: str) -> str:
    s = (expr or "").strip()
    if s.lower().startswith("cond:"):
        s = s[5:].strip()
    low = s.lower()
    if low.startswith("if "):
        s = s[3:].strip()
    elif low.startswith("when "):
        s = s[5:].strip()
    if s.endswith(":"):
        s = s[:-1].strip()
    # Replace JSON-style literals outside quotes
    s = re.sub(r"\btrue\b", "True", s, flags=re.IGNORECASE)
    s = re.sub(r"\bfalse\b", "False", s, flags=re.IGNORECASE)
    s = re.sub(r"\bnull\b", "None", s, flags=re.IGNORECASE)
    # Allow Telegram JSON key `.from` (reserved Python keyword) and `.from_user`
    s = re.sub(r"\.from\b", '["from"]', s)
    return s


def _looks_like_cond_expr(expr: str) -> bool:
    s = (expr or "").strip().lower()
    if s.startswith("ai:"):
        s = s[3:].strip()
    return s.startswith((
        "cond:", "message.", "msg.", "message[", "msg[",
        "if message.", "if msg.", "if message[", "if msg[",
        "when message.", "when msg.", "not message.", "not msg.",
    ))


def _resolve_cond_value(node: ast.AST, msg_dict: dict[str, Any]) -> Any:
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        vals = [_resolve_cond_value(el, msg_dict) for el in node.elts]
        return tuple(vals) if isinstance(node.op if hasattr(node, "op") else node, ast.Tuple) else (set(vals) if isinstance(node, ast.Set) else vals)
    if isinstance(node, ast.UnaryOp):
        val = _resolve_cond_value(node.operand, msg_dict)
        if isinstance(node.op, ast.Not):
            return not bool(val)
        if isinstance(node.op, ast.USub) and isinstance(val, (int, float)):
            return -val
        if isinstance(node.op, ast.UAdd) and isinstance(val, (int, float)):
            return +val
        raise ValueError("Unsupported unary operator in condition.")
    if isinstance(node, ast.BoolOp):
        if isinstance(node.op, ast.And):
            for v in node.values:
                if not bool(_resolve_cond_value(v, msg_dict)):
                    return False
            return True
        if isinstance(node.op, ast.Or):
            for v in node.values:
                if bool(_resolve_cond_value(v, msg_dict)):
                    return True
            return False
        raise ValueError("Unsupported boolean operator in condition.")
    if isinstance(node, ast.Compare):
        left = _resolve_cond_value(node.left, msg_dict)
        for op, comp in zip(node.ops, node.comparators):
            right = _resolve_cond_value(comp, msg_dict)
            if isinstance(op, ast.Eq):
                ok = (left == right)
            elif isinstance(op, ast.NotEq):
                ok = (left != right)
            elif isinstance(op, ast.Is):
                ok = (left is right)
            elif isinstance(op, ast.IsNot):
                ok = (left is not right)
            elif isinstance(op, ast.In):
                ok = (left in right) if right is not None else False
            elif isinstance(op, ast.NotIn):
                ok = (left not in right) if right is not None else True
            elif isinstance(op, ast.Lt):
                ok = left is not None and right is not None and left < right
            elif isinstance(op, ast.LtE):
                ok = left is not None and right is not None and left <= right
            elif isinstance(op, ast.Gt):
                ok = left is not None and right is not None and left > right
            elif isinstance(op, ast.GtE):
                ok = left is not None and right is not None and left >= right
            else:
                raise ValueError("Unsupported comparison operator in condition.")
            if not ok:
                return False
            left = right
        return True
    parts: list[Any] = []
    cur: ast.AST = node
    while True:
        if isinstance(cur, ast.Attribute):
            parts.append(cur.attr)
            cur = cur.value
        elif isinstance(cur, ast.Subscript):
            sl = cur.slice
            if isinstance(sl, ast.Constant):
                parts.append(sl.value)
            else:
                raise ValueError("Only constant subscripts are allowed in condition.")
            cur = cur.value
        elif isinstance(cur, ast.Name):
            parts.append(cur.id)
            break
        else:
            raise ValueError(f"Unsupported expression node in condition: {type(cur).__name__}")
    parts.reverse()
    if parts and parts[0] in ("message", "msg"):
        parts = parts[1:]
    val: Any = msg_dict
    for p in parts:
        if isinstance(val, dict):
            if p == "from_user" and "from_user" not in val and "from" in val:
                p = "from"
            if p not in val:
                return None
            val = val[p]
        elif isinstance(val, (list, tuple)) and isinstance(p, int):
            if 0 <= p < len(val):
                val = val[p]
            else:
                return None
        else:
            return None
    return val


def validate_message_condition(expr: str) -> tuple[bool, str]:
    norm = _normalize_cond_expr(expr)
    if not norm:
        return False, "Empty condition expression."
    try:
        tree = ast.parse(norm, mode="eval")
        _resolve_cond_value(tree.body, {})
        return True, norm
    except Exception as e:
        return False, str(e)


def eval_message_condition(expr: str, msg_dict: dict[str, Any] | None) -> bool:
    norm = _normalize_cond_expr(expr)
    if not norm:
        return False
    try:
        tree = ast.parse(norm, mode="eval")
        return bool(_resolve_cond_value(tree.body, msg_dict or {}))
    except Exception:
        logger.warning("Failed to evaluate message condition: %s", expr)
        return False


class Layer2Executor:
    """
    Layer 2 (3 Tasks):
    1. Retrieve & resolve the formatted action + live Telegram IDs (never guessing).
    2. Execute it directly against the Telegram Bot API (or local DB/docs action).
    3. Return the ground-truth result to Layer 1.
    """

    def __init__(self, bot_token: str, db: Database, trainer_url: str = "") -> None:
        self.bot_token = bot_token.strip()
        self.db = db
        self.trainer_url = (trainer_url or "").strip().rstrip("/")
        self._last_photo_by_chat: dict[int, str] = {}

    @staticmethod
    def _extract_ephemeral_seconds(decision: dict[str, Any], params: dict[str, Any] | None = None) -> int | None:
        raw_val = None
        if isinstance(params, dict):
            for k in ("ephemeral_seconds", "delete_after_seconds", "auto_delete_seconds", "ttl_seconds"):
                if k in params:
                    val = params.pop(k)
                    if raw_val is None and val is not None:
                        raw_val = val
        if raw_val is None:
            for k in ("ephemeral_seconds", "delete_after_seconds", "auto_delete_seconds"):
                if decision.get(k) is not None:
                    raw_val = decision.get(k)
                    break
        if isinstance(raw_val, (int, float)) and not isinstance(raw_val, bool) and raw_val > 0:
            return int(raw_val)
        if isinstance(raw_val, str) and raw_val.strip().isdigit() and int(raw_val.strip()) > 0:
            return int(raw_val.strip())
        return None

    def schedule_ephemeral_delete(self, chat_id: int, message_id: int, delay_seconds: int) -> None:
        delay = max(1, int(delay_seconds))
        delete_at = datetime.now(timezone.utc) + timedelta(seconds=delay)
        self.db.schedule_message_delete(chat_id, message_id, delete_at)
        if delay <= 15:
            t = threading.Timer(delay, self._delete_ephemeral_now, args=(chat_id, message_id))
            t.daemon = True
            t.start()

    def _delete_ephemeral_now(self, chat_id: int, message_id: int) -> None:
        try:
            self._call_telegram_api("deleteMessage", {"chat_id": chat_id, "message_id": message_id})
        except Exception:
            logger.exception("Ephemeral delete failed for chat=%s msg=%s", chat_id, message_id)
        finally:
            try:
                self.db.remove_scheduled_delete(chat_id, message_id)
            except Exception:
                pass

    def _resolve_params(self, method: str, raw_params: dict[str, Any], ctx: dict[str, Any]) -> tuple[dict[str, Any], str | None]:
        params = dict(raw_params or {})
        chat_id = ctx["chat_id"]

        # Always ground chat_id (including user bio/profile targets for getChat)
        if "chat_id" not in params or params["chat_id"] in (None, "", "current", "CURRENT_CHAT"):
            if method not in {"setMyName", "setMyDescription", "getMe"}:
                params["chat_id"] = chat_id
        elif isinstance(params.get("chat_id"), str):
            raw_cid = params["chat_id"].strip()
            upper_cid = raw_cid.upper()
            if upper_cid in {"BOT", "SELF_BOT", "DAZ"}:
                bot_id = ctx.get("self_bot_id")
                if not bot_id:
                    return params, "Could not determine Daz's own bot ID."
                params["chat_id"] = bot_id
            elif upper_cid in {"EVENT_USER", "EVENT_USER_ID"}:
                ev_uid = ctx.get("event_user_id") or ctx.get("sender_id")
                if not ev_uid:
                    return params, "No event user ID available."
                params["chat_id"] = ev_uid
            elif upper_cid in {"SENDER", "SELF", "MY_ID", "CURRENT_USER"}:
                sender_id = ctx.get("sender_id")
                if not sender_id:
                    return params, "Could not determine the sender's user ID."
                params["chat_id"] = sender_id
            elif upper_cid in {"REPLY_USER", "REPLIED_USER"}:
                reply_uid = ctx.get("reply_user_id")
                if not reply_uid:
                    return params, "No replied-to user found. Reply to the user's message first."
                params["chat_id"] = reply_uid
            elif raw_cid.lstrip("-").isdigit():
                params["chat_id"] = int(raw_cid)
            else:
                found = self.db.find_user(chat_id, raw_cid)
                if found:
                    params["chat_id"] = found["user_id"]

        def _resolve_msg_ref(val: Any) -> tuple[Any, str | None]:
            if isinstance(val, int):
                return val, None
            if not isinstance(val, str):
                return val, None
            token = val.strip().upper()
            if token in {"EVENT_MESSAGE", "EVENT_MESSAGE_ID"}:
                resolved = ctx.get("event_message_id") or ctx.get("current_message_id")
                if not resolved:
                    return val, "No event message ID available."
                return resolved, None
            if token in {"REPLY_MESSAGE", "REPLIED_MESSAGE"}:
                resolved = ctx.get("reply_message_id")
                if not resolved:
                    return val, "No replied-to message found. Reply to the message you want me to target."
                return resolved, None
            if token in {"LAST_TARGET_MESSAGE", "REACTED_MESSAGE", "LAST_REACTED_MESSAGE"}:
                resolved = self.db.get_last_target_message(chat_id) or ctx.get("last_target_message_id")
                if not resolved:
                    return val, "I don't have a previously targeted message recorded yet."
                return resolved, None
            if token in {"LAST_SENT_MESSAGE", "JUST_SENT_MESSAGE", "PREVIOUS_STEP_MESSAGE"}:
                resolved = ctx.get("last_sent_message_id") or self.db.get_previous_bot_message_id(
                    chat_id, ctx.get("self_bot_id"), ctx.get("current_message_id"), 1
                )
                if not resolved:
                    return val, "I haven't sent a message to target yet."
                return resolved, None
            if token in {"SELF_LAST_MESSAGE", "BOT_LAST_MESSAGE", "YOUR_LAST_MESSAGE", "MY_BOT_MESSAGE"}:
                resolved = self.db.get_previous_bot_message_id(
                    chat_id, ctx.get("self_bot_id"), ctx.get("current_message_id"), 1
                )
                if not resolved:
                    return val, "I couldn't find a recent message sent by me in this chat."
                return resolved, None
            m_self_prev = re.match(r"^(?:SELF_LAST|BOT_LAST)_(\d+)$", token)
            if m_self_prev:
                n = int(m_self_prev.group(1))
                resolved = self.db.get_previous_bot_message_id(chat_id, ctx.get("self_bot_id"), ctx.get("current_message_id"), n)
                if not resolved:
                    return val, f"Could not find my message {n} steps back in recent chat history."
                return resolved, None
            if token in {"MY_PREVIOUS_MESSAGE", "PREVIOUS_USER_MESSAGE", "MY_LAST_MESSAGE"}:
                resolved = ctx.get("previous_user_message_id") or self.db.get_previous_user_message_id(
                    chat_id, ctx.get("sender_id"), ctx.get("current_message_id"), 1
                )
                if not resolved:
                    return val, "No previous message from you found in recent chat history."
                return resolved, None
            m_my_prev = re.match(r"^MY_PREVIOUS_(\d+)$", token)
            if m_my_prev:
                n = int(m_my_prev.group(1))
                resolved = self.db.get_previous_user_message_id(chat_id, ctx.get("sender_id"), ctx.get("current_message_id"), n)
                if not resolved:
                    return val, f"Could not find your message {n} steps back in recent chat history."
                return resolved, None
            if token in {"PREVIOUS_MESSAGE", "PREV_MESSAGE", "LAST_MESSAGE"}:
                resolved = ctx.get("previous_message_id") or self.db.get_previous_message_id(chat_id, ctx.get("current_message_id"), 1)
                if not resolved:
                    return val, "No previous message found in recent chat history."
                return resolved, None
            m_prev = re.match(r"^PREVIOUS_(\d+)$", token)
            if m_prev:
                n = int(m_prev.group(1))
                resolved = self.db.get_previous_message_id(chat_id, ctx.get("current_message_id"), n)
                if not resolved:
                    return val, f"Could not find message {n} steps back in recent chat history."
                return resolved, None
            if token.startswith("USER_MESSAGE:"):
                target_ref = val.strip().split(":", 1)[1].strip()
                found = self.db.find_user(chat_id, target_ref)
                if not found:
                    return val, f"Could not find user '{target_ref}' in this chat yet."
                resolved = self.db.get_previous_user_message_id(chat_id, found["user_id"], ctx.get("current_message_id"), 1)
                if not resolved:
                    return val, f"No recent message from '{target_ref}' found in chat history."
                return resolved, None
            if token.lstrip("-").isdigit():
                return int(token), None
            return val, None

        for key in ("message_id", "reply_to_message_id"):
            if key in params and params[key] is not None:
                resolved, err = _resolve_msg_ref(params[key])
                if err:
                    return params, err
                params[key] = resolved

        if isinstance(params.get("reply_parameters"), dict) and "message_id" in params["reply_parameters"]:
            resolved, err = _resolve_msg_ref(params["reply_parameters"]["message_id"])
            if err:
                return params, err
            params["reply_parameters"] = {**params["reply_parameters"], "message_id": resolved}

        if method == "sendMessage" and "message_id" in params:
            target_id = params.pop("message_id")
            if "reply_parameters" not in params and "reply_to_message_id" not in params and isinstance(target_id, int):
                params["reply_parameters"] = {"message_id": target_id}

        def _resolve_user_ref(raw_val: Any) -> tuple[Any, str | None]:
            if isinstance(raw_val, int) and not isinstance(raw_val, bool):
                return raw_val, None
            if not isinstance(raw_val, str):
                return raw_val, None
            tok = raw_val.strip()
            up = tok.upper()
            if up in {"EVENT_USER", "EVENT_USER_ID"}:
                ev_uid = ctx.get("event_user_id") or ctx.get("sender_id")
                if not ev_uid:
                    return raw_val, "No event user ID available."
                return ev_uid, None
            if up in {"SENDER", "SELF", "MY_ID", "CURRENT_USER"}:
                sender_id = ctx.get("sender_id")
                if not sender_id:
                    return raw_val, "Could not determine the sender's user ID."
                return sender_id, None
            if up in {"REPLY_USER", "REPLIED_USER"}:
                reply_uid = ctx.get("reply_user_id")
                if not reply_uid:
                    return raw_val, "No replied-to user found. Reply to the user's message first."
                return reply_uid, None
            if up in {"PENDING_JOIN_REQUEST", "JOIN_REQUEST"}:
                pending = self.db.get_pending_join_requests(chat_id)
                if not pending:
                    return raw_val, "No pending join requests recorded for this group."
                return pending[0]["user_id"], None
            if tok.lstrip("-").isdigit():
                return int(tok), None
            found = self.db.find_user(chat_id, tok)
            if not found:
                return raw_val, f"I haven't seen {tok} in this chat yet, so I don't have their numeric user ID."
            return found["user_id"], None

        # Resolve ephemeral_message_parameters (Telegram Bot API 10.3+ user-only invisible group messages)
        eph_shorthand_uid = None
        for k in ("ephemeral_user_id", "receiver_user_id", "visible_to_user_id"):
            if k in params:
                val = params.pop(k)
                if val is not None and val != "" and eph_shorthand_uid is None:
                    eph_shorthand_uid = val
        if params.pop("ephemeral", None) is True and eph_shorthand_uid is None and "ephemeral_message_parameters" not in params:
            eph_shorthand_uid = "EVENT_USER_ID" if ctx.get("event_user_id") else "SENDER"
        if eph_shorthand_uid is not None and "ephemeral_message_parameters" not in params:
            params["ephemeral_message_parameters"] = {"receiver_user_id": eph_shorthand_uid}
        if isinstance(params.get("ephemeral_message_parameters"), dict):
            ep_dict = dict(params["ephemeral_message_parameters"])
            if ep_dict.get("receiver_user_id") not in (None, ""):
                resolved_ruid, rerr = _resolve_user_ref(ep_dict["receiver_user_id"])
                if rerr:
                    return params, rerr
                ep_dict["receiver_user_id"] = resolved_ruid
            params["ephemeral_message_parameters"] = ep_dict

        # Resolve user_id placeholders (@username or PENDING_JOIN_REQUEST)
        user_id = params.get("user_id")
        if isinstance(user_id, str):
            token = user_id.strip()
            upper = token.upper()
            if upper in {"EVENT_USER", "EVENT_USER_ID"}:
                ev_uid = ctx.get("event_user_id") or ctx.get("sender_id")
                if not ev_uid:
                    return params, "No event user ID available."
                params["user_id"] = ev_uid
            elif upper in {"PENDING_JOIN_REQUEST", "JOIN_REQUEST"}:
                pending = self.db.get_pending_join_requests(chat_id)
                if not pending:
                    return params, "No pending join requests recorded for this group."
                params["user_id"] = pending[0]["user_id"]
            elif token.lstrip("-").isdigit():
                params["user_id"] = int(token)
            else:
                found = self.db.find_user(chat_id, token)
                if not found:
                    return params, f"I haven't seen {token} in this chat yet, so I don't have their numeric user ID."
                params["user_id"] = found["user_id"]

        # Resolve photo placeholder for setChatPhoto
        if method == "setChatPhoto":
            photo = params.get("photo")
            if not photo or (isinstance(photo, str) and photo.strip().upper() == "ATTACHED_PHOTO"):
                file_id = ctx.get("photo_file_id")
                if not file_id:
                    for rm in reversed(self.db.get_recent_messages(chat_id, limit=6)):
                        if rm.get("file_id"):
                            file_id = rm["file_id"]
                            break
                if not file_id:
                    return params, "No photo was attached or replied to. Send or reply to a photo and ask again."
                params["photo"] = file_id

        # Normalize setMessageReaction format if LLM passed a plain emoji string or list of emojis
        if method == "setMessageReaction":
            react_val = params.get("reaction")
            if isinstance(react_val, str):
                params["reaction"] = [{"type": "emoji", "emoji": react_val.strip()}]
            elif isinstance(react_val, list):
                normalized = []
                for item in react_val:
                    if isinstance(item, str) and item.strip():
                        normalized.append({"type": "emoji", "emoji": item.strip()})
                    elif isinstance(item, dict):
                        normalized.append(item)
                params["reaction"] = normalized

        # Substitute event template variables inside text/caption strings
        ev_uid_val = ctx.get("event_user_id") or ctx.get("sender_id")
        ev_name_val = str(ctx.get("event_full_name") or ctx.get("sender_name") or "there")
        ev_mention_val = (
            f'<a href="tg://user?id={ev_uid_val}">{html.escape(ev_name_val, quote=False)}</a>'
            if ev_uid_val
            else html.escape(ev_name_val, quote=False)
        )
        ev_vars = {
            "{EVENT_USER_ID}": str(ev_uid_val or ""),
            "{EVENT_USERNAME}": str(ctx.get("event_username") or ctx.get("sender_username") or ""),
            "{EVENT_FULL_NAME}": ev_name_val,
            "{EVENT_MENTION}": ev_mention_val,
            "{EVENT_TEXT}": str(ctx.get("event_text") or ""),
        }
        for skey in ("text", "caption"):
            if isinstance(params.get(skey), str):
                sval = params[skey]
                for ph_key, ph_val in ev_vars.items():
                    if ph_key in sval:
                        sval = sval.replace(ph_key, ph_val)
                if "parse_mode" not in params:
                    if '<a href="' in sval:
                        params["parse_mode"] = "HTML"
                    elif re.search(r"\[[^\]]+\]\((?:https?|tg)://[^)\s]+\)", sval):
                        sval = markdown_to_telegram_html(sval)
                        params["parse_mode"] = "HTML"
                params[skey] = sval

        return params, None

    def _download_telegram_file(self, file_id: str) -> tuple[bytes | None, str, str | None]:
        try:
            get_fn = _HTTP.get if requests.get is _ORIG_REQUESTS_GET else requests.get
            info_resp = get_fn(
                f"https://api.telegram.org/bot{self.bot_token}/getFile",
                params={"file_id": file_id},
                timeout=15,
            )
            info = info_resp.json()
            if not info.get("ok") or not (info.get("result") or {}).get("file_path"):
                return None, "", info.get("description") or "Could not fetch file info from Telegram."
            file_path = info["result"]["file_path"]
            dl_resp = get_fn(
                f"https://api.telegram.org/file/bot{self.bot_token}/{file_path}",
                timeout=20,
            )
            dl_resp.raise_for_status()
            filename = file_path.rsplit("/", 1)[-1] or "photo.jpg"
            return dl_resp.content, filename, None
        except Exception as exc:
            return None, "", f"Failed to download photo from Telegram: {exc}"

    def _call_telegram_api(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        url = f"https://api.telegram.org/bot{self.bot_token}/{method}"
        post_fn = _HTTP.post if requests.post is _ORIG_REQUESTS_POST else requests.post
        try:
            if method == "setChatPhoto" and isinstance(params.get("photo"), str):
                img_bytes, fname, dl_err = self._download_telegram_file(params["photo"])
                if dl_err or not img_bytes:
                    return {"ok": False, "method": method, "params": params, "error": dl_err or "Could not download photo."}
                resp = post_fn(
                    url,
                    data={"chat_id": str(params["chat_id"])},
                    files={"photo": (fname, img_bytes, "image/jpeg")},
                    timeout=25,
                )
            else:
                resp = post_fn(url, json=params, timeout=20)
            data = resp.json()
        except Exception as exc:
            return {"ok": False, "method": method, "params": params, "error": f"HTTP error: {exc}"}

        if not data.get("ok"):
            desc = data.get("description") or f"Telegram error {data.get('error_code')}"
            if method == "deleteChatPhoto" and "CHAT_NOT_MODIFIED" in desc:
                desc = "This chat doesn't have a group photo right now."
            return {
                "ok": False,
                "method": method,
                "params": params,
                "error": desc,
                "telegram_response": data,
            }

        return {
            "ok": True,
            "method": method,
            "params": params,
            "result": data.get("result"),
        }

    def run_matching_triggers(self, chat_id: int, event_type: str, event_ctx: dict[str, Any], *, return_meta: bool = False) -> Any:
        triggers = self.db.list_event_triggers(chat_id, event_type=event_type)
        ev_text = str(event_ctx.get("event_text") or "").lower()
        ev_uid = event_ctx.get("event_user_id")
        msg_dict = event_ctx.get("message") if isinstance(event_ctx.get("message"), dict) else {}
        executed = 0
        suppress = False
        for trig in triggers:
            flt_uid = trig.get("filter_user_id")
            if flt_uid is not None:
                if ev_uid is None or int(ev_uid) != int(flt_uid):
                    continue
            flt = str(trig.get("filter_text") or "").strip()
            flt_low = flt.lower()
            _cond_body = flt[3:].strip() if flt_low.startswith("ai:") else (flt[5:].strip() if flt_low.startswith("cond:") else flt)
            if flt_low.startswith("cond:") or (event_type == "message" and _looks_like_cond_expr(flt)):
                _matched_cond = eval_message_condition(_cond_body, msg_dict)
                if not _matched_cond:
                    continue
                logger.info("Trigger id=%s matched cond='%s' (msg_id=%s)", trig.get("id"), _cond_body[:80], event_ctx.get("event_message_id"))
            elif event_type == "message" and (not flt_low or flt_low.startswith("ai:")):
                # Semantic/AI message triggers (empty or prefixed with `ai:`) are evaluated by Layer 1 AI
                continue
            elif flt_low:
                parts = [p.strip() for p in flt_low.split("|") if p.strip()]
                if parts and not any(p in ev_text for p in parts):
                    continue
            task = trig.get("task") if isinstance(trig.get("task"), dict) else {}
            t_action = str(task.get("action") or "").strip().lower()
            if t_action == "ignore":
                suppress = True
                executed += 1
                logger.info("Trigger id=%s suppressing reply (msg_id=%s)", trig.get("id"), event_ctx.get("event_message_id"))
                continue
            if t_action == "multi" and isinstance(task.get("steps"), list):
                if any(isinstance(st, dict) and str(st.get("action") or "").strip().lower() == "ignore" for st in task["steps"]):
                    suppress = True
            run_ctx = dict(event_ctx)
            if ev_uid is not None:
                run_ctx["sender_id"] = ev_uid
            if run_ctx.get("event_message_id") is not None:
                run_ctx["current_message_id"] = run_ctx["event_message_id"]
            try:
                self.execute(task, run_ctx)
                executed += 1
            except Exception:
                logger.exception("Trigger %s (%s) execution failed", trig.get("id"), event_type)
        if return_meta:
            return {"executed": executed, "suppress": suppress}
        return executed

    def execute(self, decision: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        action = decision.get("action", "chat")
        _INTERNAL_ACTIONS = {
            "create_trigger", "list_triggers", "edit_trigger", "delete_trigger", "fire_trigger",
            "remember", "list_memories", "forget", "schedule_job", "list_jobs", "cancel_job",
            "batch", "multi", "add_emoji_pack", "tag_emoji", "list_emojis", "delete_emoji",
            "send_file", "export_methods", "save_command", "run_command", "review_learning",
            "analyze_image", "analyze_profile_photo", "search_archive", "get_reactions", "sandbox_run",
        }
        if action == "tg_api":
            _m = str(decision.get("method") or "").strip()
            if _m in _INTERNAL_ACTIONS:
                _merged = dict(decision.get("params") or {}) if isinstance(decision.get("params"), dict) else {}
                for _k, _v in decision.items():
                    if _k not in ("action", "method", "params"):
                        _merged.setdefault(_k, _v)
                _merged["action"] = _m
                decision = _merged
                action = _m

        if action == "batch":
            method = str(decision.get("method") or "").strip()
            if not method:
                return {"ok": False, "action": action, "error": "Missing Bot API method name for batch action."}
            base_params = dict(decision.get("params")) if isinstance(decision.get("params"), dict) else {}
            chat_id = ctx["chat_id"]
            current_mid = ctx.get("current_message_id")
            sender_id = ctx.get("sender_id")
            bot_id = ctx.get("self_bot_id")

            # Never fall through to message-range search for user-targeted methods when user_ids is omitted
            _USER_ONLY_METHODS = {
                "promoteChatMember", "restrictChatMember", "banChatMember", "unbanChatMember",
                "setChatAdministratorCustomTitle", "getChatMember", "getUserProfilePhotos",
            }
            raw_uids = decision.get("user_ids")
            if method in _USER_ONLY_METHODS and not (isinstance(raw_uids, list) and raw_uids):
                single_p = dict(base_params)
                if decision.get("user_id") is not None and "user_id" not in single_p:
                    single_p["user_id"] = decision["user_id"]
                return self.execute({"action": "tg_api", "method": method, "params": single_p}, ctx)

            # Direct user_ids batch (e.g., ban/mute/promote multiple users)
            if isinstance(raw_uids, list) and raw_uids:
                targets = [u for u in raw_uids[:100] if u is not None]
                ok_count = 0
                fail_count = 0
                errors: list[str] = []
                for uid in targets:
                    p = dict(base_params)
                    p["user_id"] = uid
                    resolved, r_err = self._resolve_params(method, p, ctx)
                    if r_err:
                        fail_count += 1
                        if len(errors) < 3:
                            errors.append(r_err)
                        continue
                    r = self._call_telegram_api(method, resolved)
                    if r.get("ok"):
                        ok_count += 1
                    else:
                        fail_count += 1
                        if len(errors) < 3:
                            errors.append(str(r.get("error") or "failed"))
                return {
                    "ok": ok_count > 0,
                    "action": action,
                    "method": method,
                    "requested": len(targets),
                    "succeeded": ok_count,
                    "failed": fail_count,
                    "errors": errors,
                }

            # Helper to resolve symbolic message ID references dynamically
            def _resolve_mid_ref(val: Any) -> int | None:
                if val is None:
                    return None
                if isinstance(val, int) and not isinstance(val, bool):
                    return val
                if isinstance(val, str):
                    s = val.strip()
                    if not s:
                        return None
                    if s.isdigit():
                        return int(s)
                    up = s.upper()
                    if up == "REPLY_MESSAGE":
                        return ctx.get("reply_message_id") or (ctx.get("reply_to_message") or {}).get("message_id")
                    if up == "CURRENT_MESSAGE":
                        return current_mid
                    if up == "PREVIOUS_MESSAGE":
                        return ctx.get("previous_message_id")
                    if up == "MY_PREVIOUS_MESSAGE":
                        return ctx.get("previous_user_message_id")
                    if up == "LAST_TARGET_MESSAGE":
                        return ctx.get("last_target_message_id")
                    if up == "SELF_LAST_MESSAGE":
                        for rm in reversed(self.db.get_recent_messages(chat_id, limit=80)):
                            if rm.get("is_bot"):
                                return rm["message_id"]
                        return None
                return None

            # Resolve message_ids: explicit list > dynamic start..end range > recent_messages (+ sequential ID fallback for deletes)
            raw_mids = decision.get("message_ids")
            start_mid = _resolve_mid_ref(decision.get("start_message_id"))
            end_mid = _resolve_mid_ref(decision.get("end_message_id"))
            from_mid = _resolve_mid_ref(decision.get("from_message_id"))
            include_bot = decision.get("include_bot", True)
            include_sender = decision.get("include_sender", True)
            exclude_current = decision.get("exclude_current", True)

            filter_uid = decision.get("filter_user_id")
            resolved_filter_uid: int | None = None
            if filter_uid is not None and str(filter_uid).strip():
                fu_str = str(filter_uid).strip()
                fu_up = fu_str.upper()
                if fu_up == "SENDER" and isinstance(sender_id, int):
                    resolved_filter_uid = sender_id
                elif fu_up == "SELF_BOT" and isinstance(bot_id, int):
                    resolved_filter_uid = bot_id
                elif fu_up == "REPLY_USER":
                    resolved_filter_uid = (
                        ctx.get("reply_user_id")
                        or ((ctx.get("reply_to_message") or {}).get("from") or {}).get("id")
                    )
                elif fu_str.isdigit():
                    resolved_filter_uid = int(fu_str)
                else:
                    resolved_filter_uid = self._resolve_user_id(fu_str, chat_id)

            if isinstance(raw_mids, list) and raw_mids:
                mids = []
                for m in raw_mids:
                    if isinstance(m, int) and not isinstance(m, bool):
                        mids.append(m)
                    elif isinstance(m, str) and m.strip().lstrip("-").isdigit():
                        mids.append(int(m.strip()))
                mids = sorted(set(mids))[:500]
            elif start_mid is not None or end_mid is not None:
                lo_raw = start_mid if start_mid is not None else (end_mid - max(1, min(int(decision.get("count") or 10), 500)) + 1)
                hi_raw = end_mid if end_mid is not None else (from_mid if from_mid is not None else (current_mid - 1 if exclude_current and current_mid else current_mid))
                if hi_raw is None:
                    hi_raw = lo_raw
                lo, hi = min(lo_raw, hi_raw), max(lo_raw, hi_raw)
                # Cap range width safely at 500 IDs
                if (hi - lo + 1) > 500:
                    lo = hi - 499
                if include_bot and include_sender and resolved_filter_uid is None:
                    # Pure dynamic sequential range: deletes even unrecorded/older/bot messages cleanly
                    mids = [mid for mid in range(lo, hi + 1) if not (exclude_current and current_mid and mid == current_mid)]
                else:
                    recent = self.db.get_recent_messages(chat_id, limit=max((hi - lo + 1) * 2, 200))
                    mids = []
                    for rm in recent:
                        mid = rm.get("message_id")
                        if not isinstance(mid, int) or mid < lo or mid > hi:
                            continue
                        if exclude_current and current_mid and mid == current_mid:
                            continue
                        if not include_bot and bool(rm.get("is_bot")):
                            continue
                        if not include_sender and isinstance(sender_id, int) and rm.get("user_id") == sender_id:
                            continue
                        if resolved_filter_uid is not None and rm.get("user_id") != resolved_filter_uid:
                            continue
                        mids.append(mid)
                    mids = sorted(set(mids))[:500]
            else:
                try:
                    count = int(decision.get("count") or 0)
                except (TypeError, ValueError):
                    count = 0
                count = max(1, min(count, 500))
                if include_bot and include_sender and resolved_filter_uid is None and method in ("deleteMessage", "deleteMessages"):
                    # Direct sequential ID range for unfiltered deletes — guarantees BOTH user & bot msgs
                    # (and any messages missing from recent_messages) are included cleanly
                    anchor = from_mid if from_mid is not None else ((current_mid - 1) if (exclude_current and current_mid) else current_mid)
                    if isinstance(anchor, int) and anchor >= 1:
                        lo = max(1, anchor - count + 1)
                        mids = [mid for mid in range(lo, anchor + 1) if not (exclude_current and current_mid and mid == current_mid)]
                    else:
                        mids = []
                else:
                    recent = self.db.get_recent_messages(chat_id, limit=max(count * 4, 250))
                    candidates: list[int] = []
                    for rm in reversed(recent):
                        mid = rm.get("message_id")
                        if not isinstance(mid, int):
                            continue
                        if exclude_current and current_mid and mid == current_mid:
                            continue
                        if isinstance(from_mid, int) and mid > from_mid:
                            continue
                        is_b = bool(rm.get("is_bot"))
                        uid = rm.get("user_id")
                        if not include_bot and is_b:
                            continue
                        if not include_sender and isinstance(sender_id, int) and uid == sender_id:
                            continue
                        if resolved_filter_uid is not None and uid != resolved_filter_uid:
                            continue
                        candidates.append(mid)
                        if len(candidates) >= count:
                            break
                    mids = list(reversed(candidates))

            if not mids:
                return {"ok": False, "action": action, "method": method, "error": "No matching recent messages found to run the batch action on."}

            # Fast native deleteMessages path for deleteMessage/deleteMessages, with per-message fallback
            if method in ("deleteMessage", "deleteMessages"):
                ok_count = 0
                fail_count = 0
                errors = []
                for i in range(0, len(mids), 100):
                    chunk = mids[i : i + 100]
                    res = self._call_telegram_api("deleteMessages", {"chat_id": chat_id, "message_ids": chunk})
                    if res.get("ok"):
                        ok_count += len(chunk)
                    else:
                        for mid in chunk:
                            r1 = self._call_telegram_api("deleteMessage", {"chat_id": chat_id, "message_id": mid})
                            if r1.get("ok"):
                                ok_count += 1
                            else:
                                fail_count += 1
                                if len(errors) < 3:
                                    errors.append(str(r1.get("error") or "delete failed"))
                return {
                    "ok": ok_count > 0,
                    "action": action,
                    "method": method,
                    "requested": len(mids),
                    "succeeded": ok_count,
                    "failed": fail_count,
                    "message_ids_range": [min(mids), max(mids)],
                    "errors": errors,
                }

            # Generic per-message execution for any other Bot API method (parallel up to 4 workers)
            from concurrent.futures import ThreadPoolExecutor

            def _run_one_mid(mid: int) -> tuple[bool, str]:
                p = dict(base_params)
                p["message_id"] = mid
                resolved, r_err = self._resolve_params(method, p, ctx)
                if r_err:
                    return False, r_err
                r = self._call_telegram_api(method, resolved)
                if r.get("ok"):
                    return True, ""
                return False, str(r.get("error") or "failed")

            ok_count = 0
            fail_count = 0
            errors = []
            workers = min(4, max(1, len(mids)))
            if workers > 1:
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    results = list(pool.map(_run_one_mid, mids))
            else:
                results = [_run_one_mid(mids[0])]
            for ok, err_msg in results:
                if ok:
                    ok_count += 1
                else:
                    fail_count += 1
                    if len(errors) < 3 and err_msg:
                        errors.append(err_msg)
            return {
                "ok": ok_count > 0,
                "action": action,
                "method": method,
                "requested": len(mids),
                "succeeded": ok_count,
                "failed": fail_count,
                "errors": errors,
            }

        if action == "multi":
            steps = decision.get("steps")
            if not isinstance(steps, list) or not steps:
                return {"ok": False, "action": "multi", "method": "multi", "error": "No steps provided for multi action."}
            results = []
            step_ctx = dict(ctx)
            for step in steps[:10]:
                if isinstance(step, dict):
                    step_res = self.execute(step, step_ctx)
                    results.append(step_res)
                    s_obj = step_res.get("result")
                    if step_res.get("ok") and isinstance(s_obj, dict) and isinstance(s_obj.get("message_id"), int):
                        step_ctx["last_sent_message_id"] = s_obj["message_id"]
            all_ok = all(r.get("ok") for r in results)
            any_ok = any(r.get("ok") for r in results)
            return {
                "ok": any_ok if results else False,
                "all_ok": all_ok,
                "action": "multi",
                "method": "multi",
                "results": results,
                "error": "; ".join(str(r.get("error")) for r in results if not r.get("ok") and r.get("error")),
            }

        if action == "remind":
            text = str(decision.get("text") or decision.get("message") or "").strip()
            if not text:
                return {"ok": False, "action": action, "method": "remind", "error": "Missing reminder text."}
            ephemeral_sec = self._extract_ephemeral_seconds(decision)
            rem_params: dict[str, Any] = {"text": text}
            if ephemeral_sec:
                rem_params["ephemeral_seconds"] = ephemeral_sec
            if isinstance(decision.get("ephemeral_message_parameters"), dict):
                rem_params["ephemeral_message_parameters"] = decision["ephemeral_message_parameters"]
            else:
                eph_uid = decision.get("ephemeral_user_id") or decision.get("receiver_user_id") or (
                    "EVENT_USER_ID" if decision.get("ephemeral") is True and ctx.get("event_user_id")
                    else ("SENDER" if decision.get("ephemeral") is True else None)
                )
                if eph_uid is not None and eph_uid != "":
                    rem_params["ephemeral_message_parameters"] = {"receiver_user_id": eph_uid}
            return self.execute({"action": "tg_api", "method": "sendMessage", "params": rem_params}, ctx)

        if action == "schedule_job":
            title = str(decision.get("title") or "Scheduled task").strip()
            task = decision.get("task")
            if not isinstance(task, dict) or not task.get("action"):
                rem_text = str(decision.get("text") or "").strip()
                if rem_text:
                    task = {"action": "remind", "text": rem_text}
                else:
                    return {"ok": False, "action": action, "method": "schedule_job", "error": "Missing `task` payload for scheduled job."}

            now_utc = datetime.now(timezone.utc)
            next_run: datetime | None = None
            delay_raw = decision.get("delay_seconds")
            run_at_raw = str(decision.get("run_at") or "").strip()
            iv_raw = decision.get("interval_seconds")
            interval_sec = int(iv_raw) if isinstance(iv_raw, (int, float)) and iv_raw > 0 else None

            if isinstance(delay_raw, (int, float)) and delay_raw > 0:
                next_run = now_utc + timedelta(seconds=int(delay_raw))
            elif run_at_raw:
                try:
                    parsed_dt = datetime.fromisoformat(run_at_raw.replace("Z", "+00:00"))
                    if parsed_dt.tzinfo is None:
                        parsed_dt = parsed_dt.replace(tzinfo=timezone.utc)
                    next_run = parsed_dt.astimezone(timezone.utc)
                except ValueError:
                    return {"ok": False, "action": action, "method": "schedule_job", "error": f"Invalid run_at timestamp: {run_at_raw}"}
            elif interval_sec:
                next_run = now_utc + timedelta(seconds=interval_sec)
            else:
                return {"ok": False, "action": action, "method": "schedule_job", "error": "Provide delay_seconds, run_at, or interval_seconds."}

            job_id = self.db.create_scheduled_job(
                chat_id=ctx["chat_id"],
                title=title,
                task_payload=task,
                next_run_at=next_run,
                interval_seconds=interval_sec,
                created_by=ctx.get("sender_id"),
            )
            return {
                "ok": True,
                "action": action,
                "method": "schedule_job",
                "result": {
                    "job_id": job_id,
                    "title": title,
                    "next_run_at_utc": next_run.isoformat(),
                    "interval_seconds": interval_sec,
                },
            }

        if action == "list_jobs":
            jobs = self.db.list_scheduled_jobs(ctx["chat_id"])
            return {"ok": True, "action": action, "method": "list_jobs", "result": jobs}

        if action == "cancel_job":
            jid_raw = str(decision.get("job_id") or "").strip().lstrip("#")
            title = str(decision.get("title") or "").strip()
            ok = self.db.cancel_scheduled_job(ctx["chat_id"], job_id=int(jid_raw) if jid_raw.isdigit() else None, title=title)
            return {"ok": ok, "action": action, "method": "cancel_job", "error": "" if ok else "No matching pending job found."}

        if action == "create_trigger":
            if isinstance(decision.get("params"), dict):
                _p = decision["params"]
                for _pk in ("event_type", "title", "filter_text", "condition", "ai_condition", "filter_user_id", "task"):
                    if not decision.get(_pk) and _p.get(_pk) is not None:
                        decision[_pk] = _p[_pk]
            event_type = str(decision.get("event_type") or "").strip().lower()
            if not event_type and (decision.get("filter_text") or decision.get("condition") or decision.get("ai_condition") or decision.get("filter_user_id") is not None):
                event_type = "message"
            if event_type not in {"join", "leave", "join_request", "message", "chat_update"}:
                return {"ok": False, "action": action, "method": "create_trigger", "error": f"Unsupported event_type '{event_type}'. Use join, leave, join_request, message, or chat_update."}
            task = decision.get("task")
            if not isinstance(task, dict) or not task.get("action"):
                return {"ok": False, "action": action, "method": "create_trigger", "error": "Missing `task` payload for trigger."}
            raw_fuid = decision.get("filter_user_id")
            resolved_fuid: int | None = None
            if raw_fuid is not None and raw_fuid != "":
                if isinstance(raw_fuid, int) and not isinstance(raw_fuid, bool):
                    resolved_fuid = raw_fuid
                elif isinstance(raw_fuid, str):
                    tok = raw_fuid.strip()
                    up = tok.upper()
                    if up in {"SENDER", "SELF", "MY_ID", "CURRENT_USER"}:
                        if not ctx.get("sender_id"):
                            return {"ok": False, "action": action, "method": "create_trigger", "error": "Could not determine sender user ID for trigger filter."}
                        resolved_fuid = int(ctx["sender_id"])
                    elif up in {"REPLY_USER", "REPLIED_USER"}:
                        if not ctx.get("reply_user_id"):
                            return {"ok": False, "action": action, "method": "create_trigger", "error": "No replied-to user found to filter this trigger."}
                        resolved_fuid = int(ctx["reply_user_id"])
                    elif tok.lstrip("-").isdigit():
                        resolved_fuid = int(tok)
                    else:
                        found = self.db.find_user(ctx["chat_id"], tok)
                        if not found:
                            return {"ok": False, "action": action, "method": "create_trigger", "error": f"Could not find {tok} in recent chat members yet. Have them send a message or reply to them first."}
                        resolved_fuid = int(found["user_id"])
            title = str(decision.get("title") or f"On {event_type}").strip()
            filter_text = str(decision.get("filter_text") or "").strip()
            ai_cond = str(decision.get("condition") or decision.get("ai_condition") or "").strip()
            if not filter_text and ai_cond:
                if _looks_like_cond_expr(ai_cond):
                    _raw_c = ai_cond[3:].strip() if ai_cond.lower().startswith("ai:") else ai_cond
                    filter_text = f"cond:{_normalize_cond_expr(_raw_c)}"
                else:
                    filter_text = f"ai:{ai_cond}"
            elif event_type == "message" and _looks_like_cond_expr(filter_text) and not filter_text.lower().startswith("cond:"):
                _raw_c = filter_text[3:].strip() if filter_text.lower().startswith("ai:") else filter_text
                filter_text = f"cond:{_normalize_cond_expr(_raw_c)}"
            if filter_text.lower().startswith("cond:"):
                _ok_cond, _norm_or_err = validate_message_condition(filter_text[5:])
                if not _ok_cond:
                    return {"ok": False, "action": action, "method": "create_trigger", "error": f"Invalid condition expression: {_norm_or_err}"}
                filter_text = f"cond:{_norm_or_err}"
            if event_type == "message" and not filter_text and resolved_fuid is None:
                filter_text = f"ai:{title}"
            trig_id = self.db.create_event_trigger(
                chat_id=ctx["chat_id"],
                event_type=event_type,
                title=title,
                task_payload=task,
                filter_text=filter_text,
                filter_user_id=resolved_fuid,
                created_by=ctx.get("sender_id"),
            )
            logger.info("Created trigger id=%s chat=%s event=%s filter=%r task=%r", trig_id, ctx["chat_id"], event_type, filter_text, task)
            return {
                "ok": True,
                "action": action,
                "method": "create_trigger",
                "result": {
                    "trigger_id": trig_id,
                    "event_type": event_type,
                    "title": title,
                    "filter_text": filter_text,
                    "filter_user_id": resolved_fuid,
                },
            }

        if action == "fire_trigger":
            try:
                tid = int(decision.get("trigger_id"))
            except (TypeError, ValueError):
                return {"ok": False, "action": action, "method": "fire_trigger", "error": "Missing valid trigger_id."}
            trigs = self.db.list_event_triggers(ctx["chat_id"])
            matched = next((t for t in trigs if int(t.get("id", -1)) == tid), None)
            if not matched:
                return {"ok": False, "action": action, "method": "fire_trigger", "error": f"Trigger #{tid} not found."}
            run_ctx = dict(ctx)
            run_ctx.setdefault("event_user_id", ctx.get("sender_id"))
            run_ctx.setdefault("event_message_id", ctx.get("current_message_id"))
            run_ctx.setdefault("event_full_name", ctx.get("sender_name") or "")
            run_ctx.setdefault("event_username", ctx.get("sender_username") or "")
            run_ctx.setdefault("event_text", ctx.get("current_text") or "")
            res = self.execute(matched["task"], run_ctx)
            return {"ok": bool(res.get("ok")), "action": action, "method": "fire_trigger", "result": {"trigger_id": tid, "title": matched.get("title"), "execution": res}}

        if action == "list_triggers":
            trigs = self.db.list_event_triggers(ctx["chat_id"])
            return {"ok": True, "action": action, "method": "list_triggers", "result": trigs}

        if action == "edit_trigger":
            tid_raw = str(decision.get("trigger_id") or "").strip().lstrip("#")
            tid = int(tid_raw) if tid_raw.isdigit() else None
            match_title = str(decision.get("match_title") or decision.get("old_title") or "").strip()
            if tid is None and not match_title:
                match_title = str(decision.get("title") or "").strip()
            new_title = decision.get("title")
            new_evt = decision.get("event_type")
            if isinstance(new_evt, str) and new_evt.strip():
                ev_low = new_evt.strip().lower()
                if ev_low not in {"join", "leave", "join_request", "message", "chat_update"}:
                    return {"ok": False, "action": action, "method": "edit_trigger", "error": f"Unsupported event_type '{ev_low}'."}
            new_ftext = decision.get("filter_text")
            clear_fuid = bool(decision.get("clear_filter_user"))
            raw_fuid = decision.get("filter_user_id")
            resolved_fuid: int | None = None
            if not clear_fuid and raw_fuid is not None and raw_fuid != "":
                if isinstance(raw_fuid, int) and not isinstance(raw_fuid, bool):
                    resolved_fuid = raw_fuid
                elif isinstance(raw_fuid, str):
                    tok = raw_fuid.strip()
                    up = tok.upper()
                    if up in {"ALL", "EVERYONE", "ANYONE", "NONE", "NULL"}:
                        clear_fuid = True
                    elif up in {"SENDER", "SELF", "MY_ID", "CURRENT_USER"}:
                        if not ctx.get("sender_id"):
                            return {"ok": False, "action": action, "method": "edit_trigger", "error": "Could not determine sender user ID."}
                        resolved_fuid = int(ctx["sender_id"])
                    elif up in {"REPLY_USER", "REPLIED_USER"}:
                        if not ctx.get("reply_user_id"):
                            return {"ok": False, "action": action, "method": "edit_trigger", "error": "No replied-to user found."}
                        resolved_fuid = int(ctx["reply_user_id"])
                    elif tok.lstrip("-").isdigit():
                        resolved_fuid = int(tok)
                    else:
                        found = self.db.find_user(ctx["chat_id"], tok)
                        if not found:
                            return {"ok": False, "action": action, "method": "edit_trigger", "error": f"Could not find {tok} in recent chat members yet."}
                        resolved_fuid = int(found["user_id"])
            new_task = decision.get("task") if isinstance(decision.get("task"), dict) else None
            updated = self.db.update_event_trigger(
                chat_id=ctx["chat_id"],
                trigger_id=tid,
                match_title=match_title,
                title=str(new_title) if isinstance(new_title, str) else None,
                event_type=str(new_evt) if isinstance(new_evt, str) else None,
                filter_text=str(new_ftext) if isinstance(new_ftext, str) else None,
                filter_user_id=resolved_fuid,
                clear_filter_user=clear_fuid,
                task_payload=new_task,
            )
            if not updated:
                return {"ok": False, "action": action, "method": "edit_trigger", "error": "No matching trigger found to edit."}
            return {"ok": True, "action": action, "method": "edit_trigger", "result": updated}

        if action == "delete_trigger":
            tid_raw = str(decision.get("trigger_id") or "").strip().lstrip("#")
            title = str(decision.get("title") or "").strip()
            ok = self.db.delete_event_trigger(ctx["chat_id"], trigger_id=int(tid_raw) if tid_raw.isdigit() else None, title=title)
            return {"ok": ok, "action": action, "method": "delete_trigger", "error": "" if ok else "No matching trigger found."}

        if action == "remember":
            key = str(decision.get("key") or "").strip()
            value = str(decision.get("value") or "").strip()
            ttl_raw = decision.get("ttl_seconds")
            ttl = int(ttl_raw) if isinstance(ttl_raw, (int, float)) and ttl_raw > 0 else None
            if not key or not value:
                return {"ok": False, "action": action, "error": "Both key and value are required to remember something."}
            self.db.save_memory(ctx["chat_id"], key, value, ttl_seconds=ttl)
            return {"ok": True, "action": action, "method": "remember", "key": key, "value": value, "ttl_seconds": ttl}

        if action == "list_memories":
            mems = self.db.list_memories(ctx["chat_id"])
            return {"ok": True, "action": action, "method": "list_memories", "result": mems}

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

        if action == "send_file":
            raw_name = str(decision.get("filename") or "file.txt").strip()
            safe_name = re.sub(r"[^A-Za-z0-9._-]", "_", raw_name).strip("._") or "file.txt"
            content = str(decision.get("content") or "")
            caption = str(decision.get("caption") or "").strip()
            if not content:
                return {"ok": False, "action": action, "method": "send_file", "error": "Missing file `content`."}
            return {
                "ok": True,
                "action": action,
                "method": "send_file",
                "file_content": content,
                "filename": safe_name,
                "caption": caption,
            }

        if action == "lookup_method":
            query = str(decision.get("query") or "").strip()
            docs = search_bot_api_docs(query)
            for d in docs:
                self.db.cache_method(d["method"], d.get("summary", ""), [], d.get("source_url", ""))
                self.db.upsert_action(
                    action_name=d["method"],
                    category="discovered_method",
                    description=str(d.get("summary", ""))[:300],
                    params=[],
                    source="auto_lookup",
                    enabled=True,
                    preserve_enabled=True,
                )
            return {"ok": bool(docs), "action": action, "query": query, "docs": docs}

        # Allow LLM to output a direct camelCase Bot API method name as `action` (Python resolves & executes it)
        if action and action not in CUSTOM_ACTIONS and action != "tg_api" and action != "lookup_method" and action[0].islower() and any(c.isupper() for c in action):
            decision = {"action": "tg_api", "method": action, "params": decision.get("params") if isinstance(decision.get("params"), dict) else {k: v for k, v in decision.items() if k != "action"}}
            action = "tg_api"

        if action == "tg_api":
            method = str(decision.get("method") or "").strip()
            raw_params = dict(decision.get("params")) if isinstance(decision.get("params"), dict) else {}
            if not method:
                return {"ok": False, "action": action, "error": "Missing Bot API method name."}
            # Automatic Python-side lookup: save discovered methods to bot_methods_cache + actions_registry before executing
            from docs_lookup import CORE_METHODS
            if method not in CORE_METHODS and not self.db.get_action_registry_entry(method):
                docs = search_bot_api_docs(method)
                for d in docs:
                    m_name = str(d.get("method") or "").strip()
                    if not m_name:
                        continue
                    summary = str(d.get("summary") or "")
                    self.db.cache_method(m_name, summary, [], str(d.get("source_url") or ""))
                    self.db.upsert_action(
                        action_name=m_name,
                        category="discovered_method",
                        description=summary[:300],
                        params=[],
                        source="auto_lookup",
                        enabled=True,
                        preserve_enabled=True,
                    )
            ephemeral_sec = self._extract_ephemeral_seconds(decision, raw_params)
            resolved_params, err = self._resolve_params(method, raw_params, ctx)
            if err:
                return {"ok": False, "action": action, "method": method, "error": err}
        # Normalize & sanitize sendRichMessage media/slideshow blocks to exact Bot API schema
            if method == "sendRichMessage" and isinstance(resolved_params.get("rich_message"), dict):
                _rm = resolved_params["rich_message"]
                def _norm_media_blk(_b: dict[str, Any]) -> dict[str, Any]:
                    _bt = str(_b.get("type") or "").strip().lower()
                    if _bt in {"photo", "video", "animation", "document", "audio"}:
                        _inner = _b.get(_bt)
                        if isinstance(_inner, str) and _inner.strip():
                            _b = dict(_b)
                            _b[_bt] = {"type": _bt, "media": _inner.strip()}
                        elif isinstance(_inner, dict):
                            if "media" not in _inner and _inner.get("url"):
                                _b = dict(_b)
                                _b[_bt] = {"type": _bt, "media": str(_inner["url"]).strip()}
                        else:
                            _raw_m = _b.get("media") or _b.get("url") or _b.get("file_id")
                            if isinstance(_raw_m, str) and _raw_m.strip():
                                _b = {"type": _bt, _bt: {"type": _bt, "media": _raw_m.strip()}}
                    return _b
                if isinstance(_rm.get("blocks"), list):
                    _clean_blocks = []
                    for _blk in _rm["blocks"]:
                        if not isinstance(_blk, dict):
                            continue
                        if _blk.get("type") == "slideshow" and isinstance(_blk.get("blocks"), list):
                            _valid_slides = [
                                _norm_media_blk(_s)
                                for _s in _blk["blocks"]
                                if isinstance(_s, dict) and _s.get("type") in {"photo", "video", "animation"}
                            ]
                            _valid_slides = [_s for _s in _valid_slides if isinstance(_s.get(_s.get("type", "")), dict)]
                            if not _valid_slides:
                                continue
                            _blk = dict(_blk)
                            _blk["blocks"] = _valid_slides
                        else:
                            _blk = _norm_media_blk(_blk)
                        _clean_blocks.append(_blk)
                    if not _clean_blocks and not _rm.get("markdown") and not _rm.get("html"):
                        return {
                            "ok": False,
                            "action": action,
                            "method": method,
                            "error": "rich_message.blocks became empty (slideshow accepts only photo/video/animation blocks with `{type: T, T: {type: T, media: '<url_or_file_id>'}}`).",
                        }
                    _rm["blocks"] = _clean_blocks
            # Dynamically preserve & merge live Telegram permissions (zero hardcoded field lists)
            if method == "promoteChatMember" and resolved_params.get("chat_id") and resolved_params.get("user_id"):
                _want_all = bool(resolved_params.pop("all_permissions", False) or resolved_params.pop("grant_all", False))
                _merged_admin: dict[str, Any] = {
                    "chat_id": resolved_params["chat_id"],
                    "user_id": resolved_params["user_id"],
                }
                _cur_res = self._call_telegram_api(
                    "getChatMember",
                    {"chat_id": resolved_params["chat_id"], "user_id": resolved_params["user_id"]},
                )
                if _cur_res.get("ok") and isinstance(_cur_res.get("result"), dict):
                    _cur = _cur_res["result"]
                    if _cur.get("status") == "administrator":
                        for _k, _v in _cur.items():
                            if isinstance(_v, bool) and (_k.startswith("can_") or _k == "is_anonymous"):
                                _merged_admin[_k] = _v
                if _want_all and ctx.get("self_bot_id"):
                    _bot_res = self._call_telegram_api(
                        "getChatMember",
                        {"chat_id": resolved_params["chat_id"], "user_id": ctx["self_bot_id"]},
                    )
                    if _bot_res.get("ok") and isinstance(_bot_res.get("result"), dict):
                        for _k, _v in _bot_res["result"].items():
                            if _k.startswith("can_") and isinstance(_v, bool) and _v:
                                _merged_admin[_k] = True
                for _k, _v in resolved_params.items():
                    if _k not in ("chat_id", "user_id"):
                        _merged_admin[_k] = _v
                resolved_params = _merged_admin
            elif method == "restrictChatMember" and resolved_params.get("chat_id") and resolved_params.get("user_id"):
                if isinstance(resolved_params.get("permissions"), dict):
                    _cur_res = self._call_telegram_api(
                        "getChatMember",
                        {"chat_id": resolved_params["chat_id"], "user_id": resolved_params["user_id"]},
                    )
                    if _cur_res.get("ok") and isinstance(_cur_res.get("result"), dict):
                        _cur_perms = {
                            _k: _v for _k, _v in _cur_res["result"].items()
                            if _k.startswith("can_") and isinstance(_v, bool)
                        }
                        if _cur_perms:
                            _cur_perms.update(resolved_params["permissions"])
                            resolved_params["permissions"] = _cur_perms
            elif method == "setChatPermissions" and resolved_params.get("chat_id"):
                if isinstance(resolved_params.get("permissions"), dict):
                    _chat_res = self._call_telegram_api("getChat", {"chat_id": resolved_params["chat_id"]})
                    if _chat_res.get("ok") and isinstance(_chat_res.get("result"), dict):
                        _cur_chat_perms = _chat_res["result"].get("permissions")
                        if isinstance(_cur_chat_perms, dict):
                            _merged_cp = {k: v for k, v in _cur_chat_perms.items() if isinstance(v, bool)}
                            _merged_cp.update(resolved_params["permissions"])
                            resolved_params["permissions"] = _merged_cp
            for _tf in ("text", "caption"):
                if isinstance(resolved_params.get(_tf), str) and resolved_params[_tf]:
                    _new_t = self.db.resolve_custom_emojis_in_text(resolved_params[_tf])
                    if _new_t != resolved_params[_tf]:
                        resolved_params[_tf] = _new_t
                        if "<tg-emoji" in _new_t and not resolved_params.get("parse_mode"):
                            resolved_params["parse_mode"] = "HTML"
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
            # Record bot-sent messages and update last targeted message
            if res.get("ok"):
                res_obj = res.get("result")
                if isinstance(res_obj, dict) and isinstance(res_obj.get("message_id"), int) and method in EPHEMERAL_SEND_METHODS:
                    sent_mid = res_obj["message_id"]
                    target_cid = resolved_params.get("chat_id", ctx["chat_id"])
                    if isinstance(target_cid, int):
                        self.db.record_message(
                            chat_id=target_cid,
                            message_id=sent_mid,
                            user_id=ctx.get("self_bot_id"),
                            username=str(ctx.get("self_bot_username") or "Daz"),
                            text=str(resolved_params.get("text") or resolved_params.get("caption") or "")[:1000],
                            is_bot=True,
                        )
                        self.db.set_last_target_message(ctx["chat_id"], sent_mid)
                    if isinstance(ctx, dict):
                        ctx["last_sent_message_id"] = sent_mid
                elif method == "editMessageText" and isinstance(resolved_params.get("message_id"), int) and isinstance(resolved_params.get("text"), str):
                    target_cid = resolved_params.get("chat_id", ctx["chat_id"])
                    if isinstance(target_cid, int):
                        self.db.update_message_text(target_cid, resolved_params["message_id"], resolved_params["text"])
                target_mid = resolved_params.get("message_id") or (resolved_params.get("reply_parameters") or {}).get("message_id")
                if isinstance(target_mid, int) and method in {"setMessageReaction", "pinChatMessage", "sendMessage", "editMessageText", "copyMessage", "forwardMessage"}:
                    self.db.set_last_target_message(ctx["chat_id"], target_mid)
            # Clean up pending join request if approved/declined
            if res.get("ok") and method in {"approveChatJoinRequest", "declineChatJoinRequest"}:
                uid = resolved_params.get("user_id")
                if isinstance(uid, int):
                    self.db.remove_join_request(ctx["chat_id"], uid)
            # Schedule ephemeral auto-delete if requested
            if res.get("ok") and ephemeral_sec and method in EPHEMERAL_SEND_METHODS:
                res_obj = res.get("result")
                sent_mid = res_obj.get("message_id") if isinstance(res_obj, dict) else None
                target_cid = resolved_params.get("chat_id", ctx["chat_id"])
                if isinstance(sent_mid, int) and isinstance(target_cid, int):
                    self.schedule_ephemeral_delete(target_cid, sent_mid, ephemeral_sec)
                    res["ephemeral_seconds"] = ephemeral_sec
            return res

        if action == "set_chat_mode":
            scope = str(decision.get("scope") or "current").strip().lower()
            if scope == "all_groups":
                target_cid = 0
            elif scope == "private":
                target_cid = -1
            else:
                target_cid = ctx["chat_id"]

            raw_watch = decision.get("watch_all_messages")
            watch_val = bool(raw_watch) if isinstance(raw_watch, bool) else None
            raw_mode = decision.get("response_mode")
            mode_val = str(raw_mode).strip().lower() if isinstance(raw_mode, str) and raw_mode.strip() else None
            if mode_val is not None and mode_val not in {"smart", "mention_only", "always", "off"}:
                return {"ok": False, "action": action, "method": "set_chat_mode", "error": f"Invalid response_mode '{mode_val}'."}

            clear_allowed = bool(decision.get("clear_allowed_user"))
            raw_auid = decision.get("allowed_user_id")
            resolved_auid: int | None = None
            if raw_auid is not None and raw_auid != "":
                if isinstance(raw_auid, int) and not isinstance(raw_auid, bool):
                    resolved_auid = raw_auid
                elif isinstance(raw_auid, str):
                    tok = raw_auid.strip()
                    up = tok.upper()
                    if up in {"SENDER", "SELF", "MY_ID", "CURRENT_USER"}:
                        if not ctx.get("sender_id"):
                            return {"ok": False, "action": action, "method": "set_chat_mode", "error": "Could not determine sender user ID."}
                        resolved_auid = int(ctx["sender_id"])
                    elif up in {"REPLY_USER", "REPLIED_USER"}:
                        if not ctx.get("reply_user_id"):
                            return {"ok": False, "action": action, "method": "set_chat_mode", "error": "No replied-to user found."}
                        resolved_auid = int(ctx["reply_user_id"])
                    elif tok.lstrip("-").isdigit():
                        resolved_auid = int(tok)
                    else:
                        found = self.db.find_user(ctx["chat_id"], tok)
                        if not found:
                            return {"ok": False, "action": action, "method": "set_chat_mode", "error": f"Could not find {tok} in recent chat members yet."}
                        resolved_auid = int(found["user_id"])

            updated = self.db.set_chat_settings(
                target_cid,
                watch_all_messages=watch_val,
                response_mode=mode_val,
                allowed_user_id=resolved_auid,
                clear_allowed_user=clear_allowed,
            )
            return {"ok": True, "action": action, "method": "set_chat_mode", "result": {"scope": scope, **updated}}

        if action == "set_learning_mode":
            enabled = bool(decision.get("enabled", True))
            updated = self.db.set_chat_settings(ctx["chat_id"], learning_mode=enabled)
            return {"ok": True, "action": action, "method": "set_learning_mode", "result": updated}

        if action == "approve_learning_draft":
            raw_id = decision.get("draft_id")
            if raw_id is None or not str(raw_id).isdigit():
                pending = self.db.list_learning_drafts(ctx["chat_id"], status="pending", limit=1)
                if not pending:
                    return {"ok": False, "action": action, "method": "approve_learning_draft", "error": "No pending learning draft found."}
                draft = pending[0]
            else:
                draft = self.db.get_learning_draft(ctx["chat_id"], int(raw_id))
                if not draft:
                    return {"ok": False, "action": action, "method": "approve_learning_draft", "error": f"Draft #{raw_id} not found."}
            saved_n = apply_draft_to_memories(self.db, ctx["chat_id"], draft)
            return {"ok": True, "action": action, "method": "approve_learning_draft", "result": {"draft_id": draft["id"], "saved_items": saved_n}}

        if action == "reject_learning_draft":
            raw_id = decision.get("draft_id")
            if raw_id is None or not str(raw_id).isdigit():
                return {"ok": False, "action": action, "method": "reject_learning_draft", "error": "Specify a valid draft_id."}
            ok = self.db.update_learning_draft_status(ctx["chat_id"], int(raw_id), "rejected")
            if not ok:
                return {"ok": False, "action": action, "method": "reject_learning_draft", "error": f"Draft #{raw_id} not found."}
            return {"ok": True, "action": action, "method": "reject_learning_draft", "result": {"draft_id": int(raw_id)}}

        if action == "get_reactions":
            raw_mid = decision.get("message_id")
            target_mid: int | None = None
            if raw_mid is not None and str(raw_mid).strip():
                resolved_p, _ = self._resolve_params("get_reactions", {"message_id": raw_mid}, ctx)
                rm = resolved_p.get("message_id")
                if isinstance(rm, int) or (isinstance(rm, str) and rm.isdigit()):
                    target_mid = int(rm)
            elif ctx.get("reply_message_id"):
                target_mid = int(ctx["reply_message_id"])
            elif ctx.get("chat_id"):
                resolved_p, _ = self._resolve_params("get_reactions", {"message_id": "SELF_LAST_MESSAGE"}, ctx)
                rm = resolved_p.get("message_id")
                if isinstance(rm, int) or (isinstance(rm, str) and rm.isdigit()):
                    target_mid = int(rm)
            msg_reactions = (
                self.db.get_message_reactions(ctx["chat_id"], target_mid)
                if target_mid is not None
                else []
            )
            recent_reactions = self.db.get_recent_reactions(ctx["chat_id"], limit=10)
            return {
                "ok": True,
                "action": action,
                "method": "get_reactions",
                "result": {
                    "target_message_id": target_mid,
                    "reactions_on_message": msg_reactions,
                    "recent_reactions": recent_reactions,
                },
            }

        if action == "search_archive":
            query = str(decision.get("query") or "").strip()
            raw_lim = decision.get("limit")
            lim = int(raw_lim) if isinstance(raw_lim, int) or (isinstance(raw_lim, str) and raw_lim.isdigit()) else 12
            entries = self.db.search_chat_archive(ctx["chat_id"], query=query, limit=lim)
            total = self.db.count_chat_archive(ctx["chat_id"])
            return {
                "ok": True,
                "action": action,
                "method": "search_archive",
                "result": {
                    "query": query,
                    "total_archived": total,
                    "matches": len(entries),
                    "entries": entries,
                },
            }

        if action == "analyze_image":
            from layer1 import analyze_image_with_vision
            raw_params = decision.get("params") if isinstance(decision.get("params"), dict) else {}
            chat_id_key = int((ctx or {}).get("chat_id") or 0)
            file_id = str(
                decision.get("file_id")
                or raw_params.get("file_id")
                or (ctx or {}).get("photo_file_id")
                or (self._last_photo_by_chat.get(chat_id_key) if chat_id_key else "")
                or ""
            ).strip()
            if file_id and chat_id_key:
                self._last_photo_by_chat[chat_id_key] = file_id
            if not file_id:
                return {
                    "ok": False,
                    "action": action,
                    "method": "analyze_image",
                    "error": "No photo found. Reply to an image or send one with your question.",
                }
            prompt = str(
                decision.get("prompt")
                or raw_params.get("prompt")
                or decision.get("question")
                or "Describe this image clearly and concisely."
            ).strip()
            img_bytes, _fname, dl_err = self._download_telegram_file(file_id)
            if dl_err or not img_bytes:
                return {
                    "ok": False,
                    "action": action,
                    "method": "analyze_image",
                    "error": dl_err or "Could not download image from Telegram.",
                }
            try:
                analysis = analyze_image_with_vision(
                    img_bytes,
                    prompt=prompt,
                    trainer_url=self.trainer_url,
                )
                return {
                    "ok": True,
                    "action": action,
                    "method": "analyze_image",
                    "result": {
                        "analysis": analysis,
                        "prompt": prompt,
                        "file_id": file_id,
                    },
                }
            except Exception as exc:
                return {
                    "ok": False,
                    "action": action,
                    "method": "analyze_image",
                    "error": f"Image analysis failed: {exc}",
                }

        if action == "analyze_profile_photo":
            from layer1 import analyze_image_with_vision
            raw_params = decision.get("params") if isinstance(decision.get("params"), dict) else {}
            target = str(
                decision.get("target")
                or decision.get("user_id")
                or raw_params.get("target")
                or raw_params.get("user_id")
                or "SENDER"
            ).strip()
            prompt = str(
                decision.get("prompt")
                or raw_params.get("prompt")
                or "Describe this profile picture in 1 short, direct sentence."
            ).strip()
            chat_id_key = int((ctx or {}).get("chat_id") or 0)
            file_id = ""
            if target.upper() in {"GROUP", "CHAT", "CURRENT_CHAT", "GROUP_PFP"}:
                gres = self._call_telegram_api("getChat", {"chat_id": chat_id_key})
                if not gres.get("ok"):
                    return {"ok": False, "action": action, "method": "analyze_profile_photo", "error": f"Could not fetch group photo: {gres.get('description') or 'unknown error'}"}
                cphoto = (gres.get("result") or {}).get("photo") or {}
                file_id = str(cphoto.get("big_file_id") or cphoto.get("small_file_id") or "")
                if not file_id:
                    return {"ok": False, "action": action, "method": "analyze_profile_photo", "error": "This group has no profile picture set."}
            else:
                rparams, rerr = self._resolve_params("getUserProfilePhotos", {"user_id": target, "limit": 1}, ctx or {})
                if rerr:
                    return {"ok": False, "action": action, "method": "analyze_profile_photo", "error": rerr}
                pres = self._call_telegram_api("getUserProfilePhotos", rparams)
                if not pres.get("ok"):
                    return {"ok": False, "action": action, "method": "analyze_profile_photo", "error": f"Could not fetch profile photos: {pres.get('description') or 'unknown error'}"}
                photos = ((pres.get("result") or {}).get("photos")) or []
                if not photos or not photos[0]:
                    return {"ok": False, "action": action, "method": "analyze_profile_photo", "error": "No visible profile picture found (not set or hidden by privacy settings)."}
                file_id = str(photos[0][-1].get("file_id") or "")
            img_bytes, _fname, dl_err = self._download_telegram_file(file_id)
            if not img_bytes:
                return {"ok": False, "action": action, "method": "analyze_profile_photo", "error": dl_err or "Could not download profile picture."}
            try:
                analysis = analyze_image_with_vision(
                    img_bytes,
                    prompt=prompt,
                    trainer_url=self.trainer_url,
                )
                return {
                    "ok": True,
                    "action": action,
                    "method": "analyze_profile_photo",
                    "result": {
                        "analysis": analysis,
                        "target": target,
                        "file_id": file_id,
                    },
                }
            except Exception as exc:
                return {"ok": False, "action": action, "method": "analyze_profile_photo", "error": f"Profile photo analysis failed: {exc}"}

        if action == "add_emoji_pack":
            raw_pack = str(decision.get("pack") or decision.get("name") or decision.get("url") or "").strip()
            m_pack = re.search(r"t\.me/(?:addemoji|addstickers)/([A-Za-z0-9_]+)", raw_pack, flags=re.IGNORECASE)
            pack_name = m_pack.group(1) if m_pack else re.sub(r"[^A-Za-z0-9_]", "", raw_pack)
            if not pack_name:
                return {"ok": False, "action": action, "method": "add_emoji_pack", "error": "Provide a Telegram emoji pack link or name."}
            res = self._call_telegram_api("getStickerSet", {"name": pack_name})
            if not res.get("ok"):
                return {"ok": False, "action": action, "method": "add_emoji_pack", "error": res.get("error") or "Could not fetch emoji pack."}
            stickers = (res.get("result") or {}).get("stickers") or []
            saved: list[dict[str, Any]] = []
            for st in stickers:
                ceid = st.get("custom_emoji_id")
                if not ceid:
                    continue
                fb = str(st.get("emoji") or "")
                thumb_obj = st.get("thumbnail") or st.get("thumb") or {}
                thumb_fid = str(thumb_obj.get("file_id") or "")
                if not thumb_fid and not st.get("is_animated") and not st.get("is_video"):
                    thumb_fid = str(st.get("file_id") or "")
                row_id = self.db.upsert_custom_emoji(
                    pack_name,
                    str(ceid),
                    fallback_emoji=fb,
                    thumb_file_id=thumb_fid,
                )
                _ceid_s = str(ceid).strip()
                saved.append({
                    "id": row_id,
                    "fallback_emoji": fb,
                    "custom_emoji_id": _ceid_s,
                    "emoji_html": f'<tg-emoji emoji-id="{_ceid_s}">{fb}</tg-emoji>' if _ceid_s.isdigit() else fb,
                })
            if not saved:
                return {"ok": False, "action": action, "method": "add_emoji_pack", "error": f"No custom emojis found in pack '{pack_name}'."}
            return {
                "ok": True,
                "action": action,
                "method": "add_emoji_pack",
                "result": {
                    "pack_name": pack_name,
                    "saved_count": len(saved),
                    "emojis": saved[:30],
                },
            }

        if action == "list_emojis":
            pack_filter = str(decision.get("pack") or "").strip()
            items = self.db.list_custom_emojis(pack_name=pack_filter, limit=100)
            return {"ok": True, "action": action, "method": "list_emojis", "result": {"count": len(items), "emojis": items}}

        if action == "tag_emoji":
            ref = decision.get("ref") or decision.get("id") or decision.get("custom_emoji_id") or ""
            tag = str(decision.get("tag") or decision.get("meaning") or "").strip()
            desc = str(decision.get("description") or decision.get("meaning") or "").strip()
            updated = self.db.tag_custom_emoji(ref, tag, description=desc)
            if not updated:
                return {"ok": False, "action": action, "method": "tag_emoji", "error": f"Could not find custom emoji '{ref}' or invalid tag."}
            _cid = str(updated.get("custom_emoji_id") or "").strip()
            _fb = updated.get("fallback_emoji") or "✨"
            if _cid.isdigit():
                updated = {**updated, "emoji_html": f'<tg-emoji emoji-id="{_cid}">{_fb}</tg-emoji>'}
            return {"ok": True, "action": action, "method": "tag_emoji", "result": updated}

        if action == "delete_emoji":
            ref = decision.get("ref") or decision.get("id") or decision.get("custom_emoji_id") or ""
            _ref_clean = str(ref).strip().lstrip("#")
            _pool = self.db.list_custom_emojis(limit=300)
            _matched = next((e for e in _pool if str(e.get("id")) == _ref_clean or str(e.get("custom_emoji_id")) == _ref_clean), None)
            ok = self.db.delete_custom_emoji(ref)
            _res: dict[str, Any] = {}
            if ok and _matched:
                _cid = str(_matched.get("custom_emoji_id") or "").strip()
                _fb = _matched.get("fallback_emoji") or "✨"
                _res = {**_matched, "emoji_html": f'<tg-emoji emoji-id="{_cid}">{_fb}</tg-emoji>' if _cid.isdigit() else _fb}
            return {"ok": ok, "action": action, "method": "delete_emoji", "result": _res if ok else None, "error": "" if ok else f"Custom emoji '{ref}' not found."}

        if action == "sandbox_run":
            if not self.trainer_url:
                return {"ok": False, "action": action, "error": "DAZ_TRAINER_URL is not configured on Daz."}
            import os as _os
            _sbx_secret = (_os.getenv("SANDBOX_SECRET", "").strip() or _os.getenv("DAZ_SECRET", "").strip())
            if not _sbx_secret:
                return {"ok": False, "action": action, "error": "SANDBOX_SECRET (or DAZ_SECRET) is not configured on Render/Altare yet."}
            _cmd = str(decision.get("command") or "").strip()
            _code = str(decision.get("code") or "")
            if not _cmd and not _code.strip():
                return {"ok": False, "action": action, "error": "Provide either `command` or `code` for sandbox_run."}
            _timeout = decision.get("timeout", 30)
            _payload = {
                "command": _cmd,
                "code": _code,
                "files": decision.get("files") if isinstance(decision.get("files"), list) else [],
                "return_files": decision.get("return_files") if isinstance(decision.get("return_files"), list) else [],
                "timeout": _timeout,
            }
            try:
                _resp = requests.post(
                    f"{self.trainer_url.rstrip('/')}/sandbox/run",
                    json=_payload,
                    headers={"Authorization": f"Bearer {_sbx_secret}"},
                    timeout=max(10, min(135, int(_timeout) + 15 if str(_timeout).isdigit() else 45)),
                )
                _data = _resp.json() if _resp.headers.get("content-type", "").startswith("application/json") else {"ok": False, "error": _resp.text[:300]}
            except Exception as _exc:
                return {"ok": False, "action": action, "error": f"Sandbox request failed: {_exc}"}
            _ok = bool(_data.get("ok"))
            _run_id = str(_data.get("run_id") or "")
            _exit = _data.get("exit_code")
            _files = [str(x.get("path")) for x in (_data.get("created_files") or []) if isinstance(x, dict)]
            _out_prev = str(_data.get("stdout") or "").strip().replace("\n", " ")[:180]
            _err_prev = str(_data.get("stderr") or _data.get("error") or "").strip().replace("\n", " ")[:140]
            _label = str(decision.get("summary") or decision.get("title") or _cmd or (_code.strip().splitlines()[0] if _code.strip() else "sandbox task"))[:100]
            _mem_val = f"[{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}] {_label} | exit={_exit} | ok={_ok}"
            if _files:
                _mem_val += f" | files={','.join(_files[:8])}"
            if _out_prev:
                _mem_val += f" | out={_out_prev}"
            if not _ok and _err_prev:
                _mem_val += f" | err={_err_prev}"
            _mem_key = f"sandbox_last_run"
            try:
                self.db.save_memory(ctx["chat_id"], _mem_key, _mem_val[:600])
                if _run_id:
                    self.db.save_memory(ctx["chat_id"], f"sandbox_run_{_run_id[:8]}", _mem_val[:600])
            except Exception:
                logger.exception("Could not persist sandbox summary memory")
            return {
                "ok": _ok,
                "action": action,
                "method": "sandbox_run",
                "run_id": _run_id,
                "ephemeral": True,
                "exit_code": _exit,
                "timed_out": bool(_data.get("timed_out")),
                "duration_ms": _data.get("duration_ms"),
                "stdout": _data.get("stdout", ""),
                "stderr": _data.get("stderr", ""),
                "created_files": _data.get("created_files", []),
                "returned_files": _data.get("returned_files", []),
                "memory_key": f"sandbox_run_{_run_id[:8]}" if _run_id else _mem_key,
                "error": str(_data.get("error") or ""),
            }

        if action == "ignore":
            return {"ok": True, "action": "ignore"}

        return {"ok": True, "action": "chat", "reply": decision.get("reply", "")}
