import asyncio
import io
import json
import logging
import os
import re
import threading
from typing import Any
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from dotenv import load_dotenv
from telegram import Update
from telegram.constants import ChatAction, ChatType, ParseMode
from telegram.ext import (
    Application,
    ChatJoinRequestHandler,
    ChatMemberHandler,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    MessageReactionHandler,
    filters,
)

from db import Database
from docs_lookup import build_methods_export_text
from layer1 import (
    DEFAULT_CORE_PROMPT,
    DEFAULT_SKILLS_PROMPT,
    build_layer1_prompt,
    call_llm,
    distill_emoji_tag,
    format_chat_reply,
    format_execution_reply,
    markdown_to_telegram_html,
    parse_json_decision,
    vision_tag_emoji,
)
from layer2 import Layer2Executor, build_actions_registry_seed
from learning import apply_draft_to_memories, distill_conversation_to_draft, format_draft_for_review
from retrieval import filter_dynamic_items, score_text, select_relevant_memories, select_relevant_messages
from routing_guards import (
    find_registry_action_for_refusal,
    is_refusal_text,
    repair_false_refusal_decision,
    strip_poisoned_refusals,
)

load_dotenv()

logging.basicConfig(
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    level=logging.INFO,
)
logging.getLogger("httpx").setLevel(logging.WARNING)
logger = logging.getLogger("Daz")

TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
AI_BASE_URL = os.getenv("AI_BASE_URL", "").strip()
AI_API_KEY = os.getenv("AI_API_KEY", "").strip()
AI_MODEL = os.getenv("AI_MODEL", "gpt-4o-mini").strip()
ROUTER_AI_BASE_URL = os.getenv("ROUTER_AI_BASE_URL", "").strip() or AI_BASE_URL
SINGLE_MODEL_FAST = os.getenv("SINGLE_MODEL_FAST", "auto").strip().lower()
ROUTER_AI_API_KEY = os.getenv("ROUTER_AI_API_KEY", "").strip() or AI_API_KEY
ROUTER_AI_MODEL = os.getenv("ROUTER_AI_MODEL", "").strip() or AI_MODEL
DAZ_TRAINER_URL = os.getenv("DAZ_TRAINER_URL", "").strip().rstrip("/")
REPAIR_AI_BASE_URL = os.getenv("REPAIR_AI_BASE_URL", "").strip().rstrip("/") or ROUTER_AI_BASE_URL
REPAIR_AI_API_KEY = os.getenv("REPAIR_AI_API_KEY", "").strip() or ROUTER_AI_API_KEY
REPAIR_AI_MODEL = os.getenv("REPAIR_AI_MODEL", "").strip() or ROUTER_AI_MODEL
REPAIR_AI_NAME = os.getenv("REPAIR_AI_NAME", "").strip() or "Repair AI"
_REPAIR_FALLBACK_RAW = os.getenv(
    "REPAIR_AI_FALLBACK_MODELS",
    "qwen/qwen4-35b-a3b,moonshotai/kimi-k3.1-pro",
).strip()
REPAIR_AI_MODEL_CHAIN: list[str] = []
for _m in [REPAIR_AI_MODEL, *[x.strip() for x in _REPAIR_FALLBACK_RAW.split(",")]]:
    if _m and _m not in REPAIR_AI_MODEL_CHAIN:
        REPAIR_AI_MODEL_CHAIN.append(_m)


def _call_repair_ai(prompt: str, timeout: int = 10) -> tuple[str, str]:
    """Call Repair AI (Hina) with automatic failover across REPAIR_AI_MODEL_CHAIN. Returns (text, used_model)."""
    base = REPAIR_AI_BASE_URL or ROUTER_AI_BASE_URL or AI_BASE_URL
    key = REPAIR_AI_API_KEY or ROUTER_AI_API_KEY or AI_API_KEY
    last_exc: Exception | None = None
    for idx, model_name in enumerate(REPAIR_AI_MODEL_CHAIN or [REPAIR_AI_MODEL]):
        try:
            out = str(call_llm(base, prompt, api_key=key, model=model_name, timeout=timeout) or "").strip()
            if out:
                if idx > 0:
                    logger.info("Repair AI failover succeeded using %s", model_name)
                return out, model_name
        except Exception as exc:
            last_exc = exc
            logger.warning("Repair AI model %s failed (%d/%d): %s", model_name, idx + 1, len(REPAIR_AI_MODEL_CHAIN), exc)
    if last_exc:
        raise last_exc
    return "", REPAIR_AI_MODEL


def _call_router_ai(prompt: str, timeout: int = 18) -> str:
    """Call Router AI with automatic failover to Repair AI chain on 429/timeout/error."""
    cands: list[tuple[str, str, str]] = []
    if ROUTER_AI_BASE_URL:
        cands.append((ROUTER_AI_BASE_URL, ROUTER_AI_API_KEY, ROUTER_AI_MODEL))
    if REPAIR_AI_BASE_URL:
        for _rm in (REPAIR_AI_MODEL_CHAIN or [REPAIR_AI_MODEL]):
            if _rm and (REPAIR_AI_BASE_URL, _rm) not in [(c[0], c[2]) for c in cands]:
                cands.append((REPAIR_AI_BASE_URL, REPAIR_AI_API_KEY, _rm))
    last_exc: Exception | None = None
    for idx, (u, k, m) in enumerate(cands):
        try:
            out = str(call_llm(u, prompt, api_key=k, model=m, timeout=timeout) or "").strip()
            if out:
                if idx > 0:
                    logger.info("Router failover succeeded using %s", m)
                return out
        except Exception as exc:
            last_exc = exc
            logger.warning("Router model %s failed (%d/%d): %s", m, idx + 1, len(cands), exc)
    if last_exc:
        raise last_exc
    return ""


VISION_BASE_URL = os.getenv("VISION_BASE_URL", "").strip().rstrip("/") or AI_BASE_URL
VISION_API_KEY = os.getenv("VISION_API_KEY", "").strip() or AI_API_KEY
VISION_MODEL = os.getenv("VISION_MODEL", "").strip() or AI_MODEL
DATABASE_URL = os.getenv("DATABASE_URL", "").strip()
OWNER_IDS = {
    int(x.strip())
    for x in os.getenv("OWNER_IDS", "").split(",")
    if x.strip().lstrip("-").isdigit()
}
TELEGRAM_MAX_LEN = 4000
BURST_DEBOUNCE_SECONDS = 0.15
_PENDING_BURSTS: dict[tuple[int, int], list[dict[str, Any]]] = {}
_BURST_TASKS: dict[tuple[int, int], asyncio.Task] = {}
from collections import deque as _deque
# Temporary RAM-only rolling chat window (NOT saved to Neon) so Daz understands current chat flow
_LIVE_CHAT_BUFFER: dict[int, _deque] = {}
_AUTO_LEARN_COUNTS: dict[int, int] = {}
_AUTO_LEARN_INFLIGHT: set[int] = set()
_LATEST_USER_MSG_ID: dict[tuple[int, int], int] = {}
AUTO_LEARN_EVERY_N = 25


def _run_gradual_auto_learn(db: Database, chat_id: int, chat_title: str, messages: list[dict[str, Any]]) -> None:
    try:
        if len(messages) < 8:
            return
        draft_data = distill_conversation_to_draft(
            AI_BASE_URL,
            messages,
            f"auto:{chat_title}",
            api_key=AI_API_KEY,
            model=AI_MODEL,
        )
        when_rules = draft_data.get("when_to_reply") or []
        how_rules = draft_data.get("how_to_reply") or []
        style_notes = draft_data.get("conversation_style") or []
        if when_rules:
            db.save_memory(chat_id, "rule_when_to_reply_auto", " | ".join(when_rules[:4])[:600], ttl_seconds=None)
        if how_rules:
            db.save_memory(chat_id, "rule_how_to_reply_auto", " | ".join(how_rules[:3])[:600], ttl_seconds=None)
        if style_notes:
            db.save_memory(chat_id, "style_human_behavior_auto", " | ".join(style_notes[:4])[:600], ttl_seconds=None)
        logger.info("Gradual auto-learn updated chat_id=%s (%d msgs)", chat_id, len(messages))
    except Exception:
        logger.exception("Gradual auto-learn failed for chat_id=%s", chat_id)
    finally:
        _AUTO_LEARN_INFLIGHT.discard(chat_id)


class _HealthHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        payload = json.dumps({"status": "ok", "bot": "Daz", "architecture": "2-layer-v2"}).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_HEAD(self) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()

    def log_message(self, format: str, *args: object) -> None:
        return


def _start_health_server() -> None:
    port = int(os.getenv("PORT", "10000"))
    server = ThreadingHTTPServer(("0.0.0.0", port), _HealthHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    logger.info("Health server listening on port %s", port)



def _is_authorized(update: Update) -> bool:
    if not OWNER_IDS:
        return True
    user = update.effective_user
    return bool(user and user.id in OWNER_IDS)


_MAX_VIDEO_VISION_BYTES = 15 * 1024 * 1024


def _extract_image_file_id(m: Any) -> str:
    if not m:
        return ""
    if getattr(m, "photo", None):
        return m.photo[-1].file_id
    doc = getattr(m, "document", None)
    if doc:
        dmime = str(getattr(doc, "mime_type", "")).lower()
        dsize = int(getattr(doc, "file_size", 0) or 0)
        if dmime.startswith("image/") or (dmime.startswith("video/") and dsize <= _MAX_VIDEO_VISION_BYTES):
            return doc.file_id
        if dmime.startswith("video/"):
            thumb = getattr(doc, "thumbnail", None) or getattr(doc, "thumb", None)
            if thumb and getattr(thumb, "file_id", None):
                return thumb.file_id
    sticker = getattr(m, "sticker", None)
    if sticker:
        if not getattr(sticker, "is_animated", False):
            # Static webp OR video webm stickers — pass full file_id if small enough.
            ssize = int(getattr(sticker, "file_size", 0) or 0)
            if not getattr(sticker, "is_video", False) or ssize <= _MAX_VIDEO_VISION_BYTES:
                return sticker.file_id
        # Lottie (.tgs) animated stickers aren't standard video, so use their raster thumbnail.
        thumb = getattr(sticker, "thumbnail", None) or getattr(sticker, "thumb", None)
        if thumb and getattr(thumb, "file_id", None):
            return thumb.file_id
    for media_attr in ("animation", "video", "video_note"):
        media = getattr(m, media_attr, None)
        if media:
            msize = int(getattr(media, "file_size", 0) or 0)
            if getattr(media, "file_id", None) and msize <= _MAX_VIDEO_VISION_BYTES:
                return media.file_id
            thumb = getattr(media, "thumbnail", None) or getattr(media, "thumb", None)
            if thumb and getattr(thumb, "file_id", None):
                return thumb.file_id
    return ""


def _serialize_message_safe(msg: Any) -> dict[str, Any]:
    if not msg:
        return {}
    try:
        data = msg.to_dict()
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _extract_message_attrs(msg_dict: dict[str, Any]) -> dict[str, Any]:
    """Return compact non-text Telegram Message attributes so AI can see fields like forward_origin, via_bot, etc."""
    _SKIP = {"message_id", "from", "sender_chat_id", "date", "chat", "text", "entities", "caption", "caption_entities", "reply_to_message"}
    out: dict[str, Any] = {}
    for k, v in (msg_dict or {}).items():
        if k in _SKIP or v in (None, False, "", [], {}):
            continue
        if isinstance(v, (bool, int, float, str)):
            out[k] = v[:120] if isinstance(v, str) else v
        elif isinstance(v, dict):
            # Keep compact summary dict
            compact = {sk: sv for sk, sv in v.items() if isinstance(sv, (bool, int, float, str))}
            out[k] = compact if compact else True
        elif isinstance(v, list):
            out[k] = f"list({len(v)})"
        else:
            out[k] = True
    return out


def _build_context_snapshot(update: Update, db: Database, bot: Any = None, directly_addressed: bool = True, chat_settings: dict[str, Any] | None = None) -> dict:
    msg = update.effective_message
    chat = update.effective_chat
    user = update.effective_user

    recent = db.get_recent_messages(chat.id, limit=60) if chat else []
    # Previous message before the current user command
    prev_msgs = [m for m in recent if msg and m["message_id"] < msg.message_id]
    prev_msg_id = prev_msgs[-1]["message_id"] if prev_msgs else None
    user_prev_msgs = [m for m in prev_msgs if user and m.get("user_id") == user.id]
    prev_user_msg_id = user_prev_msgs[-1]["message_id"] if user_prev_msgs else None

    reply_msg = msg.reply_to_message if msg else None
    photo_file_id = _extract_image_file_id(msg) or _extract_image_file_id(reply_msg)

    pending_joins = db.get_pending_join_requests(chat.id) if chat else []

    bot_id = getattr(bot, "id", None)
    cur_text = (msg.text or msg.caption or "") if msg else ""
    reply_text = (reply_msg.text or reply_msg.caption or "")[:300] if reply_msg else ""
    retrieval_query = f"{cur_text} {reply_text}".strip()

    latest_msgs, recalled_msgs = select_relevant_messages(
        retrieval_query, prev_msgs, always_recent=6, max_recalled=4
    )

    def _compact_msg(m: dict[str, Any]) -> dict[str, Any]:
        return {
            k: v
            for k, v in {
                "message_id": m["message_id"],
                "user_id": m.get("user_id"),
                "is_self": True if (bot_id and m.get("user_id") == bot_id) else None,
                "username": f"@{m['username']}" if m.get("username") else None,
                "text": (m.get("text") or "")[:200] or None,
                "has_file": True if m.get("file_id") else None,
            }.items()
            if v is not None
        }

    recent_summary = [_compact_msg(m) for m in latest_msgs]
    recalled_summary = [_compact_msg(m) for m in recalled_msgs]

    # Dynamic context loading: only include relevant known_users, triggers, and jobs
    active_user_ids = {
        uid for uid in (
            user.id if user else None,
            reply_msg.from_user.id if reply_msg and reply_msg.from_user else None,
            *(m.get("user_id") for m in latest_msgs),
            *(m.get("user_id") for m in recalled_msgs),
        ) if uid
    }
    all_users = db.list_known_users(chat.id, limit=40) if chat else []
    relevant_users = [
        u for u in all_users
        if u["user_id"] in active_user_ids
        or score_text(retrieval_query, f"{u.get('username') or ''} {u.get('full_name') or ''}") >= 0.2
    ][:10]

    all_triggers = db.list_event_triggers(chat.id) if chat else []
    relevant_triggers = filter_dynamic_items(
        retrieval_query,
        all_triggers,
        text_fn=lambda t: f"{t.get('title', '')} {t.get('event_type', '')} {t.get('filter_text', '')}",
        intent_keywords={"trigger", "triggers", "auto", "join", "leave", "welcome", "approve", "rule", "event", "delete", "edit"},
        max_when_relevant=12,
        max_when_idle=2,
    )

    all_jobs = db.list_scheduled_jobs(chat.id) if chat else []
    relevant_jobs = filter_dynamic_items(
        retrieval_query,
        all_jobs,
        text_fn=lambda j: f"{j.get('title', '')}",
        intent_keywords={"job", "jobs", "remind", "reminder", "schedule", "scheduled", "timer", "cancel", "task", "tasks"},
        max_when_relevant=10,
        max_when_idle=2,
    )

    snap: dict[str, Any] = {
        "self_bot_id": bot_id,
        "self_bot_username": f"@{bot.username}" if bot and getattr(bot, "username", None) else "",
        "self_bot_name": getattr(bot, "first_name", None) or "Daz",
        "chat_id": chat.id if chat else None,
        "chat_type": str(chat.type) if chat else "",
        "sender_id": user.id if user else None,
        "sender_name": user.full_name if user else "",
        "sender_username": f"@{user.username}" if user and user.username else "",
        "current_message_id": msg.message_id if msg else None,
        "previous_message_id": prev_msg_id,
        "previous_user_message_id": prev_user_msg_id,
        "last_target_message_id": db.get_last_target_message(chat.id) if chat else None,
        "reply_message_id": reply_msg.message_id if reply_msg else None,
        "reply_text": reply_text,
        "reply_is_self": bool(reply_msg and reply_msg.from_user and bot_id and reply_msg.from_user.id == bot_id),
        "reply_is_other_user": bool(reply_msg and reply_msg.from_user and bot_id and reply_msg.from_user.id != bot_id),
        "last_sender_was_self": bool(prev_msgs and bot_id and prev_msgs[-1].get("user_id") == bot_id),
        "recent_self_spoke": bool(any(bot_id and m.get("user_id") == bot_id for m in prev_msgs[-3:])),
        "reply_user_id": reply_msg.from_user.id if reply_msg and reply_msg.from_user else None,
        "reply_sender_name": reply_msg.from_user.full_name if reply_msg and reply_msg.from_user else "",
        "reply_username": f"@{reply_msg.from_user.username}" if reply_msg and reply_msg.from_user and reply_msg.from_user.username else "",
        "photo_file_id": photo_file_id,
        "directly_addressed": directly_addressed,
        "message_attrs": _extract_message_attrs(_serialize_message_safe(msg)),
        "chat_settings": chat_settings or {},
        "known_users": [
            {
                k: v
                for k, v in {
                    "user_id": u["user_id"],
                    "username": f"@{u['username']}" if u.get("username") else None,
                    "full_name": u.get("full_name") or None,
                }.items()
                if v is not None
            }
            for u in relevant_users
        ],
        "active_triggers": [
            {
                k: v
                for k, v in {
                    "id": t["id"],
                    "title": t["title"],
                    "event_type": t["event_type"],
                    "filter_text": t.get("filter_text") or None,
                    "filter_user_id": t.get("filter_user_id"),
                }.items()
                if v is not None
            }
            for t in relevant_triggers
        ],
        "active_jobs": [
            {"id": j["id"], "title": j["title"], "next_run_at": str(j.get("next_run_at", ""))}
            for j in relevant_jobs
        ],
        "recent_messages": recent_summary,
        "pending_join_requests": pending_joins[:5],
    }
    # Dynamically serialize the FULL Telegram reply_to_message & extra current_message fields (zero hardcoding)
    def _compact_tg_obj(obj: Any, depth: int = 0) -> Any:
        if depth > 6:
            return None
        if isinstance(obj, dict):
            out: dict[str, Any] = {}
            for k, v in obj.items():
                if v is None or v == "" or v == [] or v == {}:
                    continue
                if k == "photo" and isinstance(v, list) and v:
                    v = [v[-1]]
                cleaned = _compact_tg_obj(v, depth + 1)
                if cleaned is not None and cleaned != "" and cleaned != [] and cleaned != {}:
                    out[k] = cleaned
            return out
        if isinstance(obj, list):
            return [_compact_tg_obj(x, depth + 1) for x in obj[:25]]
        if isinstance(obj, str) and len(obj) > 500:
            return obj[:500] + "..."
        return obj

    if reply_msg:
        try:
            raw_reply = reply_msg.to_dict() if hasattr(reply_msg, "to_dict") else {}
            if isinstance(raw_reply, dict) and raw_reply:
                snap["reply_to_message"] = _compact_tg_obj(raw_reply)
        except Exception as exc:
            logger.debug("Could not serialize reply_to_message dynamically: %s", exc)

    if msg:
        try:
            raw_cur = msg.to_dict() if hasattr(msg, "to_dict") else {}
            if isinstance(raw_cur, dict):
                # Strip keys already represented at top level of snap so context stays lean
                extra_cur = {
                    k: v
                    for k, v in raw_cur.items()
                    if k not in ("message_id", "chat", "from", "date", "text", "reply_to_message")
                }
                if extra_cur:
                    compacted_cur = _compact_tg_obj(extra_cur)
                    if compacted_cur:
                        snap["current_message_meta"] = compacted_cur
        except Exception as exc:
            logger.debug("Could not serialize current_message metadata: %s", exc)

    if reply_msg and chat:
        reply_reacts = db.get_message_reactions(chat.id, reply_msg.message_id)
        if reply_reacts:
            snap["reply_reactions"] = [
                {
                    "user": r.get("full_name") or r.get("username") or str(r.get("user_id")),
                    "emojis": r.get("emojis", []),
                }
                for r in reply_reacts[:10]
            ]
    if recalled_summary:
        snap["recalled_messages"] = recalled_summary
    return snap


def _record_incoming_update(update: Update, db: Database) -> bool:
    msg = update.effective_message
    chat = update.effective_chat
    user = update.effective_user
    if not chat:
        return False
    if user:
        db.upsert_user(chat.id, user.id, user.username or "", user.full_name or "")
    if msg:
        photo_id = ""
        if msg.photo:
            photo_id = msg.photo[-1].file_id
        elif msg.document and str(getattr(msg.document, "mime_type", "")).startswith("image/"):
            photo_id = msg.document.file_id
        text = (msg.text or msg.caption or "").strip()
        is_new = db.record_message(
            chat_id=chat.id,
            message_id=msg.message_id,
            user_id=user.id if user else None,
            username=(user.username or "") if user else "",
            text=text,
            is_bot=bool(user and user.is_bot),
            file_id=photo_id,
        )
        if msg.new_chat_members:
            for m in msg.new_chat_members:
                db.upsert_user(chat.id, m.id, m.username or "", m.full_name or "")
        return is_new
    return True


_RECENT_TRIGGER_EVENTS: dict[tuple[int, str, int | None], float] = {}
_RECENT_TRIGGER_LOCK = threading.Lock()


def _run_matching_triggers(
    chat_id: int,
    event_type: str,
    event_ctx: dict[str, Any],
    db: Database,
    executor: Layer2Executor,
) -> dict[str, Any]:
    if event_type in {"join", "leave"}:
        import time
        now = time.monotonic()
        key = (chat_id, event_type, event_ctx.get("event_user_id"))
        with _RECENT_TRIGGER_LOCK:
            last = _RECENT_TRIGGER_EVENTS.get(key)
            if last is not None and (now - last) < 15.0:
                return {"executed": 0, "suppress": False}
            _RECENT_TRIGGER_EVENTS[key] = now
            if len(_RECENT_TRIGGER_EVENTS) > 500:
                cutoff = now - 60.0
                for k in [k for k, ts in _RECENT_TRIGGER_EVENTS.items() if ts < cutoff]:
                    del _RECENT_TRIGGER_EVENTS[k]
    return executor.run_matching_triggers(chat_id, event_type, event_ctx, return_meta=True)


async def _scheduler_loop(app: Application) -> None:
    db: Database = app.bot_data["db"]
    executor: Layer2Executor = app.bot_data["executor"]
    loop = asyncio.get_running_loop()
    wake_event = asyncio.Event()

    def _wake() -> None:
        try:
            loop.call_soon_threadsafe(wake_event.set)
        except Exception:
            pass

    db._sched_wake_cb = _wake
    logger.info("Persistent scheduler loop started (event-driven, Neon scale-to-zero friendly).")
    while True:
        try:
            wake_event.clear()
            next_at = await asyncio.to_thread(db.get_next_wakeup_at)
            if next_at is None:
                # Nothing scheduled: sleep without querying Neon so compute scales to zero after 5 min idle
                await wake_event.wait()
                continue
            now_dt = datetime.now(timezone.utc)
            wait_sec = (next_at - now_dt).total_seconds()
            if wait_sec > 0.25:
                try:
                    await asyncio.wait_for(wake_event.wait(), timeout=wait_sec)
                except asyncio.TimeoutError:
                    pass
                continue
            due = await asyncio.to_thread(db.claim_due_jobs, 10)
            for job in due:
                job_ctx = {
                    "chat_id": job["chat_id"],
                    "sender_id": job.get("created_by"),
                }
                try:
                    await asyncio.to_thread(executor.execute, job["task"], job_ctx)
                except Exception:
                    logger.exception("Scheduled job %s failed", job.get("id"))
            due_deletes = await asyncio.to_thread(db.claim_due_deletes, 20)
            for d in due_deletes:
                try:
                    await asyncio.to_thread(
                        executor._call_telegram_api,
                        "deleteMessage",
                        {"chat_id": d["chat_id"], "message_id": d["message_id"]},
                    )
                except Exception:
                    logger.exception("Ephemeral delete failed for msg %s", d.get("message_id"))
        except asyncio.CancelledError:
            break
        except Exception:
            logger.exception("Scheduler loop tick error")
            await asyncio.sleep(30)




def _run_shadow_revision(db: Database, period: str = "daily", chat_id: int | None = None) -> dict[str, Any]:
    """Global Shadow-Intent self-revision: learns human style from ALL groups (chat_history + chat_archive) + repair lessons."""
    from datetime import datetime as _dt, timedelta as _td, timezone as _tz
    period = "weekly" if str(period).lower().startswith("w") else "daily"
    max_age_min = 7 * 24 * 60 if period == "weekly" else 24 * 60
    sample_limit = 80 if period == "weekly" else 40
    cutoff = _dt.now(_tz.utc) - _td(minutes=max_age_min)
    cutoff_val = cutoff if getattr(db, "_use_pg", False) else cutoff.strftime("%Y-%m-%d %H:%M:%S")
    ph = db._ph()

    # Collect target chats to save the global style note into (all known chats + caller chat)
    target_set: set[int] = set()
    if chat_id is not None:
        target_set.add(int(chat_id))
    for tbl in ("recent_messages", "chat_history", "chat_archive", "chat_settings"):
        try:
            rows = db._execute(f"SELECT DISTINCT chat_id FROM {tbl} LIMIT 25", (), fetch="all")
            for r in (rows or []):
                if r.get("chat_id") is not None:
                    target_set.add(int(r["chat_id"]))
        except Exception:
            continue
    target_chats = sorted(target_set)

    # Gather global recent messages across ALL groups (including fresh silent Code Bracket messages in recent_messages)
    global_msgs: list[str] = []
    seen_texts: set[str] = set()
    bot_false = "FALSE" if getattr(db, "_use_pg", False) else "0"
    try:
        rrows = db._execute(
            f"SELECT username, text FROM recent_messages WHERE created_at >= {ph} AND is_bot = {bot_false} ORDER BY id DESC LIMIT {ph}",
            (cutoff_val, sample_limit),
            fetch="all",
        )
        for r in reversed(rrows or []):
            t = str(r.get("text") or "").strip()
            if t and not t.startswith("/"):
                key_t = t[:120].lower()
                if key_t not in seen_texts:
                    seen_texts.add(key_t)
                    un = str(r.get("username") or "").strip().lstrip("@")
                    global_msgs.append(f"{('@' + un) if un else 'User'}: {t[:200]}")
    except Exception:
        pass
    for tbl in ("chat_archive", "chat_history"):
        try:
            rows = db._execute(
                f"SELECT role, content FROM {tbl} WHERE created_at >= {ph} ORDER BY id DESC LIMIT {ph}",
                (cutoff_val, sample_limit),
                fetch="all",
            )
            for r in reversed(rows or []):
                c = str(r.get("content") or "").strip()
                if c:
                    key_t = c[:120].lower()
                    if key_t not in seen_texts:
                        seen_texts.add(key_t)
                        global_msgs.append(f"{r.get('role') or 'User'}: {c[:200]}")
        except Exception:
            continue
    convo = "\n".join(global_msgs[-60:])

    # Gather recent self-repair lessons from Altare (0 Neon CU)
    lessons_snippet = ""
    try:
        if DAZ_TRAINER_URL:
            _lr = requests.get(f"{DAZ_TRAINER_URL.rstrip('/')}/activity/lessons", params={"limit": 10}, timeout=4)
            if _lr.status_code == 200:
                _ls = (_lr.json() or {}).get("lessons") or []
                if _ls:
                    lessons_snippet = "\n".join(
                        f"- {l.get('action')}: {l.get('error_pattern')} -> {l.get('fix')}"
                        for l in _ls[:8]
                    )
    except Exception:
        pass

    if not convo and not lessons_snippet:
        return {"ok": True, "period": period, "updated": [], "messages_seen": 0}

    prompt = (
        f"You are Daz's GLOBAL {period} Shadow-Intent Self-Revision engine.\n"
        "Study the recent real conversations from ALL groups (including silent observed groups) and any recent repair lessons. "
        "Write a compact, complete, actionable self-improvement note (max 120 words, bullet points, complete sentences) covering:\n"
        "- How people naturally talk (language/Hinglish mix, slang, brevity, humor, vibe)\n"
        "- Any mistakes, robotic phrasing, or slow patterns Daz should stop doing\n"
        "- 1-2 concrete adjustments to sound more human, sharp, and natural\n"
        f"RECENT GLOBAL CHATS ({period}, {len(global_msgs)} msgs):\n{convo or '(none)'}\n"
        + (f"RECENT FIX LESSONS:\n{lessons_snippet}\n" if lessons_snippet else "")
        + "Output ONLY the concise bullet note:"
    )
    try:
        note, _shadow_model = _call_repair_ai(prompt, timeout=20)
    except Exception as _s_exc:
        logger.warning("Shadow revision LLM failed across failover chain: %s", _s_exc)
        note = ""
    if not note:
        return {"ok": False, "period": period, "updated": [], "messages_seen": len(global_msgs)}

    mem_key = f"shadow_intent_{period}"
    updated = []
    for cid in target_chats:
        try:
            db.save_memory(cid, mem_key, note[:1200])
            updated.append({"chat_id": cid, "key": mem_key, "note": note[:1200]})
        except Exception as _se:
            logger.warning("Failed saving %s for chat=%s: %s", mem_key, cid, _se)
    logger.info("Global Shadow-Intent %s revision saved to %d chat(s) from %d msgs", period, len(updated), len(global_msgs))

    # Post summary card to Altare Repair Console (fire-and-forget)
    try:
        _sec = os.getenv("SANDBOX_SECRET", "").strip() or os.getenv("DAZ_SECRET", "").strip()
        if DAZ_TRAINER_URL and _sec and updated:
            def _post_rev() -> None:
                try:
                    requests.post(
                        f"{DAZ_TRAINER_URL.rstrip('/')}/activity/log",
                        json={
                            "kind": "revision",
                            "period": period,
                            "note": note[:1200],
                            "messages_seen": len(global_msgs),
                            "chats_updated": len(updated),
                            "model": _shadow_model,
                            "source": "manual" if chat_id is not None else "auto",
                        },
                        headers={"Authorization": f"Bearer {_sec}"},
                        timeout=4,
                    )
                except Exception:
                    pass
            threading.Thread(target=_post_rev, daemon=True).start()
    except Exception:
        pass
    return {"ok": True, "period": period, "updated": updated, "messages_seen": len(global_msgs)}


async def _self_revision_loop(app: Application) -> None:
    """Runs daily (24h) and weekly (7d) Shadow-Intent self-improvement revisions in the background."""
    import time as _rt
    await asyncio.sleep(300)  # 5-minute grace after boot
    last_daily = 0.0
    last_weekly = 0.0
    while True:
        try:
            now = _rt.time()
            db_obj = app.bot_data.get("db")
            if db_obj is not None:
                if now - last_daily >= 86400:
                    last_daily = now
                    await asyncio.to_thread(_run_shadow_revision, db_obj, "daily", None)
                if now - last_weekly >= 7 * 86400:
                    last_weekly = now
                    await asyncio.to_thread(_run_shadow_revision, db_obj, "weekly", None)
            await asyncio.sleep(3600)
        except asyncio.CancelledError:
            break
        except Exception:
            logger.exception("Shadow-intent revision loop error")
            await asyncio.sleep(3600)


async def cmd_revise(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not update.message or not update.effective_chat or not _is_authorized(update):
        return
    arg = (context.args[0].lower() if context.args else "daily")
    period = "weekly" if arg.startswith("w") else "daily"
    res = await asyncio.to_thread(_run_shadow_revision, context.application.bot_data["db"], period, update.effective_chat.id)
    if res.get("updated"):
        await update.message.reply_text(
            markdown_to_telegram_html(f"**Shadow-Intent ({period}) revision saved:**\n{res['updated'][0]['note']}"),
            parse_mode=ParseMode.HTML,
        )
    elif res.get("messages_seen", 0) > 0:
        await update.message.reply_text(
            f"Found {res['messages_seen']} recent message(s) for {period}, but the revision AI models timed out or returned empty — try `/revise {period}` again in a moment."
        )
    else:
        await update.message.reply_text(f"No recent messages or lessons to revise for {period} yet.")


async def _post_init(app: Application) -> None:
    app.create_task(_scheduler_loop(app))
    app.create_task(_self_revision_loop(app))


async def on_join_request(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    req = update.chat_join_request
    if not req:
        return
    db: Database = context.bot_data["db"]
    user = req.from_user
    db.upsert_user(req.chat.id, user.id, user.username or "", user.full_name or "")
    db.add_join_request(req.chat.id, user.id, user.username or "", user.full_name or "")
    executor: Layer2Executor = context.bot_data["executor"]
    ev_ctx = {
        "chat_id": req.chat.id,
        "event_user_id": user.id,
        "event_username": f"@{user.username}" if user.username else "",
        "event_full_name": user.full_name or "there",
        "event_text": "",
    }
    await asyncio.to_thread(_run_matching_triggers, req.chat.id, "join_request", ev_ctx, db, executor)


async def on_chat_member(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    cmu = update.chat_member
    if not cmu:
        return
    db: Database = context.bot_data["db"]
    user = cmu.new_chat_member.user
    db.upsert_user(cmu.chat.id, user.id, user.username or "", user.full_name or "")
    if cmu.new_chat_member.status in {"member", "administrator", "creator"}:
        db.remove_join_request(cmu.chat.id, user.id)
    executor: Layer2Executor = context.bot_data["executor"]
    old_st = cmu.old_chat_member.status
    new_st = cmu.new_chat_member.status
    ev_ctx = {
        "chat_id": cmu.chat.id,
        "event_user_id": user.id,
        "event_username": f"@{user.username}" if user.username else "",
        "event_full_name": user.full_name or "there",
        "event_text": "",
    }
    old_is_member = old_st in {"member", "administrator", "creator"} or (
        old_st == "restricted" and bool(getattr(cmu.old_chat_member, "is_member", False))
    )
    new_is_member = new_st in {"member", "administrator", "creator"} or (
        new_st == "restricted" and bool(getattr(cmu.new_chat_member, "is_member", False))
    )
    if not old_is_member and new_is_member:
        await asyncio.to_thread(_run_matching_triggers, cmu.chat.id, "join", ev_ctx, db, executor)
    elif old_is_member and not new_is_member:
        await asyncio.to_thread(_run_matching_triggers, cmu.chat.id, "leave", ev_ctx, db, executor)
    elif old_st != new_st:
        ev_ctx["event_text"] = f"{old_st} -> {new_st}"
        await asyncio.to_thread(_run_matching_triggers, cmu.chat.id, "chat_update", ev_ctx, db, executor)


async def cmd_start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not update.message or not _is_authorized(update):
        return
    await update.message.reply_text(
        "Hey! I'm Daz (2-Layer v2). Talk to me naturally to chat or run Telegram actions, "
        "use /memories to view saved memories, /remember or /forget to manage them, /methods to export all methods, or /clear to reset chat history."
    )


async def cmd_clear(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not update.message or not update.effective_chat or not _is_authorized(update):
        return
    db: Database = context.bot_data["db"]
    db.clear_chat_history(update.effective_chat.id)
    await update.message.reply_text("Conversation cleared.")


async def cmd_whoami(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not update.message or not update.effective_user or not _is_authorized(update):
        return
    await update.message.reply_text(f"Your Telegram user ID is `{update.effective_user.id}`.", parse_mode="Markdown")


async def cmd_methods(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not update.message or not _is_authorized(update):
        return
    db: Database = context.bot_data["db"]
    content = build_methods_export_text(db.list_saved_commands(), db.list_cached_methods())
    bio = io.BytesIO(content.encode("utf-8"))
    bio.name = "daz_methods.txt"
    await update.message.reply_document(document=bio, caption="All core, saved, and discovered Bot API methods.")


async def cmd_memories(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not update.message or not update.effective_chat or not _is_authorized(update):
        return
    db: Database = context.bot_data["db"]
    mems = db.list_memories(update.effective_chat.id)
    if not mems:
        await update.message.reply_text("No memories saved in this chat yet.")
        return
    lines = ["**Saved Memories**"]
    for m in mems:
        status = f"expires {m['expires_at']}" if m.get("expires_at") else "permanent"
        lines.append(f"• `{m['mem_key']}`: {m['mem_value']} ({status})")
    text = "\n".join(lines)[:TELEGRAM_MAX_LEN]
    try:
        await update.message.reply_text(markdown_to_telegram_html(text), parse_mode=ParseMode.HTML)
    except Exception:
        await update.message.reply_text("\n".join(f"- {m['mem_key']}: {m['mem_value']}" for m in mems)[:TELEGRAM_MAX_LEN])


async def cmd_remember(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not update.message or not update.effective_chat or not _is_authorized(update):
        return
    raw = " ".join(context.args or []).strip()
    if not raw:
        await update.message.reply_text("Usage: /remember <fact or key: value>")
        return
    db: Database = context.bot_data["db"]
    if ":" in raw and len(raw.split(":", 1)[0].strip()) <= 40:
        key, val = raw.split(":", 1)
        db.save_memory(update.effective_chat.id, key.strip(), val.strip(), ttl_seconds=None)
        await update.message.reply_text(f"Saved permanently: <code>{key.strip().lower()}</code>", parse_mode=ParseMode.HTML)
        return
    ctx_snapshot = _build_context_snapshot(update, db, bot=context.bot)
    executor: Layer2Executor = context.bot_data["executor"]
    result = await asyncio.to_thread(_run_two_layer_turn, f"Remember permanently: {raw}", ctx_snapshot, db, executor)
    reply = result.get("reply", "Saved.")
    await update.message.reply_text(markdown_to_telegram_html(reply), parse_mode=ParseMode.HTML)


async def cmd_forget(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not update.message or not update.effective_chat or not _is_authorized(update):
        return
    key = " ".join(context.args or []).strip()
    if not key:
        await update.message.reply_text("Usage: /forget <memory_key>")
        return
    db: Database = context.bot_data["db"]
    db.delete_memory(update.effective_chat.id, key)
    await update.message.reply_text(f"Forgot memory: <code>{key.lower()}</code>", parse_mode=ParseMode.HTML)


async def cmd_jobs(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not update.message or not update.effective_chat or not _is_authorized(update):
        return
    db: Database = context.bot_data["db"]
    jobs = db.list_scheduled_jobs(update.effective_chat.id)
    if not jobs:
        await update.message.reply_text("No active scheduled jobs in this chat.")
        return
    lines = ["**Scheduled Jobs**"]
    for j in jobs:
        iv = f"every {j['interval_seconds']}s" if j.get("interval_seconds") else "one-time"
        lines.append(f"• `#{j['id']}` **{j['title']}** — next: `{j['next_run_at']}` ({iv})")
    await update.message.reply_text(markdown_to_telegram_html("\n".join(lines)[:TELEGRAM_MAX_LEN]), parse_mode=ParseMode.HTML)


async def cmd_cancel_job(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not update.message or not update.effective_chat or not _is_authorized(update):
        return
    arg = " ".join(context.args or []).strip().lstrip("#")
    if not arg:
        await update.message.reply_text("Usage: /cancel_job <job_id>")
        return
    db: Database = context.bot_data["db"]
    ok = db.cancel_scheduled_job(update.effective_chat.id, job_id=int(arg) if arg.isdigit() else None, title="" if arg.isdigit() else arg)
    await update.message.reply_text("Cancelled job." if ok else "No matching pending job found.")


async def cmd_triggers(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not update.message or not update.effective_chat or not _is_authorized(update):
        return
    db: Database = context.bot_data["db"]
    trigs = db.list_event_triggers(update.effective_chat.id)
    if not trigs:
        await update.message.reply_text("No active event triggers in this chat.")
        return
    lines = ["**Event Triggers**"]
    for t in trigs:
        parts = []
        if t.get("filter_user_id") is not None:
            parts.append(f"user: `{t['filter_user_id']}`")
        if t.get("filter_text"):
            parts.append(f"filter: `{t['filter_text']}`")
        flt = f" ({', '.join(parts)})" if parts else ""
        lines.append(f"• `#{t['id']}` **{t['title']}** on `{t['event_type']}`{flt}")
    await update.message.reply_text(markdown_to_telegram_html("\n".join(lines)[:TELEGRAM_MAX_LEN]), parse_mode=ParseMode.HTML)



async def cmd_learn(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not update.message or not update.effective_chat or not _is_authorized(update):
        return
    chat_id = update.effective_chat.id
    db: Database = context.bot_data["db"]
    args = context.args or []
    sub = args[0].lower() if args else "status"

    if sub in {"on", "enable", "start"}:
        db.set_chat_settings(chat_id, learning_mode=True)
        await update.message.reply_text(
            "Learning mode is **ON** for this chat. I'll observe conversations without auto-saving anything.\n"
            "Run `/learn review` anytime to organize what I've seen into a reviewable draft.",
            parse_mode="Markdown",
        )
        return

    if sub in {"off", "disable", "stop"}:
        db.set_chat_settings(chat_id, learning_mode=False)
        await update.message.reply_text("Learning mode is OFF for this chat.")
        return

    if sub in {"review", "digest", "organize"}:
        msgs = db.get_messages_for_learning(chat_id, limit=100)
        if not msgs:
            await update.message.reply_text("No new messages to organize since the last review.")
            return
        await update.message.reply_text(f"Organizing {len(msgs)} observed message(s) into a draft for your review...")
        chat_title = getattr(update.effective_chat, "title", None) or "current chat"
        draft_data = await asyncio.to_thread(
            distill_conversation_to_draft, REPAIR_AI_BASE_URL or ROUTER_AI_BASE_URL or AI_BASE_URL, msgs, chat_title, REPAIR_AI_API_KEY or ROUTER_AI_API_KEY or AI_API_KEY, REPAIR_AI_MODEL or ROUTER_AI_MODEL or AI_MODEL
        )
        draft = db.create_learning_draft(
            chat_id,
            source_label=chat_title,
            summary=draft_data.get("summary", ""),
            draft_data=draft_data,
            created_by=update.effective_user.id if update.effective_user else None,
        )
        db.set_chat_settings(chat_id, last_learned_msg_id=msgs[-1]["message_id"])
        text = format_draft_for_review(draft)[:TELEGRAM_MAX_LEN]
        try:
            await update.message.reply_text(markdown_to_telegram_html(text), parse_mode=ParseMode.HTML)
        except Exception:
            await update.message.reply_text(text)
        return

    if sub == "drafts":
        drafts = db.list_learning_drafts(chat_id, status="pending", limit=10)
        if not drafts:
            await update.message.reply_text("No pending learning drafts.")
            return
        lines = ["**Pending Learning Drafts**"]
        for d in drafts:
            lines.append(f"• `#{d['id']}` ({d['source_label']}): {d['summary'][:120]}")
        lines.append("\nRun `/learn approve <id>` to save or `/learn reject <id>` to discard.")
        await update.message.reply_text(markdown_to_telegram_html("\n".join(lines)[:TELEGRAM_MAX_LEN]), parse_mode=ParseMode.HTML)
        return

    if sub == "approve" and len(args) >= 2 and args[1].lstrip("#").isdigit():
        did = int(args[1].lstrip("#"))
        draft = db.get_learning_draft(chat_id, did)
        if not draft:
            await update.message.reply_text(f"Draft #{did} not found.")
            return
        saved_n = apply_draft_to_memories(db, chat_id, draft)
        await update.message.reply_text(f"Approved Draft #{did} and saved {saved_n} item(s) to my knowledgebase.")
        return

    if sub == "reject" and len(args) >= 2 and args[1].lstrip("#").isdigit():
        did = int(args[1].lstrip("#"))
        ok = db.update_learning_draft_status(chat_id, did, "rejected")
        await update.message.reply_text(f"Discarded Draft #{did}." if ok else f"Draft #{did} not found.")
        return

    settings = db.get_chat_settings(chat_id, is_private=(update.effective_chat.type == ChatType.PRIVATE))
    unreviewed = len(db.get_messages_for_learning(chat_id, limit=100))
    pending = len(db.list_learning_drafts(chat_id, status="pending", limit=20))
    status_str = "ON" if settings.get("learning_mode") else "OFF"
    await update.message.reply_text(
        f"Learning mode: **{status_str}**\n"
        f"Unreviewed messages: `{unreviewed}` | Pending drafts: `{pending}`\n\n"
        "Commands:\n"
        "• `/learn on` / `/learn off`\n"
        "• `/learn review` — organize observed chat into a draft\n"
        "• `/learn drafts` | `/learn approve <id>` | `/learn reject <id>`",
        parse_mode="Markdown",
    )


async def cmd_delete_trigger(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not update.message or not update.effective_chat or not _is_authorized(update):
        return
    arg = " ".join(context.args or []).strip().lstrip("#")
    if not arg:
        await update.message.reply_text("Usage: /delete_trigger <trigger_id>")
        return
    db: Database = context.bot_data["db"]
    ok = db.delete_event_trigger(update.effective_chat.id, trigger_id=int(arg) if arg.isdigit() else None, title="" if arg.isdigit() else arg)
    await update.message.reply_text("Deleted trigger." if ok else "No matching trigger found.")




def _vision_tag_batch(
    db: Database,
    executor: Layer2Executor,
    pack_name: str = "",
    limit: int = 15,
    force_retag: bool = False,
    offset: int = 0,
    use_vision: bool = True,
) -> dict[str, Any]:
    """Download thumbnails for custom emojis and tag/retag them via any OpenAI-compatible vision endpoint."""
    lim = max(1, min(int(limit or 15), 40))
    off = max(0, int(offset or 0))
    if force_retag:
        pool = db.list_custom_emojis(pack_name=pack_name, limit=300)
        untagged = pool[off : off + lim]
    else:
        untagged = db.list_custom_emojis(pack_name=pack_name, only_untagged=True, limit=lim)
    if not untagged:
        return {"tagged": [], "remaining": 0, "pack_name": pack_name}

    packs_to_sync = {e["pack_name"] for e in untagged if not e.get("thumb_file_id") and e.get("pack_name")}
    for pname in packs_to_sync:
        try:
            executor.execute({"action": "add_emoji_pack", "pack": pname}, {"chat_id": 0})
        except Exception:
            logger.warning("Could not refresh pack thumbnails for %s", pname)
    if packs_to_sync:
        if force_retag:
            pool = db.list_custom_emojis(pack_name=pack_name, limit=300)
            untagged = pool[off : off + lim]
        else:
            untagged = db.list_custom_emojis(pack_name=pack_name, only_untagged=True, limit=lim)

    tagged: list[dict[str, Any]] = []
    for e in untagged:
        img_bytes = None
        if use_vision:
            thumb_fid = e.get("thumb_file_id") or ""
            if thumb_fid:
                img_bytes, _fname, dl_err = executor._download_telegram_file(thumb_fid)
                if dl_err:
                    logger.warning("Thumb download failed for emoji #%s: %s", e["id"], dl_err)
                    img_bytes = None
        tag, desc = vision_tag_emoji(
            img_bytes if use_vision else None,
            fallback_emoji=e.get("fallback_emoji") or "",
            pack_name=e.get("pack_name") or "",
            base_url=REPAIR_AI_BASE_URL or ROUTER_AI_BASE_URL or AI_BASE_URL,
            api_key=REPAIR_AI_API_KEY or ROUTER_AI_API_KEY or AI_API_KEY,
            model=REPAIR_AI_MODEL or ROUTER_AI_MODEL or AI_MODEL,
            trainer_url=DAZ_TRAINER_URL if use_vision else "",
            vision_base_url=VISION_BASE_URL if use_vision else "",
            vision_api_key=VISION_API_KEY if use_vision else "",
            vision_model=VISION_MODEL if use_vision else "",
        )
        updated = db.tag_custom_emoji(e["id"], tag, description=desc)
        if updated:
            tagged.append(updated)

    remaining = len(db.list_custom_emojis(pack_name=pack_name, only_untagged=True, limit=300))
    return {"tagged": tagged, "remaining": remaining, "pack_name": pack_name}


async def cmd_public(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not update.message or not update.effective_chat or not _is_authorized(update):
        return
    db: Database = context.bot_data["db"]
    arg = " ".join(context.args or []).strip().lower()
    chat_id = update.effective_chat.id
    if arg in {"on", "all", "everyone", "open", "true", "1", "yes"}:
        db.set_chat_settings(chat_id, allowed_user_id=-1)
        await update.message.reply_text("Public mode ON: everyone in this group can talk to Daz now (when addressed).")
    elif arg in {"off", "owner", "private", "false", "0", "no"}:
        db.set_chat_settings(chat_id, clear_allowed_user=True)
        await update.message.reply_text("Public mode OFF: back to owner-only mode in this group.")
    else:
        cur = db.get_chat_settings(chat_id, is_private=(update.effective_chat.type == ChatType.PRIVATE))
        state = "ON (everyone)" if cur.get("allowed_user_id") == -1 else "OFF (owner-only)"
        await update.message.reply_text(f"Public mode is currently {state}. Use /public on or /public off.")


async def cmd_analyze(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not update.message or not _is_authorized(update):
        return
    executor: Layer2Executor = context.bot_data["executor"]
    msg = update.effective_message
    reply_msg = msg.reply_to_message if msg else None
    file_id = (
        _extract_image_file_id(msg)
        or _extract_image_file_id(reply_msg)
        or executor._last_photo_by_chat.get(update.effective_chat.id, "")
    )
    if not file_id:
        await msg.reply_text("Reply to a photo (or send one with caption) using `/analyze [question]`.", parse_mode=ParseMode.MARKDOWN)
        return
    prompt = " ".join(context.args or []).strip() or "Describe this image clearly and concisely."
    await msg.reply_text("Analyzing image...")
    res = await asyncio.to_thread(
        executor.execute,
        {"action": "analyze_image", "file_id": file_id, "prompt": prompt},
        {"chat_id": update.effective_chat.id, "photo_file_id": file_id},
    )
    if not res.get("ok"):
        await msg.reply_text(f"Couldn't analyze image: {res.get('error')}")
        return
    analysis = (res.get("result") or {}).get("analysis") or "No analysis returned."
    await msg.reply_text(markdown_to_telegram_html(analysis[:3900]), parse_mode=ParseMode.HTML)


def _fmt_emoji_html(item: dict[str, Any]) -> str:
    import html as _html
    fb = _html.escape(str(item.get("fallback_emoji") or "✨"))
    cid = str(item.get("custom_emoji_id") or "").strip()
    if cid.isdigit():
        return f'<tg-emoji emoji-id="{cid}">{fb}</tg-emoji>'
    return fb


def _fmt_tagged_line_html(item: dict[str, Any]) -> str:
    import html as _html
    desc_preview = (item.get("description") or "").replace("`", "").strip()[:60]
    desc_html = f" <i>({_html.escape(desc_preview)})</i>" if desc_preview else ""
    tag_html = _html.escape(str(item.get("tag") or "custom"))
    return f"• <code>#{item['id']}</code> {_fmt_emoji_html(item)} → <b><code>{tag_html}</code></b>{desc_html}"


async def cmd_emoji(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not update.message or not _is_authorized(update):
        return
    db: Database = context.bot_data["db"]
    executor: Layer2Executor = context.bot_data["executor"]
    args = context.args or []
    sub = args[0].lower() if args else "list"

    if sub in {"addpack", "add", "pack"} and len(args) >= 2:
        pack_arg = args[1].strip()
        res = await asyncio.to_thread(executor.execute, {"action": "add_emoji_pack", "pack": pack_arg}, {"chat_id": update.effective_chat.id})
        if not res.get("ok"):
            await update.message.reply_text(f"Couldn't add pack: {res.get('error')}")
            return
        r = res["result"]
        import html as _html
        preview = " ".join(f"<code>#{e['id']}</code>{_fmt_emoji_html(e)}" for e in r["emojis"][:20])
        pack_esc = _html.escape(str(r["pack_name"]))
        text = (
            f"Saved <b>{r['saved_count']}</b> custom emoji(s) from <code>{pack_esc}</code>.\n"
            f"{preview}\n\n"
            "Tag any emoji with <code>/emoji tag &lt;id&gt; &lt;meaning&gt;</code> — I'll turn it into a one-word meaning."
        )
        await update.message.reply_text(text, parse_mode=ParseMode.HTML)
        if len(args) >= 3 and args[2].lower() in {"autotag", "vision", "auto"}:
            vt = await asyncio.to_thread(_vision_tag_batch, db, executor, r["pack_name"], 15)
            tagged = vt.get("tagged") or []
            if tagged:
                vlines = [f"Auto-tagged <b>{len(tagged)}</b> emoji(s):"] + [
                    _fmt_tagged_line_html(item) for item in tagged[:20]
                ]
                if vt.get("remaining", 0) > 0:
                    vlines.append(f"\n{vt['remaining']} left. Run <code>/emoji autotag {pack_esc}</code> for more.")
                await update.message.reply_text("\n".join(vlines), parse_mode=ParseMode.HTML)
        return

    if sub == "reset":
        pack_filter = args[1].strip() if len(args) >= 2 else ""
        cleared = db.reset_custom_emoji_tags(pack_filter)
        target_label = f"`{pack_filter}`" if pack_filter else "all packs"
        await update.message.reply_text(
            markdown_to_telegram_html(
                f"Reset **{cleared}** tag(s) in {target_label}. Run `/emoji autotag {pack_filter}` to start fresh from the first emoji."
            ),
            parse_mode=ParseMode.HTML,
        )
        return

    if sub in {"retag", "override"}:
        pack_filter = ""
        limit = 15
        for tok in args[1:]:
            if tok.isdigit():
                limit = int(tok)
            elif tok.lower() in {"vision", "text", "unicode"}:
                continue
            elif not pack_filter:
                pack_filter = tok.strip()
        use_vis = not any(t.lower() in {"text", "unicode"} for t in args[1:])
        await update.message.reply_text(f"Re-tagging first {limit} emoji(s) with {'vision' if use_vis else 'Unicode text'} (overriding existing tags)...")
        res = await asyncio.to_thread(_vision_tag_batch, db, executor, pack_filter, limit, True, 0, use_vis)
        tagged = res.get("tagged") or []
        if not tagged:
            await update.message.reply_text("No emojis found to re-tag.")
            return
        lines = [f"Re-tagged <b>{len(tagged)}</b> custom emoji(s):"]
        for item in tagged[:25]:
            lines.append(_fmt_tagged_line_html(item))
        await update.message.reply_text("\n".join(lines), parse_mode=ParseMode.HTML)
        return

    if sub in {"autotag", "vision", "visiontag"}:
        pack_filter = ""
        limit = 15
        for tok in args[1:]:
            if tok.isdigit():
                limit = int(tok)
            elif tok.lower() in {"vision", "text", "unicode"}:
                continue
            elif not pack_filter:
                pack_filter = tok.strip()
        use_vis = not any(t.lower() in {"text", "unicode"} for t in args[1:])
        await update.message.reply_text(f"Running {'vision' if use_vis else 'Unicode text'} auto-tagging on untagged emojis...")
        res = await asyncio.to_thread(_vision_tag_batch, db, executor, pack_filter, limit, False, 0, use_vis)
        tagged = res.get("tagged") or []
        if not tagged:
            await update.message.reply_text("No untagged emojis left to tag.")
            return
        lines = [f"Auto-tagged <b>{len(tagged)}</b> custom emoji(s):"]
        for item in tagged[:25]:
            lines.append(_fmt_tagged_line_html(item))
        if res.get("remaining", 0) > 0:
            import html as _html
            pf = _html.escape(pack_filter)
            lines.append(f"\n{res['remaining']} untagged left. Run <code>/emoji autotag {pf}</code> again for the next batch.")
        await update.message.reply_text("\n".join(lines), parse_mode=ParseMode.HTML)
        return

    if sub == "tag" and len(args) >= 3:
        ref = args[1].strip().lstrip("#")
        meaning = " ".join(args[2:]).strip()
        items = db.list_custom_emojis(limit=300)
        matched = next((e for e in items if str(e["id"]) == ref or e["custom_emoji_id"] == ref), None)
        fb = matched["fallback_emoji"] if matched else ""
        one_word = await asyncio.to_thread(distill_emoji_tag, REPAIR_AI_BASE_URL or ROUTER_AI_BASE_URL or AI_BASE_URL, meaning, fb, REPAIR_AI_API_KEY or ROUTER_AI_API_KEY or AI_API_KEY, REPAIR_AI_MODEL or ROUTER_AI_MODEL or AI_MODEL)
        updated = db.tag_custom_emoji(ref, one_word, description=meaning)
        if not updated:
            await update.message.reply_text(f"Couldn't find custom emoji `#{ref}`.", parse_mode="Markdown")
            return
        import html as _html
        await update.message.reply_text(
            f"Tagged <code>#{updated['id']}</code> {_fmt_emoji_html(updated)} as <b><code>{_html.escape(str(updated['tag']))}</code></b>.",
            parse_mode=ParseMode.HTML,
        )
        return

    if sub in {"remove", "delete", "rm"} and len(args) >= 2:
        import html as _html
        ref = args[1].strip().lstrip("#")
        pool = db.list_custom_emojis(limit=300)
        matched = next((e for e in pool if str(e["id"]) == ref or str(e.get("custom_emoji_id")) == ref), None)
        ok = db.delete_custom_emoji(args[1])
        if ok and matched:
            tag_html = _html.escape(str(matched.get("tag") or "untagged"))
            await update.message.reply_text(
                f"Removed <code>#{matched['id']}</code> {_fmt_emoji_html(matched)} (<code>{tag_html}</code>).",
                parse_mode=ParseMode.HTML,
            )
        else:
            await update.message.reply_text("Removed custom emoji." if ok else "Custom emoji not found.")
        return

    pack_filter = args[1].strip() if sub == "list" and len(args) >= 2 else ""
    items = db.list_custom_emojis(pack_name=pack_filter, limit=60)
    if not items:
        await update.message.reply_text(
            "No custom emojis saved yet.\n"
            "Use `/emoji addpack <link>` to import a pack, then `/emoji tag <id> <meaning>`.",
            parse_mode="Markdown",
        )
        return
    import html as _html
    lines = [f"<b>Saved Custom Emojis ({len(items)})</b>"]
    for e in items[:40]:
        tag_lbl = f"<code>{_html.escape(str(e['tag']))}</code>" if e.get("tag") else "<i>untagged</i>"
        pack_lbl = _html.escape(str(e.get("pack_name") or ""))
        lines.append(f"• <code>#{e['id']}</code> {_fmt_emoji_html(e)} — {tag_lbl} (<code>{pack_lbl}</code>)")
    chunk_lines: list[str] = []
    chunk_len = 0
    for ln in lines:
        if chunk_lines and chunk_len + len(ln) + 1 > 3800:
            await update.message.reply_text("\n".join(chunk_lines), parse_mode=ParseMode.HTML)
            chunk_lines = []
            chunk_len = 0
        chunk_lines.append(ln)
        chunk_len += len(ln) + 1
    if chunk_lines:
        await update.message.reply_text("\n".join(chunk_lines), parse_mode=ParseMode.HTML)


def _run_two_layer_turn(user_text: str, ctx_snapshot: dict, db: Database, executor: Layer2Executor, on_ack: Any = None, on_typing: Any = None) -> dict:
    chat_id = ctx_snapshot["chat_id"]
    query_with_reply = f"{user_text} {ctx_snapshot.get('reply_text', '')}".strip()
    all_saved = db.list_saved_commands()
    saved = filter_dynamic_items(
        query_with_reply,
        all_saved,
        text_fn=lambda c: f"{c.get('trigger', '')} {c.get('method', '')} {c.get('description', '')}",
        intent_keywords={"command", "commands", "saved", "run", "export", "methods"},
        max_when_relevant=8,
        max_when_idle=3,
    )
    history = db.get_chat_history(chat_id, limit=6, max_age_minutes=30)
    all_memories = db.list_memories(chat_id)
    memories = select_relevant_memories(query_with_reply, all_memories, max_items=12)
    custom_emojis = db.list_custom_emojis(only_tagged=True, limit=30)
    sender_label = ctx_snapshot.get("sender_name") or ctx_snapshot.get("sender_username") or "User"
    user_role = f"User ({sender_label})" if ctx_snapshot.get("chat_type") in ("group", "supergroup") else "User" 

    # Single source of truth: load enabled actions + versioned CORE/SKILLS prompts from Neon before EVERY LLM call
    registry_rows = db.list_actions_registry(enabled_only=True)
    allowed_actions = [r["action_name"] for r in registry_rows]
    core_prompt_row = db.get_active_prompt("core")
    skills_prompt_row = db.get_active_prompt("skills")
    core_prompt_text = (core_prompt_row or {}).get("content") or DEFAULT_CORE_PROMPT
    skills_prompt_text = (skills_prompt_row or {}).get("content") or DEFAULT_SKILLS_PROMPT

    router_history = strip_poisoned_refusals(history)
    prompt = build_layer1_prompt(
        user_text,
        ctx_snapshot,
        saved,
        router_history,
        memories=memories,
        custom_emojis=custom_emojis,
        allowed_actions=allowed_actions,
        core_prompt=core_prompt_text,
        skills_prompt=skills_prompt_text,
    )
    _norm_ping = re.sub(r"[^a-z0-9\s]+", " ", (user_text or "").lower()).strip()
    _ping_words = _norm_ping.split()
    _is_casual_ping = (
        bool(ctx_snapshot.get("directly_addressed"))
        and not ctx_snapshot.get("reply_to_message")
        and not ctx_snapshot.get("has_photo")
        and 1 <= len(_ping_words) <= 4
        and "?" not in (user_text or "")
        and not (user_text or "").strip().startswith("/")
        and all(w in {
            "daz", "hi", "hey", "hii", "hiii", "heyy", "yo", "sup", "hello", "bro", "bruh",
            "gm", "gn", "morning", "night", "lol", "lmao", "fr", "real", "ok", "okay", "k",
            "bye", "cya", "thx", "thanks", "ty", "nice", "cool", "wyd", "wsg", "hru", "alive",
            "here", "nah", "yea", "yeah", "yep", "nope", "same", "true", "mood", "w", "l",
        } for w in _ping_words)
    )
    if _is_casual_ping:
        _fast_reply = format_chat_reply(
            AI_BASE_URL or REPAIR_AI_BASE_URL or ROUTER_AI_BASE_URL,
            user_text,
            {"action": "chat", "intent": "casual greeting/banter"},
            history=router_history,
            memories=memories,
            api_key=AI_API_KEY or REPAIR_AI_API_KEY or ROUTER_AI_API_KEY,
            model=AI_MODEL or REPAIR_AI_MODEL or ROUTER_AI_MODEL,
            custom_emojis=custom_emojis,
            live_chat_window=ctx_snapshot.get("live_chat_window"),
            speaker={
                "name": ctx_snapshot.get("sender_name") or "",
                "username": ctx_snapshot.get("sender_username") or "",
                "user_id": ctx_snapshot.get("sender_id"),
            },
        )
        if _fast_reply:
            logger.info("Fast single-hop chat path used (reply_len=%d)", len(_fast_reply))
            db.append_chat_history(chat_id, user_role, user_text)
            db.append_chat_history(chat_id, "Assistant", _fast_reply)
            return {"reply": _fast_reply, "is_chat": True}

    raw_decision = _call_router_ai(prompt)
    decision = parse_json_decision(raw_decision)
    decision = repair_false_refusal_decision(user_text, decision, ctx_snapshot)

    # Python-side transparent lookup if router ever emits lookup_method directly
    if decision.get("action") == "lookup_method":
        lookup_res = executor.execute(decision, ctx_snapshot)
        docs = lookup_res.get("docs") or []
        if docs:
            registry_rows = db.list_actions_registry(enabled_only=True)
            allowed_actions = [r["action_name"] for r in registry_rows]
            prompt2 = build_layer1_prompt(
                user_text,
                ctx_snapshot,
                saved,
                router_history,
                memories=memories,
                extra_docs=docs,
                custom_emojis=custom_emojis,
                allowed_actions=allowed_actions,
                core_prompt=core_prompt_text,
                skills_prompt=skills_prompt_text,
            )
            raw2 = _call_router_ai(prompt2)
            decision = parse_json_decision(raw2)
            decision = repair_false_refusal_decision(user_text, decision, ctx_snapshot)
        else:
            return {"reply": format_execution_reply(ROUTER_AI_BASE_URL or AI_BASE_URL, user_text, {"ok": False, "action": "lookup_bot_api", "query": decision.get("query", ""), "error": "No matching Bot API method found"}, api_key=ROUTER_AI_API_KEY or AI_API_KEY, model=ROUTER_AI_MODEL or AI_MODEL)}

    # Refusal guard: if router says can't/cannot/not able while the requested action is enabled in actions_registry, retry with SYSTEM OVERRIDE
    if decision.get("action") in ("chat", "ignore") and is_refusal_text(str(decision.get("reply") or "")):
        guard_action = find_registry_action_for_refusal(user_text, allowed_actions, ctx_snapshot)
        if guard_action:
            logger.warning("Refusal guard triggered for enabled action=%s; retrying with system override", guard_action)
            override_msg = (
                f"Your previous draft refused this request, but `{guard_action}` IS enabled in actions_registry. "
                f"Do NOT refuse or say you can't/cannot/are not able. Output the JSON to execute `{guard_action}` now."
            )
            retry_prompt = build_layer1_prompt(
                user_text,
                ctx_snapshot,
                saved,
                router_history,
                memories=memories,
                custom_emojis=custom_emojis,
                allowed_actions=allowed_actions,
                core_prompt=core_prompt_text,
                skills_prompt=skills_prompt_text,
                system_override=override_msg,
            )
            raw_retry = _call_router_ai(retry_prompt)
            decision = parse_json_decision(raw_retry)
            decision = repair_false_refusal_decision(user_text, decision, ctx_snapshot)

    if on_typing and str(decision.get("action") or "").strip().lower() != "ignore":
        try:
            on_typing()
        except Exception:
            pass
    logger.info(
        "Layer1 decision action=%s method=%s addressed=%s router=%s allowed=%d reason=%s",
        decision.get("action"),
        decision.get("method"),
        ctx_snapshot.get("directly_addressed"),
        "dedicated" if ROUTER_AI_BASE_URL != AI_BASE_URL else "shared",
        len(allowed_actions),
        str(decision.get("reason") or "")[:80],
    )

    if decision.get("action") == "ignore":
        if ctx_snapshot.get("directly_addressed"):
            logger.info("Overriding router ignore on directly_addressed message -> chat")
            decision = {"action": "chat", "intent": user_text, "reply": ""}
        else:
            return {"ignore": True}

    if decision.get("action") == "chat":
        react_emoji = str(decision.get("react_emoji") or "").strip()
        if react_emoji and ctx_snapshot.get("current_message_id"):
            threading.Thread(
                target=executor.execute,
                args=(
                    {
                        "action": "tg_api",
                        "method": "setMessageReaction",
                        "params": {"message_id": ctx_snapshot["current_message_id"], "reaction": react_emoji},
                    },
                    ctx_snapshot,
                ),
                daemon=True,
            ).start()
        _draft_reply = str(decision.get("reply") or "").strip()
        _identity_leak = bool(re.search(r"\b(?:muse|nemotron|nvidia|meta\s+(?:built|model|ai)|i\s+am\s+(?:an?\s+)?(?:ai|llm|language\s+model)|built\s+by\s+(?:meta|nvidia|openai|google|anthropic))\b", _draft_reply, re.I))
        _force_fast = SINGLE_MODEL_FAST in {"1", "true", "yes", "on"}
        _use_writer = (not _draft_reply) or _identity_leak
        if _use_writer:
            reply = format_chat_reply(
                AI_BASE_URL or REPAIR_AI_BASE_URL,
                user_text,
                decision,
                history=history,
                memories=memories,
                api_key=AI_API_KEY or REPAIR_AI_API_KEY,
                model=AI_MODEL or REPAIR_AI_MODEL,
                custom_emojis=custom_emojis,
                live_chat_window=ctx_snapshot.get("live_chat_window"),
                speaker={
                    "name": ctx_snapshot.get("sender_name") or "",
                    "username": ctx_snapshot.get("sender_username") or "",
                    "user_id": ctx_snapshot.get("sender_id"),
                },
            )
        else:
            reply = str(decision.get("reply") or "").strip()
        if reply and is_refusal_text(reply):
            guard_action = find_registry_action_for_refusal(user_text, allowed_actions, ctx_snapshot)
            if guard_action and guard_action not in ("chat", "ignore"):
                logger.warning("Chat refusal guard caught refusal for enabled action=%s; retrying writer", guard_action)
                retry_decision = {
                    **decision,
                    "intent": f"SYSTEM OVERRIDE: `{guard_action}` IS enabled in actions_registry. Do NOT say you can't/cannot/are not able. Fulfill the request directly.",
                    "reply": "",
                }
                retried = format_chat_reply(
                    REPAIR_AI_BASE_URL or ROUTER_AI_BASE_URL or AI_BASE_URL,
                    user_text,
                    retry_decision,
                    history=router_history,
                    memories=memories,
                    api_key=REPAIR_AI_API_KEY or ROUTER_AI_API_KEY or AI_API_KEY,
                    model=REPAIR_AI_MODEL or ROUTER_AI_MODEL or AI_MODEL,
                    custom_emojis=custom_emojis,
                )
                if retried and not is_refusal_text(retried):
                    reply = retried
        if not reply:
            logger.warning("Layer1 chat decision yielded empty reply (raw_len=%d)", len(raw_decision))
            return {"ignore": True}
        db.append_chat_history(chat_id, user_role, user_text)
        db.append_chat_history(chat_id, "Assistant", reply)
        out: dict[str, Any] = {"reply": reply, "is_chat": True}
        if isinstance(decision.get("reply_to_message_id"), int):
            out["reply_to_message_id"] = decision["reply_to_message_id"]
        eph = executor._extract_ephemeral_seconds(decision)
        if eph:
            out["ephemeral_seconds"] = eph
        eph_uid = decision.get("ephemeral_user_id") or decision.get("receiver_user_id") or (
            (decision.get("ephemeral_message_parameters") or {}).get("receiver_user_id")
            if isinstance(decision.get("ephemeral_message_parameters"), dict) else None
        )
        if not eph_uid and decision.get("ephemeral") is True:
            eph_uid = "SENDER"
        if eph_uid:
            out["ephemeral_user_id"] = eph_uid
        return out

    if decision.get("action") == "review_learning":
        msgs = db.get_messages_for_learning(chat_id, limit=100)
        if not msgs:
            return {"reply": format_execution_reply(ROUTER_AI_BASE_URL or AI_BASE_URL, user_text, {"ok": True, "action": "learn_review", "new_messages": 0, "note": "No new observed messages yet"}, api_key=ROUTER_AI_API_KEY or AI_API_KEY, model=ROUTER_AI_MODEL or AI_MODEL)}
        draft_data = distill_conversation_to_draft(REPAIR_AI_BASE_URL or ROUTER_AI_BASE_URL or AI_BASE_URL, msgs, "current chat", REPAIR_AI_API_KEY or ROUTER_AI_API_KEY or AI_API_KEY, REPAIR_AI_MODEL or ROUTER_AI_MODEL or AI_MODEL)
        draft = db.create_learning_draft(
            chat_id,
            source_label="current chat",
            summary=draft_data.get("summary", ""),
            draft_data=draft_data,
            created_by=ctx_snapshot.get("sender_id"),
        )
        db.set_chat_settings(chat_id, last_learned_msg_id=msgs[-1]["message_id"])
        return {"reply": format_draft_for_review(draft)}

    if decision.get('action') == 'tag_emoji' and decision.get('meaning') and not decision.get('tag'):
        decision['tag'] = distill_emoji_tag(REPAIR_AI_BASE_URL or ROUTER_AI_BASE_URL or AI_BASE_URL, str(decision.get('meaning')), '', REPAIR_AI_API_KEY or ROUTER_AI_API_KEY or AI_API_KEY, REPAIR_AI_MODEL or ROUTER_AI_MODEL or AI_MODEL)
    # Send a quick first message ONLY when executing a real multi-step/heavy task AND the LLM provided a natural `ack`
    _HEAVY_ACTIONS = {"batch", "multi", "analyze_image", "analyze_profile_photo", "add_emoji_pack", "review_learning", "send_file", "export_methods", "search_archive"}
    _llm_ack = str(decision.get("ack") or "").strip()
    if on_ack and ctx_snapshot.get("directly_addressed", True) and str(decision.get("action") or "").strip() in _HEAVY_ACTIONS and _llm_ack:
        try:
            on_ack(_llm_ack)
        except Exception as _ack_exc:
            logger.debug("on_ack skipped: %s", _ack_exc)
    exec_res = executor.execute(decision, ctx_snapshot)
    # Autonomous self-repair loop: if an action fails, let the router inspect the exact error and retry (or use sandbox_run) up to 2 times
    _MAX_RETRIES = 3
    _retry_idx = 0
    _orig_action = str(exec_res.get("method") or exec_res.get("action") or decision.get("action") or "?")
    _orig_is_sandbox = str(decision.get("action") or "").strip() == "sandbox_run"
    _orig_err = str(exec_res.get("error") or exec_res.get("stderr") or "")[:600]
    _sbx_diag_used = False
    _sbx_diag_note = ""
    _attempt_trail: list[str] = []
    _seen_payloads: set[str] = set()
    _disc_id = f"rep_{os.urandom(4).hex()}"
    _disc_msgs: list[dict[str, Any]] = []
    _sbx_sec = os.getenv("SANDBOX_SECRET", "").strip() or os.getenv("DAZ_SECRET", "").strip()

    def _push_disc(status: str, ok_flag: bool) -> None:
        if not (DAZ_TRAINER_URL and _sbx_sec and _disc_msgs):
            return
        _payload = {
            "kind": "discussion",
            "discussion_id": _disc_id,
            "status": status,
            "ok": ok_flag,
            "failed_action": _orig_action,
            "repair_ai_name": REPAIR_AI_NAME,
            "repair_ai_model": REPAIR_AI_MODEL,
            "user_request": str(user_text or "")[:220],
            "error": _orig_err[:400],
            "retries": _retry_idx,
            "messages": [dict(m) for m in _disc_msgs[-20:]],
        }
        _url = f"{DAZ_TRAINER_URL.rstrip('/')}/activity/log"
        _hdr = {"Authorization": f"Bearer {_sbx_sec}"}
        def _send() -> None:
            try:
                requests.post(_url, json=_payload, headers=_hdr, timeout=4)
            except Exception:
                pass
        threading.Thread(target=_send, daemon=True).start()

    try:
        _seen_payloads.add(json.dumps(decision, sort_keys=True, ensure_ascii=False))
    except Exception:
        pass
    while (
        not exec_res.get("ok")
        and _retry_idx < _MAX_RETRIES
        and str(decision.get("action") or "").strip() not in {"chat", "ignore"}
    ):
        _retry_idx += 1
        _err_txt = str(exec_res.get("error") or exec_res.get("stderr") or "Unknown error")[:800]
        _cur_action = str(exec_res.get("method") or exec_res.get("action") or "?")
        _failed_json = json.dumps(decision, ensure_ascii=False)[:1200]
        _lessons_block = ""
        try:
            if DAZ_TRAINER_URL:
                _lr = requests.get(
                    f"{DAZ_TRAINER_URL.rstrip('/')}/activity/lessons",
                    params={"action": _orig_action, "error": _err_txt[:220]},
                    timeout=3,
                )
                if _lr.status_code == 200:
                    _ls = (_lr.json() or {}).get("lessons") or []
                    if _ls:
                        _lessons_block = "PAST VERIFIED FIXES (highest match first — reuse if relevant):\n" + "\n".join(
                            f"- [{l.get('category','other')}] {l.get('action')} ({l.get('success_pct',100)}% ok, {l.get('hits',1)}×): when '{l.get('error_pattern')}' -> {l.get('fix')}"
                            for l in _ls[:5]
                        ) + "\n"
        except Exception:
            pass
        _trail_block = (
            "PRIOR ATTEMPTS THIS TURN:\n" + "\n".join(f"- {t}" for t in _attempt_trail[-4:]) + "\n"
            if _attempt_trail else ""
        )
        _diag_block = f"SANDBOX DIAGNOSTIC OUTPUT:\n{_sbx_diag_note}\n" if _sbx_diag_note else ""

        # Turn A: Daz reports the failure in the discussion thread
        _daz_msg = (
            f"**Retry #{_retry_idx}** — `{_cur_action}` failed.\n"
            f"Error: `{_err_txt[:360]}`"
            + (f"\n```\n{_sbx_diag_note[:380]}\n```" if _sbx_diag_note else "")
        )
        _disc_msgs.append({"role": "daz", "speaker": "Daz", "text": _daz_msg})
        _push_disc("in_progress", False)

        # Turn B: Repair AI analyzes & discusses the fix with Daz
        _advisor_note = ""
        try:
            from layer1 import call_llm as _repair_llm, parse_json_decision as _parse_repair
            _advise_prompt = (
                f"You are {REPAIR_AI_NAME}, Daz's autonomous debugging partner.\n"
                "Briefly discuss this failure WITH Daz (concise Markdown, max 140 words):\n"
                "1) Root cause\n2) Exact fix strategy (or suggest `sandbox_run` if data must be inspected/fetched)\n3) What NOT to repeat\n"
                f"USER REQUEST: {user_text[:300]}\n"
                f"ORIGINAL ACTION: {_orig_action}\n"
                f"FAILED PAYLOAD: {_failed_json}\n"
                f"EXACT ERROR: {_err_txt}\n"
                f"{_trail_block}{_diag_block}{_lessons_block}"
                "Reply conversationally to Daz in Markdown:"
            )
            _raw_advice, _used_repair_model = _call_repair_ai(_advise_prompt, timeout=12)
            _advisor_note = str(_raw_advice or "").strip()[:1400]
            if _advisor_note:
                _disc_msgs.append({
                    "role": "repair_ai",
                    "speaker": f"{REPAIR_AI_NAME} ({_used_repair_model})",
                    "text": _advisor_note,
                })
                _push_disc("in_progress", False)
        except Exception as _adv_exc:
            logger.warning("Repair AI advice failed: %s", _adv_exc)
            _disc_msgs.append({
                "role": "result",
                "ok": False,
                "text": f"{REPAIR_AI_NAME} (`{REPAIR_AI_MODEL}`) unavailable: `{str(_adv_exc)[:220]}`",
            })
            _push_disc("in_progress", False)

        # Turn C: Daz synthesizes the Repair AI's advice into one concrete JSON action
        _repair_prompt = (
            "You are Daz's autonomous self-repair engine (v4). Using your debugging partner's advice below, "
            "output ONLY a single valid JSON action to retry.\n"
            "Rules:\n"
            "- You may emit `tg_api`, `sandbox_run`, `multi`, or any action in ALLOWED_ACTIONS.\n"
            "- Do NOT repeat a previously failed payload verbatim.\n"
            "- If you need to inspect/fetch/convert data first, emit `{\"action\": \"sandbox_run\", \"command\": \"<shell cmd>\"}` (ALWAYS include non-empty `command` or `code`).\n"
            "- For `sendRichMessage` media blocks use `{type: T, T: {type: T, media: '<url_or_file_id>'}}` where T is photo/video/animation/document/audio. `slideshow` only accepts photo/video/animation children.\n"
            "- Only emit `chat` if the error is genuinely unrecoverable.\n"
            f"USER REQUEST: {user_text[:400]}\n"
            f"ORIGINAL ACTION: {_orig_action}" + (f" | ORIGINAL ERROR: {_orig_err}" if _retry_idx > 1 and _orig_err else "") + "\n"
            f"FAILED ACTION ({_retry_idx}/{_MAX_RETRIES}): {_failed_json}\n"
            f"EXACT ERROR: {_err_txt}\n"
            f"{_trail_block}"
            f"{_diag_block}"
            f"{_lessons_block}"
            + (f"PARTNER ({REPAIR_AI_NAME}) ADVICE:\n{_advisor_note}\n" if _advisor_note else "") +
            "Output ONLY raw JSON:"
        )
        try:
            from layer1 import call_llm as _repair_llm, parse_json_decision as _parse_repair
            _raw_fix = _repair_llm(
                ROUTER_AI_BASE_URL or AI_BASE_URL,
                _repair_prompt,
                api_key=ROUTER_AI_API_KEY or AI_API_KEY,
                model=ROUTER_AI_MODEL or AI_MODEL,
                timeout=30,
            )
            _fixed_dec = _parse_repair(_raw_fix or "")
            if not isinstance(_fixed_dec, dict) or not _fixed_dec.get("action"):
                _disc_msgs.append({"role": "result", "ok": False, "text": "Stopped: could not parse a valid JSON retry action."})
                _push_disc("unresolved", False)
                break
            _next_act = str(_fixed_dec.get("method") or _fixed_dec.get("action") or "?").strip()
            if str(_fixed_dec.get("action")).strip() in {"chat", "ignore"}:
                _disc_msgs.append({"role": "daz", "speaker": "Daz", "text": "This looks unrecoverable automatically — replying to the user."})
                _push_disc("unresolved", False)
                break
            _sig = json.dumps(_fixed_dec, sort_keys=True, ensure_ascii=False)
            if _sig in _seen_payloads:
                logger.info("Self-repair aborted: LLM repeated identical payload (%s)", _next_act)
                _attempt_trail.append(f"#{_retry_idx} duplicate {_next_act} (aborted)")
                _disc_msgs.append({"role": "result", "ok": False, "text": f"Loop guard stopped duplicate `{_next_act}` payload."})
                _push_disc("unresolved", False)
                break
            _seen_payloads.add(_sig)
            _disc_msgs.append({
                "role": "daz",
                "speaker": "Daz",
                "text": f"Trying `{_next_act}`:\n```json\n{json.dumps(_fixed_dec, ensure_ascii=False)[:600]}\n```",
            })
            logger.info("Self-repair retry %d/%d: orig=%s cur=%s err=%s -> next=%s", _retry_idx, _MAX_RETRIES, _orig_action, _cur_action, _err_txt[:100], _next_act)
            decision = _fixed_dec
            exec_res = executor.execute(decision, ctx_snapshot)
            _step_ok = bool(exec_res.get("ok"))
            _attempt_trail.append(f"#{_retry_idx} {_cur_action} -> {_next_act} ({'ok' if _step_ok else 'fail'})")
            _fix_sum = _next_act + " " + json.dumps({k: v for k, v in _fixed_dec.items() if k not in {"action", "method"}}, ensure_ascii=False)[:140]
            _disc_msgs.append({
                "role": "result",
                "ok": _step_ok,
                "text": (
                    f"Attempt #{_retry_idx} (`{_next_act}`) **SUCCEEDED**"
                    if _step_ok else
                    f"Attempt #{_retry_idx} (`{_next_act}`) **FAILED**: `{str(exec_res.get('error') or exec_res.get('stderr') or '')[:220]}`"
                ),
            })
            try:
                if DAZ_TRAINER_URL and _sbx_sec:
                    requests.post(
                        f"{DAZ_TRAINER_URL.rstrip('/')}/activity/log",
                        json={
                            "kind": "repair",
                            "ok": _step_ok,
                            "retry": _retry_idx,
                            "discussion_id": _disc_id,
                            "failed_action": _orig_action,
                            "next_action": _next_act,
                            "fix_summary": _fix_sum,
                            "attempt_trail": _attempt_trail[-6:],
                            "error": (_orig_err or _err_txt)[:400],
                            "user_request": str(user_text or "")[:160],
                        },
                        headers={"Authorization": f"Bearer {_sbx_sec}"},
                        timeout=4,
                    )
            except Exception:
                pass
            if (
                _step_ok
                and not _orig_is_sandbox
                and not _sbx_diag_used
                and _retry_idx < _MAX_RETRIES
                and str(_fixed_dec.get("action") or "").strip() == "sandbox_run"
            ):
                _sbx_diag_used = True
                _sbx_diag_note = (
                    f"stdout: {str(exec_res.get('stdout') or '')[:900]}\n"
                    f"stderr: {str(exec_res.get('stderr') or '')[:300]}"
                ).strip()
                _push_disc("in_progress", False)
                exec_res = {"ok": False, "action": _orig_action, "error": f"Diagnostic sandbox_run finished; now execute the fixed {_orig_action} using the diagnostic output above."}
            else:
                _push_disc("resolved" if _step_ok else ("in_progress" if _retry_idx < _MAX_RETRIES else "unresolved"), _step_ok)
        except Exception as _rep_exc:
            logger.warning("Self-repair loop aborted: %s", _rep_exc)
            _disc_msgs.append({"role": "result", "ok": False, "text": f"Aborted: `{str(_rep_exc)[:200]}`"})
            _push_disc("unresolved", False)
            break
    if exec_res.get("method") == "export_methods" and exec_res.get("ok"):
        return {
            "reply": "Here is the list of all available and saved methods.",
            "file_content": exec_res["file_content"],
            "filename": exec_res["filename"],
        }
    if exec_res.get("method") == "send_file" and exec_res.get("ok"):
        caption = exec_res.get("caption") or f"Here's {exec_res['filename']}."
        db.append_chat_history(chat_id, user_role, user_text)
        db.append_chat_history(chat_id, "Assistant", caption)
        return {
            "reply": caption,
            "file_content": exec_res["file_content"],
            "filename": exec_res["filename"],
        }
    if exec_res.get("action") == "ignore":
        return {"ignore": True}
    if exec_res.get("action") == "chat":
        reply = str(exec_res.get("reply") or "").strip()
        if not reply:
            fallback_decision = {
                **decision,
                "action": "chat",
                "intent": decision.get("intent") or user_text,
            }
            reply = format_chat_reply(
                AI_BASE_URL or REPAIR_AI_BASE_URL or ROUTER_AI_BASE_URL,
                user_text,
                fallback_decision,
                history=history,
                memories=memories,
                api_key=AI_API_KEY or REPAIR_AI_API_KEY or ROUTER_AI_API_KEY,
                model=AI_MODEL or REPAIR_AI_MODEL or ROUTER_AI_MODEL,
                custom_emojis=custom_emojis,
                live_chat_window=ctx_snapshot.get("live_chat_window"),
                speaker={
                    "name": ctx_snapshot.get("sender_name") or "",
                    "username": ctx_snapshot.get("sender_username") or "",
                    "user_id": ctx_snapshot.get("sender_id"),
                },
            )
        if not reply:
            logger.warning("Layer2 fallback chat yielded empty reply (original action=%r)", decision.get("action"))
            return {"ignore": True}
        db.append_chat_history(chat_id, user_role, user_text)
        db.append_chat_history(chat_id, "Assistant", reply)
        return {"reply": reply, "is_chat": True}

    if not ctx_snapshot.get("directly_addressed", True) and exec_res.get("ok"):
        return {"ignore": True}

    reply = format_execution_reply(AI_BASE_URL or REPAIR_AI_BASE_URL, user_text, exec_res, api_key=AI_API_KEY or REPAIR_AI_API_KEY, model=AI_MODEL or REPAIR_AI_MODEL, custom_emojis=custom_emojis)
    if exec_res.get("ok"):
        db.append_chat_history(chat_id, user_role, user_text)
        db.append_chat_history(chat_id, "Assistant", reply)
    return {"reply": reply}


_RICH_TRIGGER_RE = re.compile(
    r"(<details\b|<tg-reference\b|<tg-math\b|\|\s*:?-{2,}:?\s*\||^\s*>>\s|^\s*>\s|^\s*\|.+\|.+\|\s*$|^\s*[-*]\s+\[[ xX]\]\s|^\s*#{1,3}\s+|^\s*[-*]\s+|^\s*\d+\.\s+)",
    re.MULTILINE,
)


def _should_use_rich_message(text: str) -> bool:
    s = (text or "").strip()
    if not s:
        return False
    # Always prefer Telegram native sendRichMessage for clean, consistent rendering (falls back to HTML if rejected)
    if os.getenv("SEND_RICH_ALWAYS", "true").strip().lower() not in {"0", "false", "no", "off"}:
        return True
    if len(s) > 260:
        return True
    return bool(_RICH_TRIGGER_RE.search(s))


def _normalize_inline_tables(text: str) -> str:
    """Split single-line collapsed Markdown tables (`... | H1 | H2 | |---|---| | A | B |`) onto real rows."""
    s = text or ""
    if re.search(r"\|\s*:?-{2,}:?\s*\|", s):
        # Insert newline before opening table pipe if preceded by plain intro text
        s = re.sub(r"([^\n|])\s+(\|[^\n|]+\|[^\n]+\|\s*\|\s*:?-{2,})", r"\1\n\n\2", s)
        # Split adjacent row boundaries `| |` onto separate lines
        s = re.sub(r"\|\s+\|", "|\n|", s)
    return s


def _to_rich_markdown(text: str) -> str:
    """Normalize inline Markdown tables and convert >> lines to native <details> blocks for sendRichMessage."""
    lines = _normalize_inline_tables(text).splitlines()
    out: list[str] = []
    i = 0
    while i < len(lines):
        stripped = lines[i].strip()
        if stripped.startswith(">> ") or stripped == ">>":
            block = []
            while i < len(lines) and (lines[i].strip().startswith(">> ") or lines[i].strip() == ">>"):
                s = lines[i].strip()
                block.append(s[3:] if s.startswith(">> ") else "")
                i += 1
            out.append("<details><summary>Details</summary>\n" + "\n".join(block) + "\n</details>")
            continue
        out.append(lines[i])
        i += 1
    return "\n".join(out)


async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    msg = update.effective_message
    chat = update.effective_chat
    user = update.effective_user
    if not msg or not chat:
        return
    if chat.type == ChatType.PRIVATE and not _is_authorized(update):
        return

    db: Database = context.bot_data["db"]
    if not _record_incoming_update(update, db):
        return

    if not user or user.is_bot:
        return

    text = (msg.text or msg.caption or "").strip()
    executor: Layer2Executor = context.bot_data["executor"]
    ev_ctx = {
        "chat_id": chat.id,
        "sender_id": user.id,
        "event_user_id": user.id,
        "event_username": f"@{user.username}" if user.username else "",
        "event_full_name": user.full_name or "there",
        "event_message_id": msg.message_id,
        "event_text": text,
        "message": _serialize_message_safe(msg),
    }
    _trig_res = await asyncio.to_thread(_run_matching_triggers, chat.id, "message", ev_ctx, db, executor)
    if isinstance(_trig_res, dict) and _trig_res.get("suppress"):
        return

    if not text:
        return

    # Temporary RAM-only context buffer (never persisted to Neon) — Daz sees every message for smart replies
    _buf = _LIVE_CHAT_BUFFER.setdefault(chat.id, _deque(maxlen=25))
    import time as _t_buf
    _buf.append({
        "message_id": msg.message_id,
        "ts_epoch": _t_buf.time(),
        "user_id": user.id,
        "username": f"@{user.username}" if user.username else "",
        "user": user.full_name or user.username or "User",
        "text": text[:300],
        "is_bot": bool(getattr(user, "is_bot", False)),
        "reply_to_id": msg.reply_to_message.message_id if msg.reply_to_message else None,
        "reply_to_user": (
            (msg.reply_to_message.from_user.full_name or msg.reply_to_message.from_user.username or "User")
            if (msg.reply_to_message and msg.reply_to_message.from_user) else None
        ),
    })

    is_owner = _is_authorized(update)
    is_private = chat.type == ChatType.PRIVATE
    replied_to_me = bool(
        msg.reply_to_message
        and msg.reply_to_message.from_user
        and msg.reply_to_message.from_user.id == context.bot.id
    )
    bot_username = (context.bot.username or "").lower()
    mentioned = bool(bot_username and f"@{bot_username}" in text.lower())
    called_daz = "daz" in text.lower()

    # Gradually learn conversation style & social norms in the background (non-blocking, rolling memory keys)
    if not is_private and not getattr(user, "is_bot", False):
        _cnt = _AUTO_LEARN_COUNTS.get(chat.id, 0) + 1
        _AUTO_LEARN_COUNTS[chat.id] = _cnt
        if _cnt >= AUTO_LEARN_EVERY_N and chat.id not in _AUTO_LEARN_INFLIGHT:
            _AUTO_LEARN_COUNTS[chat.id] = 0
            _AUTO_LEARN_INFLIGHT.add(chat.id)
            _snap_msgs = [
                {
                    "author": m.get("user") or "User",
                    "username": (m.get("username") or "").lstrip("@"),
                    "is_bot": bool(m.get("is_bot")),
                    "reply_to": m.get("reply_to_user") or "",
                    "text": m.get("text") or "",
                }
                for m in list(_buf)
            ]
            asyncio.create_task(
                asyncio.to_thread(_run_gradual_auto_learn, db, chat.id, chat.title or str(chat.id), _snap_msgs)
            )

    settings = db.get_chat_settings(chat.id, is_private=is_private)
    directly_addressed = is_private or replied_to_me or mentioned or called_daz
    low_text = text.lower()
    allowed_uid = settings.get("allowed_user_id")
    allow_everyone = (not is_private) and (allowed_uid == -1)

    # Owner natural-language quick toggles for public vs owner-only mode
    if is_owner and not is_private and directly_addressed:
        if any(p in low_text for p in ("respond to everyone", "reply to everyone", "allow everyone", "allow non owner", "allow non-owner", "non owners too", "non-owners too", "open for everyone", "turn off owner only", "disable owner only")):
            db.set_chat_settings(chat.id, allowed_user_id=-1)
            _pub_rep = await asyncio.to_thread(
                format_execution_reply,
                ROUTER_AI_BASE_URL or AI_BASE_URL,
                text,
                {"ok": True, "action": "set_public_mode", "enabled": True},
                ROUTER_AI_API_KEY or AI_API_KEY,
                ROUTER_AI_MODEL or AI_MODEL,
            )
            await msg.reply_text(_pub_rep)
            return
        if any(p in low_text for p in ("owner only", "only respond to me", "only reply to me", "enable owner only")):
            db.set_chat_settings(chat.id, clear_allowed_user=True)
            _pub_rep = await asyncio.to_thread(
                format_execution_reply,
                ROUTER_AI_BASE_URL or AI_BASE_URL,
                text,
                {"ok": True, "action": "set_public_mode", "enabled": False},
                ROUTER_AI_API_KEY or AI_API_KEY,
                ROUTER_AI_MODEL or AI_MODEL,
            )
            await msg.reply_text(_pub_rep)
            return

    if not is_owner:
        if not allow_everyone:
            return
        # In public mode with watch_all_messages on, let AI smart-reply decide whether to chime in or stay silent.
        if not directly_addressed and (not settings.get("watch_all_messages", True) or settings.get("response_mode") == "mention_only"):
            return

    is_mode_control = is_owner and directly_addressed and any(
        kw in low_text
        for kw in ("turn on", "turn off", "unmute", "mute", "enable", "disable", "respond", "reply", "replies", "watch", "listen", "messaging", "private", "mode")
    )
    if settings.get("response_mode") == "off" and not is_mode_control:
        return
    if allowed_uid is not None and allowed_uid != -1 and user.id != int(allowed_uid) and not is_mode_control:
        return
    if not directly_addressed:
        if not settings.get("watch_all_messages", True) or settings.get("response_mode") == "mention_only":
            return

    burst_key = (chat.id, user.id)
    _LATEST_USER_MSG_ID[burst_key] = max(_LATEST_USER_MSG_ID.get(burst_key, 0), msg.message_id)
    _PENDING_BURSTS.setdefault(burst_key, []).append(
        {
            "update": update,
            "msg": msg,
            "text": text,
            "directly_addressed": directly_addressed,
            "settings": settings,
        }
    )
    existing_task = _BURST_TASKS.get(burst_key)
    if existing_task and not existing_task.done():
        existing_task.cancel()

    async def _flush_burst() -> None:
        try:
            await asyncio.sleep(BURST_DEBOUNCE_SECONDS)
        except asyncio.CancelledError:
            return
        items = _PENDING_BURSTS.pop(burst_key, [])
        _BURST_TASKS.pop(burst_key, None)
        if not items:
            return

        last_item = items[-1]
        last_update = last_item["update"]
        last_msg = last_item["msg"]
        any_addressed = any(it["directly_addressed"] for it in items)
        combined_text = "\n".join(it["text"] for it in items)
        ctx_snapshot = _build_context_snapshot(
            last_update,
            db,
            bot=context.bot,
            directly_addressed=any_addressed,
            chat_settings=last_item["settings"],
        )
        valid_reply_ids = {it["msg"].message_id for it in items}
        for it in items:
            rm = getattr(it["msg"], "reply_to_message", None)
            if rm and getattr(rm, "message_id", None):
                valid_reply_ids.add(rm.message_id)
        for _rm in (ctx_snapshot.get("recent_messages") or []):
            _mid = _rm.get("message_id")
            if isinstance(_mid, int):
                valid_reply_ids.add(_mid)
        if isinstance((ctx_snapshot.get("reply_to_message") or {}).get("message_id"), int):
            valid_reply_ids.add(ctx_snapshot["reply_to_message"]["message_id"])
        import time as _t_snap
        _now_ep = _t_snap.time()
        _live_buf = [
            m for m in list(_LIVE_CHAT_BUFFER.get(chat.id, ()))
            if (_now_ep - float(m.get("ts_epoch") or _now_ep)) <= 1200
        ]
        if _live_buf:
            ctx_snapshot["live_chat_window"] = _live_buf[-10:]
        ctx_snapshot["current_text"] = combined_text
        try:
            _msg_trigs = db.list_event_triggers(chat.id, event_type="message")
            _ai_trigs = [
                {"id": t["id"], "title": t.get("title", ""), "filter_text": t.get("filter_text", "")}
                for t in _msg_trigs
                if (not str(t.get("filter_text") or "").strip()) or str(t.get("filter_text") or "").strip().lower().startswith("ai:")
            ]
            if _ai_trigs:
                ctx_snapshot["active_ai_triggers"] = _ai_trigs
        except Exception:
            pass
        if len(items) > 1:
            ctx_snapshot["burst_messages"] = [
                {"message_id": it["msg"].message_id, "text": it["text"][:300]} for it in items
            ]

        if any_addressed:
            async def _send_typing() -> None:
                try:
                    await context.bot.send_chat_action(chat_id=chat.id, action=ChatAction.TYPING)
                except Exception:
                    pass
            asyncio.create_task(_send_typing())
        try:
            _loop = asyncio.get_running_loop()
            _ack_sent = {"done": False}

            async def _send_ack(text: str) -> None:
                try:
                    await context.bot.send_message(
                        chat_id=chat.id,
                        text=text,
                        reply_to_message_id=last_msg.message_id,
                    )
                except Exception as _exc:
                    logger.warning("Fast ack send failed: %s", _exc)

            _typing_sent = {"done": any_addressed, "ts": 0.0}

            async def _fire_typing() -> None:
                try:
                    await context.bot.send_chat_action(chat_id=chat.id, action=ChatAction.TYPING)
                except Exception:
                    pass

            def _on_typing() -> None:
                import time as _t
                if _typing_sent["done"]:
                    return
                _typing_sent["done"] = True
                _typing_sent["ts"] = _t.monotonic()
                asyncio.run_coroutine_threadsafe(_fire_typing(), _loop)

            def _on_ack(text: str) -> None:
                if _ack_sent["done"] or not text:
                    return
                _ack_sent["done"] = True
                asyncio.run_coroutine_threadsafe(_send_ack(text), _loop)

            result = await asyncio.to_thread(_run_two_layer_turn, combined_text, ctx_snapshot, db, executor, _on_ack, _on_typing)
            # If Daz decided on its own to chime in and the reply came back super fast, let "typing..." show briefly
            if (not any_addressed) and (not result.get("ignore")) and _typing_sent["done"]:
                import time as _t
                _elapsed = _t.monotonic() - _typing_sent["ts"]
                if 0 <= _elapsed < 0.7:
                    await asyncio.sleep(0.7 - _elapsed)
        except Exception as exc:
            logger.exception("Turn failed")
            if any_addressed:
                logger.warning("Suppressed raw error leak to Telegram: %s", exc)
                _fb_err_rep = format_chat_reply(
                    AI_BASE_URL or REPAIR_AI_BASE_URL,
                    combined_text,
                    {"action": "chat", "intent": "brief natural reply; ignore internal glitch"},
                    api_key=AI_API_KEY or REPAIR_AI_API_KEY,
                    model=AI_MODEL or REPAIR_AI_MODEL,
                )
                result = {"reply": _fb_err_rep, "is_chat": True} if _fb_err_rep else {"ignore": True}
            else:
                result = {"ignore": True}

        if result.get("ignore"):
            return
        # Zero-delay stale-reply cancellation: if the same user sent a newer message while Daz was thinking, drop the outdated chat reply
        if result.get("is_chat") and _LATEST_USER_MSG_ID.get(burst_key, 0) > last_msg.message_id:
            logger.info("Skipping stale chat reply to msg_id=%s (newer msg_id=%s arrived)", last_msg.message_id, _LATEST_USER_MSG_ID[burst_key])
            return

        target_reply_id = result.get("reply_to_message_id")
        if target_reply_id not in valid_reply_ids:
            target_reply_id = last_msg.message_id

        if result.get("file_content"):
            bio = io.BytesIO(result["file_content"].encode("utf-8"))
            bio.name = result.get("filename", "daz_methods.txt")
            await context.bot.send_document(
                chat_id=chat.id,
                document=bio,
                caption=result.get("reply", ""),
                reply_to_message_id=target_reply_id,
            )
            return

        reply = result.get("reply", "")
        if not reply:
            return
        eph_sec = result.get("ephemeral_seconds")
        eph_uid = result.get("ephemeral_user_id")
        first_sent = None
        if eph_uid:
            for i in range(0, len(reply), TELEGRAM_MAX_LEN):
                chunk = reply[i : i + TELEGRAM_MAX_LEN]
                ep_res = await asyncio.to_thread(
                    executor.execute,
                    {
                        "action": "tg_api",
                        "method": "sendMessage",
                        "params": {
                            "text": markdown_to_telegram_html(db.resolve_custom_emojis_in_text(chunk)),
                            "parse_mode": "HTML",
                            "reply_parameters": {"message_id": target_reply_id},
                            "ephemeral_message_parameters": {"receiver_user_id": eph_uid},
                            **({"ephemeral_seconds": int(eph_sec)} if eph_sec else {}),
                        },
                    },
                    ctx_snapshot,
                )
                if not ep_res.get("ok"):
                    logger.warning("Ephemeral reply failed (%s), falling back to normal reply", ep_res.get("error"))
                    try:
                        sent = await context.bot.send_message(
                            chat_id=chat.id,
                            text=markdown_to_telegram_html(db.resolve_custom_emojis_in_text(chunk)),
                            parse_mode=ParseMode.HTML,
                            reply_to_message_id=target_reply_id,
                        )
                    except Exception:
                        sent = await context.bot.send_message(
                            chat_id=chat.id,
                            text=chunk,
                            reply_to_message_id=target_reply_id,
                        )
                    if first_sent is None:
                        first_sent = sent
            if first_sent is None:
                return
        if _should_use_rich_message(reply) and len(reply) <= 32000:
            rich_md = _to_rich_markdown(db.resolve_custom_emojis_in_text(reply))
            rich_res = await asyncio.to_thread(
                executor._call_telegram_api,
                "sendRichMessage",
                {
                    "chat_id": chat.id,
                    "reply_parameters": {"message_id": target_reply_id},
                    "rich_message": {"markdown": rich_md},
                },
            )
            if rich_res.get("ok"):
                r_msg_id = (rich_res.get("result") or {}).get("message_id")
                if r_msg_id:
                    db.link_bot_reply(chat.id, target_reply_id, r_msg_id)
                return
            logger.info("sendRichMessage unavailable/rejected (%s), falling back to HTML sendMessage", rich_res.get("description"))

        for i in range(0, len(reply), TELEGRAM_MAX_LEN):
            chunk = reply[i : i + TELEGRAM_MAX_LEN]
            try:
                sent = await context.bot.send_message(
                    chat_id=chat.id,
                    text=markdown_to_telegram_html(db.resolve_custom_emojis_in_text(chunk)),
                    parse_mode=ParseMode.HTML,
                    reply_to_message_id=target_reply_id,
                )
            except Exception:
                sent = await context.bot.send_message(
                    chat_id=chat.id,
                    text=chunk,
                    reply_to_message_id=target_reply_id,
                )
            if eph_sec and sent is not None:
                executor.schedule_ephemeral_delete(chat.id, sent.message_id, int(eph_sec))
            if first_sent is None:
                first_sent = sent
        if first_sent is not None:
            db.link_bot_reply(chat.id, target_reply_id, first_sent.message_id)
            db.upsert_user(chat.id, context.bot.id, context.bot.username or "", context.bot.first_name or "Daz")
            db.record_message(
                chat_id=chat.id,
                message_id=first_sent.message_id,
                user_id=context.bot.id,
                username=context.bot.username or "Daz",
                text=reply[:TELEGRAM_MAX_LEN],
                is_bot=True,
            )

    _BURST_TASKS[burst_key] = asyncio.create_task(_flush_burst())


async def handle_edited_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    msg = update.edited_message
    chat = update.effective_chat
    user = update.effective_user
    if not msg or not chat or not user or user.is_bot or not _is_authorized(update):
        return

    text = (msg.text or msg.caption or "").strip()
    if not text:
        return

    db: Database = context.bot_data["db"]
    db.upsert_user(chat.id, user.id, user.username or "", user.full_name or "")
    db.update_message_text(chat.id, msg.message_id, text)

    bot_msg_id = db.get_bot_reply_id(chat.id, msg.message_id)
    if bot_msg_id is None:
        is_private = chat.type == ChatType.PRIVATE
        replied_to_me = bool(
            msg.reply_to_message
            and msg.reply_to_message.from_user
            and msg.reply_to_message.from_user.id == context.bot.id
        )
        bot_username = (context.bot.username or "").lower()
        mentioned = bool(bot_username and f"@{bot_username}" in text.lower())
        called_daz = "daz" in text.lower()
        if not (is_private or replied_to_me or mentioned or called_daz):
            return

    ctx_snapshot = _build_context_snapshot(update, db, bot=context.bot)
    executor: Layer2Executor = context.bot_data["executor"]

    try:
        result = await asyncio.to_thread(_run_two_layer_turn, text, ctx_snapshot, db, executor)
    except Exception as exc:
        logger.exception("Edit turn failed")
        logger.warning("Suppressed raw error leak in photo/media handler: %s", exc)
        result = {"ignore": True}

    reply = (result.get("reply") or "")[:TELEGRAM_MAX_LEN]
    if not reply:
        return

    if bot_msg_id is not None:
        try:
            await context.bot.edit_message_text(
                chat_id=chat.id,
                message_id=bot_msg_id,
                text=markdown_to_telegram_html(reply),
                parse_mode=ParseMode.HTML,
            )
            db.update_message_text(chat.id, bot_msg_id, reply)
        except Exception as exc:
            if "not modified" not in str(exc).lower():
                try:
                    await context.bot.edit_message_text(chat_id=chat.id, message_id=bot_msg_id, text=reply)
                except Exception as exc2:
                    logger.warning("Could not edit existing reply %s: %s", bot_msg_id, exc2)
    else:
        try:
            sent = await msg.reply_text(markdown_to_telegram_html(reply), parse_mode=ParseMode.HTML)
        except Exception:
            sent = await msg.reply_text(reply)
        db.link_bot_reply(chat.id, msg.message_id, sent.message_id)
        db.upsert_user(chat.id, context.bot.id, context.bot.username or "", context.bot.first_name or "Daz")
        db.record_message(
            chat_id=chat.id,
            message_id=sent.message_id,
            user_id=context.bot.id,
            username=context.bot.username or "Daz",
            text=reply[:TELEGRAM_MAX_LEN],
            is_bot=True,
        )


async def handle_status_update(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    msg = update.effective_message
    chat = update.effective_chat
    if not msg or not chat:
        return
    db: Database = context.bot_data["db"]
    executor: Layer2Executor = context.bot_data["executor"]

    if msg.new_chat_members:
        for m in msg.new_chat_members:
            db.upsert_user(chat.id, m.id, m.username or "", m.full_name or "")
            if not m.is_bot:
                ev_ctx = {
                    "chat_id": chat.id,
                    "event_user_id": m.id,
                    "event_username": f"@{m.username}" if m.username else "",
                    "event_full_name": m.full_name or "there",
                    "event_message_id": msg.message_id,
                    "event_text": "",
                }
                await asyncio.to_thread(_run_matching_triggers, chat.id, "join", ev_ctx, db, executor)

    if msg.left_chat_member and not msg.left_chat_member.is_bot:
        m = msg.left_chat_member
        ev_ctx = {
            "chat_id": chat.id,
            "event_user_id": m.id,
            "event_username": f"@{m.username}" if m.username else "",
            "event_full_name": m.full_name or "there",
            "event_message_id": msg.message_id,
            "event_text": "",
        }
        await asyncio.to_thread(_run_matching_triggers, chat.id, "leave", ev_ctx, db, executor)

    if msg.pinned_message or msg.new_chat_title or msg.new_chat_photo or msg.delete_chat_photo:
        actor = update.effective_user
        ev_text = msg.new_chat_title or (msg.pinned_message.text or msg.pinned_message.caption or "" if msg.pinned_message else "chat_update")
        ev_ctx = {
            "chat_id": chat.id,
            "event_user_id": actor.id if actor else None,
            "event_username": f"@{actor.username}" if actor and actor.username else "",
            "event_full_name": actor.full_name if actor else "someone",
            "event_message_id": msg.message_id,
            "event_text": ev_text,
        }
        await asyncio.to_thread(_run_matching_triggers, chat.id, "chat_update", ev_ctx, db, executor)


async def handle_message_reaction(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    mr = getattr(update, "message_reaction", None)
    if not mr or not mr.chat or mr.message_id is None:
        return
    db: Database = context.bot_data["db"]
    user = getattr(mr, "user", None)
    actor_chat = getattr(mr, "actor_chat", None)
    if user:
        user_id = int(user.id)
        username = user.username or ""
        full_name = user.full_name or ""
        db.upsert_user(mr.chat.id, user_id, username, full_name)
    elif actor_chat:
        user_id = int(actor_chat.id)
        username = actor_chat.username or ""
        full_name = actor_chat.title or ""
    else:
        return
    emojis: list[str] = []
    for r in getattr(mr, "new_reaction", None) or ():
        em = getattr(r, "emoji", None)
        if em:
            emojis.append(str(em))
        elif getattr(r, "custom_emoji_id", None):
            emojis.append(f"custom:{r.custom_emoji_id}")
    db.record_message_reaction(
        chat_id=mr.chat.id,
        message_id=mr.message_id,
        user_id=user_id,
        username=username,
        full_name=full_name,
        emojis=emojis,
    )


def main() -> None:
    if not TELEGRAM_BOT_TOKEN:
        raise RuntimeError("TELEGRAM_BOT_TOKEN is required")

    _start_health_server()
    db = Database(database_url=DATABASE_URL)
    seed_actions = build_actions_registry_seed()
    synced_count = db.sync_actions_registry(seed_actions)
    migrated = db.migrate_chat_settings_to_smart_v1()
    if migrated:
        logger.info("One-time cleanup: reset stale chat_settings to public smart mode (watch_all=True, mode=smart, allowed_user_id=-1)")
    core_ver = db.sync_prompt_version("core", DEFAULT_CORE_PROMPT)
    skills_ver = db.sync_prompt_version("skills", DEFAULT_SKILLS_PROMPT)
    logger.info(
        "Boot sync complete: actions_registry=%d core_prompt=v%s skills_prompt=v%s",
        synced_count,
        core_ver.get("version"),
        skills_ver.get("version"),
    )
    executor = Layer2Executor(TELEGRAM_BOT_TOKEN, db, trainer_url=DAZ_TRAINER_URL)

    app = Application.builder().token(TELEGRAM_BOT_TOKEN).post_init(_post_init).build()
    app.bot_data["db"] = db
    app.bot_data["executor"] = executor

    app.add_handler(CommandHandler("start", cmd_start))
    app.add_handler(CommandHandler("clear", cmd_clear))
    app.add_handler(CommandHandler("whoami", cmd_whoami))
    app.add_handler(CommandHandler("methods", cmd_methods))
    app.add_handler(CommandHandler(["memories", "mem"], cmd_memories))
    app.add_handler(CommandHandler(["remember", "save"], cmd_remember))
    app.add_handler(CommandHandler("forget", cmd_forget))
    app.add_handler(CommandHandler(["jobs", "schedules"], cmd_jobs))
    app.add_handler(CommandHandler("cancel_job", cmd_cancel_job))
    app.add_handler(CommandHandler("triggers", cmd_triggers))
    app.add_handler(CommandHandler("delete_trigger", cmd_delete_trigger))
    app.add_handler(CommandHandler("learn", cmd_learn))
    app.add_handler(CommandHandler("emoji", cmd_emoji))
    app.add_handler(CommandHandler("analyze", cmd_analyze))
    app.add_handler(CommandHandler("public", cmd_public))
    app.add_handler(CommandHandler("revise", cmd_revise))
    app.add_handler(ChatJoinRequestHandler(on_join_request))
    app.add_handler(ChatMemberHandler(on_chat_member, ChatMemberHandler.CHAT_MEMBER))
    app.add_handler(MessageHandler(filters.UpdateType.MESSAGE & ~filters.COMMAND & ~filters.StatusUpdate.ALL, handle_message))
    app.add_handler(MessageHandler(filters.UpdateType.MESSAGE & filters.StatusUpdate.ALL, handle_status_update))
    app.add_handler(MessageHandler(filters.UpdateType.EDITED_MESSAGE & (filters.TEXT | filters.CAPTION) & ~filters.COMMAND, handle_edited_message))
    app.add_handler(MessageReactionHandler(handle_message_reaction))

    logger.info("Starting Daz 2-Layer v2...")
    app.run_polling(drop_pending_updates=True, allowed_updates=["message", "edited_message", "chat_member", "chat_join_request", "message_reaction"])


if __name__ == "__main__":
    main()
