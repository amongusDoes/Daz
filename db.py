import json
import logging
import os
import sqlite3
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

logger = logging.getLogger("Daz.DB")

try:
    import psycopg2
    from psycopg2 import pool as pg_pool
    from psycopg2.extras import RealDictCursor
except ImportError:
    psycopg2 = None
    pg_pool = None
    RealDictCursor = None


class Database:
    """Clean Postgres (Neon) store with automatic SQLite fallback for local tests."""

    def __init__(self, database_url: str = "", sqlite_path: str = "./daz_v2.db") -> None:
        self.database_url = (database_url or "").strip()
        self.sqlite_path = Path(sqlite_path)
        self._lock = threading.Lock()
        self._use_pg = bool(self.database_url and psycopg2 is not None)
        self._pg_pool = (
            pg_pool.ThreadedConnectionPool(0, 10, self.database_url, connect_timeout=10)
            if self._use_pg and pg_pool is not None
            else None
        )
        self._last_mem_prune = 0.0
        self._saved_commands_cache: list[dict[str, Any]] | None = None
        self._triggers_cache: dict[int, list[dict[str, Any]]] = {}
        self._settings_cache: dict[int, dict[str, Any]] = {}
        self._registry_cache: dict[bool, tuple[float, list[dict[str, Any]]]] = {}
        self._prompt_cache: dict[str, tuple[float, dict[str, Any] | None]] = {}
        self._registry_ttl_seconds = 30.0
        self._sched_dirty = True
        self._next_wakeup_at: datetime | None = None
        self._sched_wake_cb: Any = None
        self._init_schema()

    def _notify_sched_change(self) -> None:
        self._sched_dirty = True
        cb = self._sched_wake_cb
        if callable(cb):
            try:
                cb()
            except Exception:
                pass

    def _parse_db_dt(self, val: Any) -> datetime | None:
        if val is None:
            return None
        if isinstance(val, datetime):
            return val if val.tzinfo else val.replace(tzinfo=timezone.utc)
        s = str(val).strip()
        if not s:
            return None
        if s.endswith("Z"):
            s = s[:-1] + "+00:00"
        try:
            dt = datetime.fromisoformat(s)
            return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
        except ValueError:
            return None

    def get_next_wakeup_at(self) -> datetime | None:
        """Return earliest pending scheduled job or ephemeral delete time (UTC), or None if idle.
        Uses an in-memory cache so idle bots send ZERO queries to Neon and allow scale-to-zero."""
        if not self._sched_dirty:
            return self._next_wakeup_at
        ph = self._ph()
        nxt_job = None
        nxt_del = None
        with self._lock:
            conn = self._connect()
            try:
                cur = conn.cursor(cursor_factory=RealDictCursor) if self._use_pg else conn.cursor()
                cur.execute(
                    "SELECT MIN(next_run_at) AS ts FROM scheduled_jobs WHERE status = 'pending'"
                )
                r1 = cur.fetchone()
                if r1:
                    nxt_job = self._parse_db_dt(r1["ts"] if isinstance(r1, dict) else r1[0])
                cur.execute("SELECT MIN(delete_at) AS ts FROM scheduled_deletes")
                r2 = cur.fetchone()
                if r2:
                    nxt_del = self._parse_db_dt(r2["ts"] if isinstance(r2, dict) else r2[0])
            finally:
                self._release(conn)
        candidates = [d for d in (nxt_job, nxt_del) if d is not None]
        self._next_wakeup_at = min(candidates) if candidates else None
        self._sched_dirty = False
        return self._next_wakeup_at

    def _connect(self) -> Any:
        if self._use_pg:
            if self._pg_pool is not None:
                return self._pg_pool.getconn()
            return psycopg2.connect(self.database_url, connect_timeout=10)
        conn = sqlite3.connect(self.sqlite_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _release(self, conn: Any, close: bool = False) -> None:
        if self._use_pg and self._pg_pool is not None:
            try:
                self._pg_pool.putconn(conn, close=close)
            except Exception:
                pass
        else:
            try:
                conn.close()
            except Exception:
                pass

    def _ph(self) -> str:
        return "%s" if self._use_pg else "?"

    def _execute(self, sql: str, params: tuple[Any, ...] = (), fetch: str = "none") -> Any:
        with self._lock:
            last_exc: Exception | None = None
            attempts = 2 if self._use_pg else 1
            for attempt in range(attempts):
                conn = self._connect()
                broken = False
                try:
                    if self._use_pg:
                        cur = conn.cursor(cursor_factory=RealDictCursor)
                    else:
                        cur = conn.cursor()
                    cur.execute(sql, params)
                    if fetch == "one":
                        row = cur.fetchone()
                        conn.commit()
                        return dict(row) if row else None
                    if fetch == "all":
                        rows = cur.fetchall()
                        conn.commit()
                        return [dict(r) for r in rows]
                    conn.commit()
                    return None
                except Exception as exc:
                    broken = True
                    last_exc = exc
                    try:
                        conn.rollback()
                    except Exception:
                        pass
                    if not (self._use_pg and attempt == 0 and isinstance(exc, (psycopg2.InterfaceError, psycopg2.OperationalError))):
                        raise
                finally:
                    self._release(conn, close=broken)
            if last_exc is not None:
                raise last_exc

    def _init_schema(self) -> None:
        if self._use_pg:
            ddl = [
                """
                CREATE TABLE IF NOT EXISTS known_users (
                    chat_id BIGINT NOT NULL,
                    user_id BIGINT NOT NULL,
                    username TEXT NOT NULL DEFAULT '',
                    full_name TEXT NOT NULL DEFAULT '',
                    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                    PRIMARY KEY (chat_id, user_id)
                );
                """,
                """
                CREATE TABLE IF NOT EXISTS recent_messages (
                    id BIGSERIAL PRIMARY KEY,
                    chat_id BIGINT NOT NULL,
                    message_id BIGINT NOT NULL,
                    user_id BIGINT,
                    username TEXT NOT NULL DEFAULT '',
                    text TEXT NOT NULL DEFAULT '',
                    is_bot BOOLEAN NOT NULL DEFAULT FALSE,
                    file_id TEXT NOT NULL DEFAULT '',
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                    UNIQUE (chat_id, message_id)
                );
                """,
                """
                CREATE TABLE IF NOT EXISTS pending_join_requests (
                    chat_id BIGINT NOT NULL,
                    user_id BIGINT NOT NULL,
                    username TEXT NOT NULL DEFAULT '',
                    full_name TEXT NOT NULL DEFAULT '',
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                    PRIMARY KEY (chat_id, user_id)
                );
                """,
                """
                CREATE TABLE IF NOT EXISTS saved_commands (
                    trigger TEXT PRIMARY KEY,
                    method TEXT NOT NULL,
                    params_json TEXT NOT NULL DEFAULT '{}',
                    description TEXT NOT NULL DEFAULT '',
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                );
                """,
                """
                CREATE TABLE IF NOT EXISTS bot_methods_cache (
                    method_name TEXT PRIMARY KEY,
                    summary TEXT NOT NULL DEFAULT '',
                    params_json TEXT NOT NULL DEFAULT '[]',
                    source_url TEXT NOT NULL DEFAULT '',
                    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                );
                """,
                """
                CREATE TABLE IF NOT EXISTS memories (
                    chat_id BIGINT NOT NULL,
                    mem_key TEXT NOT NULL,
                    mem_value TEXT NOT NULL,
                    expires_at TIMESTAMPTZ,
                    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                    PRIMARY KEY (chat_id, mem_key)
                );
                """,
                """
                CREATE TABLE IF NOT EXISTS chat_state (
                    chat_id BIGINT PRIMARY KEY,
                    last_target_message_id BIGINT
                );
                """,
                """
                CREATE TABLE IF NOT EXISTS bot_reply_links (
                    chat_id BIGINT NOT NULL,
                    user_message_id BIGINT NOT NULL,
                    bot_message_id BIGINT NOT NULL,
                    PRIMARY KEY (chat_id, user_message_id)
                );
                """,
                """
                CREATE TABLE IF NOT EXISTS chat_history (
                    id BIGSERIAL PRIMARY KEY,
                    chat_id BIGINT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                );
                """,
                """
                CREATE TABLE IF NOT EXISTS scheduled_jobs (
                    id BIGSERIAL PRIMARY KEY,
                    chat_id BIGINT NOT NULL,
                    created_by BIGINT,
                    title TEXT NOT NULL DEFAULT '',
                    task_json TEXT NOT NULL,
                    next_run_at TIMESTAMPTZ NOT NULL,
                    interval_seconds INTEGER,
                    status TEXT NOT NULL DEFAULT 'pending',
                    last_run_at TIMESTAMPTZ,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                );
                """,
                """
                CREATE TABLE IF NOT EXISTS event_triggers (
                    id BIGSERIAL PRIMARY KEY,
                    chat_id BIGINT NOT NULL,
                    created_by BIGINT,
                    title TEXT NOT NULL DEFAULT '',
                    event_type TEXT NOT NULL,
                    filter_text TEXT NOT NULL DEFAULT '',
                    filter_user_id BIGINT,
                    task_json TEXT NOT NULL,
                    enabled BOOLEAN NOT NULL DEFAULT TRUE,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                );
                """,
                """
                CREATE TABLE IF NOT EXISTS chat_settings (
                    chat_id BIGINT PRIMARY KEY,
                    watch_all_messages BOOLEAN NOT NULL DEFAULT TRUE,
                    response_mode TEXT NOT NULL DEFAULT 'smart',
                    allowed_user_id BIGINT,
                    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                );
                """,
                """
                CREATE TABLE IF NOT EXISTS scheduled_deletes (
                    id BIGSERIAL PRIMARY KEY,
                    chat_id BIGINT NOT NULL,
                    message_id BIGINT NOT NULL,
                    delete_at TIMESTAMPTZ NOT NULL,
                    UNIQUE (chat_id, message_id)
                );
                """,
                """
                CREATE TABLE IF NOT EXISTS learning_drafts (
                    id BIGSERIAL PRIMARY KEY,
                    chat_id BIGINT NOT NULL,
                    source_label TEXT NOT NULL DEFAULT '',
                    summary TEXT NOT NULL DEFAULT '',
                    items_json TEXT NOT NULL DEFAULT '{}',
                    status TEXT NOT NULL DEFAULT 'pending',
                    created_by BIGINT,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                );
                """,
                """
                CREATE TABLE IF NOT EXISTS message_reactions (
                    chat_id BIGINT NOT NULL,
                    message_id BIGINT NOT NULL,
                    user_id BIGINT NOT NULL,
                    username TEXT NOT NULL DEFAULT '',
                    full_name TEXT NOT NULL DEFAULT '',
                    emojis_json TEXT NOT NULL DEFAULT '[]',
                    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                    PRIMARY KEY (chat_id, message_id, user_id)
                );
                """,
                """
                CREATE TABLE IF NOT EXISTS custom_emojis (
                    id BIGSERIAL PRIMARY KEY,
                    pack_name TEXT NOT NULL,
                    custom_emoji_id TEXT NOT NULL UNIQUE,
                    fallback_emoji TEXT NOT NULL DEFAULT '',
                    thumb_file_id TEXT NOT NULL DEFAULT '',
                    tag TEXT NOT NULL DEFAULT '',
                    description TEXT NOT NULL DEFAULT '',
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                );
                """,
                """
                ALTER TABLE custom_emojis ADD COLUMN IF NOT EXISTS thumb_file_id TEXT NOT NULL DEFAULT '';
                """,
                """
                CREATE TABLE IF NOT EXISTS chat_archive (
                    id BIGSERIAL PRIMARY KEY,
                    chat_id BIGINT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    message_id BIGINT,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                );
                """,
                """
                CREATE TABLE IF NOT EXISTS actions_registry (
                    action_name TEXT PRIMARY KEY,
                    category TEXT NOT NULL,
                    description TEXT NOT NULL DEFAULT '',
                    params_json TEXT NOT NULL DEFAULT '[]',
                    source TEXT NOT NULL DEFAULT 'sync',
                    enabled BOOLEAN NOT NULL DEFAULT TRUE,
                    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                );
                """,
                """
                CREATE TABLE IF NOT EXISTS prompt_versions (
                    id BIGSERIAL PRIMARY KEY,
                    prompt_type TEXT NOT NULL,
                    version INTEGER NOT NULL,
                    content TEXT NOT NULL,
                    content_hash TEXT NOT NULL,
                    is_active BOOLEAN NOT NULL DEFAULT TRUE,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                    UNIQUE (prompt_type, version)
                );
                """,
            ]
        else:
            ddl = [
                """
                CREATE TABLE IF NOT EXISTS known_users (
                    chat_id INTEGER NOT NULL,
                    user_id INTEGER NOT NULL,
                    username TEXT NOT NULL DEFAULT '',
                    full_name TEXT NOT NULL DEFAULT '',
                    updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    PRIMARY KEY (chat_id, user_id)
                );
                """,
                """
                CREATE TABLE IF NOT EXISTS recent_messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    chat_id INTEGER NOT NULL,
                    message_id INTEGER NOT NULL,
                    user_id INTEGER,
                    username TEXT NOT NULL DEFAULT '',
                    text TEXT NOT NULL DEFAULT '',
                    is_bot INTEGER NOT NULL DEFAULT 0,
                    file_id TEXT NOT NULL DEFAULT '',
                    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    UNIQUE (chat_id, message_id)
                );
                """,
                """
                CREATE TABLE IF NOT EXISTS pending_join_requests (
                    chat_id INTEGER NOT NULL,
                    user_id INTEGER NOT NULL,
                    username TEXT NOT NULL DEFAULT '',
                    full_name TEXT NOT NULL DEFAULT '',
                    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    PRIMARY KEY (chat_id, user_id)
                );
                """,
                """
                CREATE TABLE IF NOT EXISTS saved_commands (
                    trigger TEXT PRIMARY KEY,
                    method TEXT NOT NULL,
                    params_json TEXT NOT NULL DEFAULT '{}',
                    description TEXT NOT NULL DEFAULT '',
                    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
                );
                """,
                """
                CREATE TABLE IF NOT EXISTS bot_methods_cache (
                    method_name TEXT PRIMARY KEY,
                    summary TEXT NOT NULL DEFAULT '',
                    params_json TEXT NOT NULL DEFAULT '[]',
                    source_url TEXT NOT NULL DEFAULT '',
                    updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
                );
                """,
                """
                CREATE TABLE IF NOT EXISTS memories (
                    chat_id INTEGER NOT NULL,
                    mem_key TEXT NOT NULL,
                    mem_value TEXT NOT NULL,
                    expires_at TIMESTAMP,
                    updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    PRIMARY KEY (chat_id, mem_key)
                );
                """,
                """
                CREATE TABLE IF NOT EXISTS chat_state (
                    chat_id INTEGER PRIMARY KEY,
                    last_target_message_id INTEGER
                );
                """,
                """
                CREATE TABLE IF NOT EXISTS bot_reply_links (
                    chat_id INTEGER NOT NULL,
                    user_message_id INTEGER NOT NULL,
                    bot_message_id INTEGER NOT NULL,
                    PRIMARY KEY (chat_id, user_message_id)
                );
                """,
                """
                CREATE TABLE IF NOT EXISTS chat_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    chat_id INTEGER NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
                );
                """,
                """
                CREATE TABLE IF NOT EXISTS scheduled_jobs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    chat_id INTEGER NOT NULL,
                    created_by INTEGER,
                    title TEXT NOT NULL DEFAULT '',
                    task_json TEXT NOT NULL,
                    next_run_at TIMESTAMP NOT NULL,
                    interval_seconds INTEGER,
                    status TEXT NOT NULL DEFAULT 'pending',
                    last_run_at TIMESTAMP,
                    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
                );
                """,
                """
                CREATE TABLE IF NOT EXISTS event_triggers (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    chat_id INTEGER NOT NULL,
                    created_by INTEGER,
                    title TEXT NOT NULL DEFAULT '',
                    event_type TEXT NOT NULL,
                    filter_text TEXT NOT NULL DEFAULT '',
                    filter_user_id INTEGER,
                    task_json TEXT NOT NULL,
                    enabled INTEGER NOT NULL DEFAULT 1,
                    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
                );
                """,
                """
                CREATE TABLE IF NOT EXISTS chat_settings (
                    chat_id INTEGER PRIMARY KEY,
                    watch_all_messages INTEGER NOT NULL DEFAULT 1,
                    response_mode TEXT NOT NULL DEFAULT 'smart',
                    allowed_user_id INTEGER,
                    updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
                );
                """,
                """
                CREATE TABLE IF NOT EXISTS scheduled_deletes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    chat_id INTEGER NOT NULL,
                    message_id INTEGER NOT NULL,
                    delete_at TIMESTAMP NOT NULL,
                    UNIQUE (chat_id, message_id)
                );
                """,
                """
                CREATE TABLE IF NOT EXISTS learning_drafts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    chat_id INTEGER NOT NULL,
                    source_label TEXT NOT NULL DEFAULT '',
                    summary TEXT NOT NULL DEFAULT '',
                    items_json TEXT NOT NULL DEFAULT '{}',
                    status TEXT NOT NULL DEFAULT 'pending',
                    created_by INTEGER,
                    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
                );
                """,
                """
                CREATE TABLE IF NOT EXISTS message_reactions (
                    chat_id INTEGER NOT NULL,
                    message_id INTEGER NOT NULL,
                    user_id INTEGER NOT NULL,
                    username TEXT NOT NULL DEFAULT '',
                    full_name TEXT NOT NULL DEFAULT '',
                    emojis_json TEXT NOT NULL DEFAULT '[]',
                    updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    PRIMARY KEY (chat_id, message_id, user_id)
                );
                """,
                """
                CREATE TABLE IF NOT EXISTS custom_emojis (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    pack_name TEXT NOT NULL,
                    custom_emoji_id TEXT NOT NULL UNIQUE,
                    fallback_emoji TEXT NOT NULL DEFAULT '',
                    thumb_file_id TEXT NOT NULL DEFAULT '',
                    tag TEXT NOT NULL DEFAULT '',
                    description TEXT NOT NULL DEFAULT '',
                    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
                );
                """,
                """
                CREATE TABLE IF NOT EXISTS chat_archive (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    chat_id INTEGER NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    message_id INTEGER,
                    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
                );
                """,
                """
                CREATE TABLE IF NOT EXISTS actions_registry (
                    action_name TEXT PRIMARY KEY,
                    category TEXT NOT NULL,
                    description TEXT NOT NULL DEFAULT '',
                    params_json TEXT NOT NULL DEFAULT '[]',
                    source TEXT NOT NULL DEFAULT 'sync',
                    enabled INTEGER NOT NULL DEFAULT 1,
                    updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
                );
                """,
                """
                CREATE TABLE IF NOT EXISTS prompt_versions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    prompt_type TEXT NOT NULL,
                    version INTEGER NOT NULL,
                    content TEXT NOT NULL,
                    content_hash TEXT NOT NULL,
                    is_active INTEGER NOT NULL DEFAULT 1,
                    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    UNIQUE (prompt_type, version)
                );
                """,
            ]
        for stmt in ddl:
            self._execute(stmt)
        if self._use_pg:
            self._execute("ALTER TABLE event_triggers ADD COLUMN IF NOT EXISTS filter_user_id BIGINT;")
            self._execute("ALTER TABLE chat_settings ADD COLUMN IF NOT EXISTS learning_mode BOOLEAN NOT NULL DEFAULT FALSE;")
            self._execute("ALTER TABLE chat_settings ADD COLUMN IF NOT EXISTS last_learned_msg_id BIGINT;")
        else:
            cols = [r["name"] for r in self._execute("PRAGMA table_info(event_triggers)", fetch="all")]
            if "filter_user_id" not in cols:
                self._execute("ALTER TABLE event_triggers ADD COLUMN filter_user_id INTEGER;")
            cs_cols = [r["name"] for r in self._execute("PRAGMA table_info(chat_settings)", fetch="all")]
            if "learning_mode" not in cs_cols:
                self._execute("ALTER TABLE chat_settings ADD COLUMN learning_mode INTEGER NOT NULL DEFAULT 0;")
            if "last_learned_msg_id" not in cs_cols:
                self._execute("ALTER TABLE chat_settings ADD COLUMN last_learned_msg_id INTEGER;")
        logger.info("Database initialized (%s)", "PostgreSQL/Neon" if self._use_pg else "SQLite")

    # --- Users ---
    def upsert_user(self, chat_id: int, user_id: int, username: str = "", full_name: str = "") -> None:
        ph = self._ph()
        clean_uname = (username or "").lstrip("@").lower().strip()
        self._execute(
            f"""
            INSERT INTO known_users (chat_id, user_id, username, full_name)
            VALUES ({ph}, {ph}, {ph}, {ph})
            ON CONFLICT (chat_id, user_id) DO UPDATE SET
                username = CASE WHEN EXCLUDED.username <> '' THEN EXCLUDED.username ELSE known_users.username END,
                full_name = CASE WHEN EXCLUDED.full_name <> '' THEN EXCLUDED.full_name ELSE known_users.full_name END,
                updated_at = CURRENT_TIMESTAMP
            """,
            (chat_id, user_id, clean_uname, (full_name or "").strip()),
        )

    def list_known_users(self, chat_id: int, limit: int = 20) -> list[dict[str, Any]]:
        ph = self._ph()
        return self._execute(
            f"SELECT user_id, username, full_name FROM known_users WHERE chat_id = {ph} ORDER BY updated_at DESC LIMIT {ph}",
            (chat_id, limit),
            fetch="all",
        )

    def find_user(self, chat_id: int, query: str) -> dict[str, Any] | None:
        ph = self._ph()
        raw = (query or "").strip()
        if not raw:
            return None
        if raw.lstrip("-").isdigit():
            uid = int(raw)
            row = self._execute(
                f"SELECT user_id, username, full_name FROM known_users WHERE chat_id = {ph} AND user_id = {ph} LIMIT 1",
                (chat_id, uid),
                fetch="one",
            )
            return row or {"user_id": uid, "username": "", "full_name": ""}
        clean = raw.lstrip("@").lower().strip()
        if not clean:
            return None
        # 1. Exact username in current chat
        row = self._execute(
            f"SELECT user_id, username, full_name FROM known_users WHERE chat_id = {ph} AND username = {ph} LIMIT 1",
            (chat_id, clean),
            fetch="one",
        )
        if row:
            return row
        # 2. Exact full_name in current chat
        row = self._execute(
            f"SELECT user_id, username, full_name FROM known_users WHERE chat_id = {ph} AND LOWER(full_name) = {ph} ORDER BY updated_at DESC LIMIT 1",
            (chat_id, clean),
            fetch="one",
        )
        if row:
            return row
        # 3. Exact username across chats
        row = self._execute(
            f"SELECT user_id, username, full_name FROM known_users WHERE username = {ph} ORDER BY updated_at DESC LIMIT 1",
            (clean,),
            fetch="one",
        )
        if row:
            return row
        # 4. Partial full_name or username match in current chat (min 2 chars)
        if len(clean) >= 2:
            like_pat = f"%{clean}%"
            row = self._execute(
                f"SELECT user_id, username, full_name FROM known_users WHERE chat_id = {ph} AND (LOWER(full_name) LIKE {ph} OR username LIKE {ph}) ORDER BY updated_at DESC LIMIT 1",
                (chat_id, like_pat, like_pat),
                fetch="one",
            )
            if row:
                return row
        return None

    def find_user_by_username(self, chat_id: int, username: str) -> dict[str, Any] | None:
        return self.find_user(chat_id, username)

    # --- Recent Messages ---
    def record_message(
        self,
        chat_id: int,
        message_id: int,
        user_id: int | None,
        username: str = "",
        text: str = "",
        is_bot: bool = False,
        file_id: str = "",
    ) -> bool:
        ph = self._ph()
        with self._lock:
            conn = self._connect()
            try:
                cur = conn.cursor(cursor_factory=RealDictCursor) if self._use_pg else conn.cursor()
                cur.execute(
                    f"""
                    INSERT INTO recent_messages (chat_id, message_id, user_id, username, text, is_bot, file_id)
                    VALUES ({ph}, {ph}, {ph}, {ph}, {ph}, {ph}, {ph})
                    ON CONFLICT (chat_id, message_id) DO NOTHING
                    """,
                    (chat_id, message_id, user_id, (username or "").lstrip("@").lower(), text[:1000], bool(is_bot) if self._use_pg else int(bool(is_bot)), file_id),
                )
                inserted = cur.rowcount > 0
                if inserted:
                    # Archive messages evicted beyond the 80-message rolling window so they remain searchable on demand
                    cur.execute(
                        f"""
                        SELECT message_id, username, text, is_bot
                        FROM recent_messages
                        WHERE chat_id = {ph} AND message_id NOT IN (
                            SELECT message_id FROM recent_messages
                            WHERE chat_id = {ph}
                            ORDER BY message_id DESC
                            LIMIT 80
                        )
                        """,
                        (chat_id, chat_id),
                    )
                    evicted = cur.fetchall()
                    for ev in evicted:
                        ev_mid = ev["message_id"] if isinstance(ev, dict) else ev[0]
                        ev_uname = (ev["username"] if isinstance(ev, dict) else ev[1]) or ""
                        ev_text = (ev["text"] if isinstance(ev, dict) else ev[2]) or ""
                        ev_is_bot = bool(ev["is_bot"] if isinstance(ev, dict) else ev[3])
                        if ev_text.strip():
                            ev_role = "Assistant" if ev_is_bot else (f"@{ev_uname}" if ev_uname else "User")
                            cur.execute(
                                f"INSERT INTO chat_archive (chat_id, role, content, message_id) VALUES ({ph}, {ph}, {ph}, {ph})",
                                (chat_id, ev_role, ev_text[:1500], ev_mid),
                            )
                    if evicted:
                        cur.execute(
                            f"""
                            DELETE FROM recent_messages
                            WHERE chat_id = {ph} AND message_id NOT IN (
                                SELECT message_id FROM recent_messages
                                WHERE chat_id = {ph}
                                ORDER BY message_id DESC
                                LIMIT 80
                            )
                            """,
                            (chat_id, chat_id),
                        )
                conn.commit()
                return inserted
            finally:
                self._release(conn)

    def get_recent_messages(self, chat_id: int, limit: int = 10) -> list[dict[str, Any]]:
        ph = self._ph()
        rows = self._execute(
            f"""
            SELECT message_id, user_id, username, text, is_bot, file_id
            FROM recent_messages
            WHERE chat_id = {ph}
            ORDER BY message_id DESC
            LIMIT {ph}
            """,
            (chat_id, limit),
            fetch="all",
        )
        return list(reversed(rows))

    # --- Pending Join Requests ---
    def add_join_request(self, chat_id: int, user_id: int, username: str = "", full_name: str = "") -> None:
        ph = self._ph()
        self._execute(
            f"""
            INSERT INTO pending_join_requests (chat_id, user_id, username, full_name)
            VALUES ({ph}, {ph}, {ph}, {ph})
            ON CONFLICT (chat_id, user_id) DO UPDATE SET
                username = EXCLUDED.username,
                full_name = EXCLUDED.full_name,
                created_at = CURRENT_TIMESTAMP
            """,
            (chat_id, user_id, (username or "").lstrip("@").lower(), (full_name or "").strip()),
        )

    def remove_join_request(self, chat_id: int, user_id: int) -> None:
        ph = self._ph()
        self._execute(
            f"DELETE FROM pending_join_requests WHERE chat_id = {ph} AND user_id = {ph}",
            (chat_id, user_id),
        )

    def get_pending_join_requests(self, chat_id: int) -> list[dict[str, Any]]:
        ph = self._ph()
        return self._execute(
            f"SELECT user_id, username, full_name FROM pending_join_requests WHERE chat_id = {ph} ORDER BY created_at DESC",
            (chat_id,),
            fetch="all",
        )

    # --- Saved Custom Commands ---
    def save_command(self, trigger: str, method: str, params_template: dict[str, Any], description: str = "") -> None:
        ph = self._ph()
        clean_trigger = trigger.strip().lower()
        self._execute(
            f"""
            INSERT INTO saved_commands (trigger, method, params_json, description)
            VALUES ({ph}, {ph}, {ph}, {ph})
            ON CONFLICT (trigger) DO UPDATE SET
                method = EXCLUDED.method,
                params_json = EXCLUDED.params_json,
                description = EXCLUDED.description
            """,
            (clean_trigger, method.strip(), json.dumps(params_template, ensure_ascii=False), description.strip()),
        )
        self._saved_commands_cache = None

    def list_saved_commands(self) -> list[dict[str, Any]]:
        if self._saved_commands_cache is not None:
            return [dict(r) for r in self._saved_commands_cache]
        rows = self._execute(
            "SELECT trigger, method, params_json, description FROM saved_commands ORDER BY trigger ASC",
            fetch="all",
        )
        for r in rows:
            try:
                r["params"] = json.loads(r.get("params_json") or "{}")
            except ValueError:
                r["params"] = {}
        self._saved_commands_cache = rows
        return [dict(r) for r in rows]

    # --- Bot Methods Cache ---
    def cache_method(self, method_name: str, summary: str, params: list[str], source_url: str = "") -> None:
        ph = self._ph()
        self._execute(
            f"""
            INSERT INTO bot_methods_cache (method_name, summary, params_json, source_url)
            VALUES ({ph}, {ph}, {ph}, {ph})
            ON CONFLICT (method_name) DO UPDATE SET
                summary = EXCLUDED.summary,
                params_json = EXCLUDED.params_json,
                source_url = EXCLUDED.source_url,
                updated_at = CURRENT_TIMESTAMP
            """,
            (method_name.strip(), summary.strip(), json.dumps(params, ensure_ascii=False), source_url.strip()),
        )

    def list_cached_methods(self) -> list[dict[str, Any]]:
        return self._execute(
            "SELECT method_name, summary, params_json, source_url FROM bot_methods_cache ORDER BY method_name ASC",
            fetch="all",
        )

    # --- Actions Registry (Single Source of Truth) ---
    def upsert_action(
        self,
        action_name: str,
        category: str,
        description: str = "",
        params: list[str] | None = None,
        source: str = "sync",
        enabled: bool = True,
        preserve_enabled: bool = True,
    ) -> None:
        name = (action_name or "").strip()
        if not name:
            return
        ph = self._ph()
        en_val = bool(enabled) if self._use_pg else (1 if enabled else 0)
        enabled_update = "enabled = actions_registry.enabled," if preserve_enabled else "enabled = EXCLUDED.enabled,"
        self._execute(
            f"""
            INSERT INTO actions_registry (action_name, category, description, params_json, source, enabled)
            VALUES ({ph}, {ph}, {ph}, {ph}, {ph}, {ph})
            ON CONFLICT (action_name) DO UPDATE SET
                category = EXCLUDED.category,
                description = CASE WHEN EXCLUDED.description <> '' THEN EXCLUDED.description ELSE actions_registry.description END,
                params_json = CASE WHEN EXCLUDED.params_json <> '[]' THEN EXCLUDED.params_json ELSE actions_registry.params_json END,
                source = EXCLUDED.source,
                {enabled_update}
                updated_at = CURRENT_TIMESTAMP
            """,
            (
                name,
                (category or "custom_action").strip(),
                (description or "").strip(),
                json.dumps(params or [], ensure_ascii=False),
                (source or "sync").strip(),
                en_val,
            ),
        )
        self._registry_cache.clear()

    def sync_actions_registry(self, actions: list[dict[str, Any]]) -> int:
        count = 0
        for item in actions:
            name = str(item.get("action_name") or "").strip()
            if not name:
                continue
            self.upsert_action(
                action_name=name,
                category=str(item.get("category") or "custom_action"),
                description=str(item.get("description") or ""),
                params=list(item.get("params") or []),
                source=str(item.get("source") or "sync"),
                enabled=bool(item.get("enabled", True)),
                preserve_enabled=True,
            )
            count += 1
        return count

    def list_actions_registry(self, enabled_only: bool = True) -> list[dict[str, Any]]:
        now = time.monotonic()
        cached = self._registry_cache.get(enabled_only)
        if cached and (now - cached[0]) < self._registry_ttl_seconds:
            return cached[1]
        if enabled_only:
            cond = "WHERE enabled = TRUE" if self._use_pg else "WHERE enabled = 1"
        else:
            cond = ""
        rows = self._execute(
            f"SELECT action_name, category, description, params_json, source, enabled, updated_at FROM actions_registry {cond} ORDER BY category ASC, action_name ASC",
            fetch="all",
        ) or []
        out: list[dict[str, Any]] = []
        for r in rows:
            d = dict(r)
            d["enabled"] = bool(d.get("enabled"))
            try:
                d["params"] = json.loads(d.get("params_json") or "[]")
            except Exception:
                d["params"] = []
            out.append(d)
        self._registry_cache[enabled_only] = (now, out)
        return out

    def get_action_registry_entry(self, action_name: str) -> dict[str, Any] | None:
        name = (action_name or "").strip()
        if not name:
            return None
        ph = self._ph()
        row = self._execute(
            f"SELECT action_name, category, description, params_json, source, enabled, updated_at FROM actions_registry WHERE action_name = {ph}",
            (name,),
            fetch="one",
        )
        if not row:
            return None
        d = dict(row)
        d["enabled"] = bool(d.get("enabled"))
        try:
            d["params"] = json.loads(d.get("params_json") or "[]")
        except Exception:
            d["params"] = []
        return d

    # --- Versioned System Prompts (CORE & SKILLS kept separate) ---
    def get_active_prompt(self, prompt_type: str) -> dict[str, Any] | None:
        ptype = (prompt_type or "").strip().lower()
        if not ptype:
            return None
        now = time.monotonic()
        cached = self._prompt_cache.get(ptype)
        if cached and (now - cached[0]) < self._registry_ttl_seconds:
            return cached[1]
        ph = self._ph()
        active_expr = "is_active = TRUE" if self._use_pg else "is_active = 1"
        row = self._execute(
            f"SELECT id, prompt_type, version, content, content_hash, is_active, created_at FROM prompt_versions WHERE prompt_type = {ph} AND {active_expr} ORDER BY version DESC LIMIT 1",
            (ptype,),
            fetch="one",
        )
        res = dict(row) if row else None
        self._prompt_cache[ptype] = (now, res)
        return res

    def sync_prompt_version(self, prompt_type: str, content: str) -> dict[str, Any]:
        import hashlib as _hashlib
        ptype = (prompt_type or "").strip().lower()
        body = (content or "").strip()
        digest = _hashlib.sha256(body.encode("utf-8")).hexdigest()
        current = self.get_active_prompt(ptype)
        if current and current.get("content_hash") == digest:
            return current
        ph = self._ph()
        max_row = self._execute(
            f"SELECT COALESCE(MAX(version), 0) AS max_v FROM prompt_versions WHERE prompt_type = {ph}",
            (ptype,),
            fetch="one",
        )
        next_v = int((max_row or {}).get("max_v") or 0) + 1
        false_val = "FALSE" if self._use_pg else "0"
        true_val = True if self._use_pg else 1
        self._execute(
            f"UPDATE prompt_versions SET is_active = {false_val} WHERE prompt_type = {ph}",
            (ptype,),
        )
        self._execute(
            f"""
            INSERT INTO prompt_versions (prompt_type, version, content, content_hash, is_active)
            VALUES ({ph}, {ph}, {ph}, {ph}, {ph})
            """,
            (ptype, next_v, body, digest, true_val),
        )
        result = {
            "prompt_type": ptype,
            "version": next_v,
            "content": body,
            "content_hash": digest,
            "is_active": True,
        }
        self._prompt_cache[ptype] = (time.monotonic(), result)
        return result

    # --- Chat History ---
    def append_chat_history(self, chat_id: int, role: str, content: str) -> None:
        ph = self._ph()
        self._execute(
            f"INSERT INTO chat_history (chat_id, role, content) VALUES ({ph}, {ph}, {ph})",
            (chat_id, role, content[:1500]),
        )
        # Archive turns evicted beyond the 40-turn active history window
        evicted = self._execute(
            f"""
            SELECT id, role, content FROM chat_history
            WHERE chat_id = {ph} AND id NOT IN (
                SELECT id FROM chat_history
                WHERE chat_id = {ph}
                ORDER BY id DESC
                LIMIT 40
            )
            ORDER BY id ASC
            """,
            (chat_id, chat_id),
            fetch="all",
        )
        for ev in evicted:
            self.archive_chat_entry(chat_id, ev["role"], ev["content"])
        if evicted:
            self._execute(
                f"""
                DELETE FROM chat_history
                WHERE chat_id = {ph} AND id NOT IN (
                    SELECT id FROM chat_history
                    WHERE chat_id = {ph}
                    ORDER BY id DESC
                    LIMIT 40
                )
                """,
                (chat_id, chat_id),
            )

    def get_chat_history(self, chat_id: int, limit: int = 8, max_age_minutes: int | None = 30) -> list[dict[str, str]]:
        ph = self._ph()
        if max_age_minutes and max_age_minutes > 0:
            cutoff = datetime.now(timezone.utc) - timedelta(minutes=int(max_age_minutes))
            cutoff_val = cutoff if self._use_pg else cutoff.strftime("%Y-%m-%d %H:%M:%S")
            rows = self._execute(
                f"SELECT role, content FROM chat_history WHERE chat_id = {ph} AND created_at >= {ph} ORDER BY id DESC LIMIT {ph}",
                (chat_id, cutoff_val, limit),
                fetch="all",
            )
        else:
            rows = self._execute(
                f"SELECT role, content FROM chat_history WHERE chat_id = {ph} ORDER BY id DESC LIMIT {ph}",
                (chat_id, limit),
                fetch="all",
            )
        return list(reversed(rows))

    def clear_chat_history(self, chat_id: int) -> None:
        ph = self._ph()
        old_rows = self._execute(
            f"SELECT role, content FROM chat_history WHERE chat_id = {ph} ORDER BY id ASC",
            (chat_id,),
            fetch="all",
        )
        for r in old_rows:
            self.archive_chat_entry(chat_id, r["role"], r["content"])
        self._execute(f"DELETE FROM chat_history WHERE chat_id = {ph}", (chat_id,))

    # --- Persistent & Temporary (TTL) Memories ---
    def save_memory(self, chat_id: int, key: str, value: str, ttl_seconds: int | None = None) -> None:
        ph = self._ph()
        clean_key = key.strip().lower()[:120]
        expires_at = None
        if ttl_seconds and ttl_seconds > 0:
            dt = datetime.now(timezone.utc) + timedelta(seconds=int(ttl_seconds))
            expires_at = dt if self._use_pg else dt.strftime("%Y-%m-%d %H:%M:%S")
        self._execute(
            f"""
            INSERT INTO memories (chat_id, mem_key, mem_value, expires_at)
            VALUES ({ph}, {ph}, {ph}, {ph})
            ON CONFLICT (chat_id, mem_key) DO UPDATE SET
                mem_value = EXCLUDED.mem_value,
                expires_at = EXCLUDED.expires_at,
                updated_at = CURRENT_TIMESTAMP
            """,
            (chat_id, clean_key, value.strip()[:1000], expires_at),
        )

    def delete_memory(self, chat_id: int, key: str) -> bool:
        ph = self._ph()
        clean = key.strip().lower()
        if not clean:
            return False
        norm_space = clean.replace("_", " ")
        norm_under = clean.replace(" ", "_")
        with self._lock:
            conn = self._connect()
            try:
                cur = conn.cursor(cursor_factory=RealDictCursor) if self._use_pg else conn.cursor()
                cur.execute(
                    f"DELETE FROM memories WHERE chat_id = {ph} AND (mem_key = {ph} OR mem_key = {ph} OR REPLACE(mem_key, '_', ' ') = {ph})",
                    (chat_id, clean, norm_under, norm_space),
                )
                deleted = cur.rowcount > 0
                conn.commit()
                return deleted
            finally:
                self._release(conn)

    def list_memories(self, chat_id: int) -> list[dict[str, Any]]:
        ph = self._ph()
        now_mono = time.monotonic()
        if now_mono - self._last_mem_prune >= 60.0:
            self._last_mem_prune = now_mono
            if self._use_pg:
                self._execute("DELETE FROM memories WHERE expires_at IS NOT NULL AND expires_at <= NOW()")
            else:
                self._execute("DELETE FROM memories WHERE expires_at IS NOT NULL AND expires_at <= CURRENT_TIMESTAMP")
        now_expr = "NOW()" if self._use_pg else "CURRENT_TIMESTAMP"
        return self._execute(
            f"SELECT mem_key, mem_value, expires_at FROM memories WHERE chat_id = {ph} AND (expires_at IS NULL OR expires_at > {now_expr}) ORDER BY updated_at DESC LIMIT 30",
            (chat_id,),
            fetch="all",
        )

    def set_last_target_message(self, chat_id: int, message_id: int) -> None:
        ph = self._ph()
        self._execute(
            f"""
            INSERT INTO chat_state (chat_id, last_target_message_id)
            VALUES ({ph}, {ph})
            ON CONFLICT (chat_id) DO UPDATE SET last_target_message_id = EXCLUDED.last_target_message_id
            """,
            (chat_id, message_id),
        )

    def get_last_target_message(self, chat_id: int) -> int | None:
        ph = self._ph()
        row = self._execute(
            f"SELECT last_target_message_id FROM chat_state WHERE chat_id = {ph}",
            (chat_id,),
            fetch="one",
        )
        return row["last_target_message_id"] if row else None

    def get_previous_message_id(self, chat_id: int, before_message_id: int | None, offset: int = 1) -> int | None:
        ph = self._ph()
        idx = max(1, int(offset)) - 1
        if before_message_id is not None:
            rows = self._execute(
                f"""
                SELECT message_id FROM recent_messages
                WHERE chat_id = {ph} AND message_id < {ph}
                ORDER BY message_id DESC
                LIMIT {ph}
                """,
                (chat_id, before_message_id, idx + 1),
                fetch="all",
            )
        else:
            rows = self._execute(
                f"""
                SELECT message_id FROM recent_messages
                WHERE chat_id = {ph}
                ORDER BY message_id DESC
                LIMIT {ph}
                """,
                (chat_id, idx + 1),
                fetch="all",
            )
        if len(rows) > idx:
            return rows[idx]["message_id"]
        return None

    def get_previous_bot_message_id(
        self, chat_id: int, bot_id: int | None, before_message_id: int | None, offset: int = 1
    ) -> int | None:
        ph = self._ph()
        idx = max(1, int(offset)) - 1
        bot_cond = f"(is_bot = TRUE OR user_id = {ph})" if self._use_pg else f"(is_bot = 1 OR user_id = {ph})"
        if bot_id is None:
            bot_cond = "is_bot = TRUE" if self._use_pg else "is_bot = 1"
            args: tuple[Any, ...] = (chat_id, before_message_id, idx + 1) if before_message_id is not None else (chat_id, idx + 1)
        else:
            args = (chat_id, bot_id, before_message_id, idx + 1) if before_message_id is not None else (chat_id, bot_id, idx + 1)
        if before_message_id is not None:
            rows = self._execute(
                f"""
                SELECT message_id FROM recent_messages
                WHERE chat_id = {ph} AND {bot_cond} AND message_id < {ph}
                ORDER BY message_id DESC
                LIMIT {ph}
                """,
                args,
                fetch="all",
            )
        else:
            rows = self._execute(
                f"""
                SELECT message_id FROM recent_messages
                WHERE chat_id = {ph} AND {bot_cond}
                ORDER BY message_id DESC
                LIMIT {ph}
                """,
                args,
                fetch="all",
            )
        if len(rows) > idx:
            return rows[idx]["message_id"]
        return None

    def get_previous_user_message_id(
        self, chat_id: int, user_id: int | None, before_message_id: int | None, offset: int = 1
    ) -> int | None:
        if user_id is None:
            return None
        ph = self._ph()
        idx = max(1, int(offset)) - 1
        if before_message_id is not None:
            rows = self._execute(
                f"""
                SELECT message_id FROM recent_messages
                WHERE chat_id = {ph} AND user_id = {ph} AND message_id < {ph}
                ORDER BY message_id DESC
                LIMIT {ph}
                """,
                (chat_id, user_id, before_message_id, idx + 1),
                fetch="all",
            )
        else:
            rows = self._execute(
                f"""
                SELECT message_id FROM recent_messages
                WHERE chat_id = {ph} AND user_id = {ph}
                ORDER BY message_id DESC
                LIMIT {ph}
                """,
                (chat_id, user_id, idx + 1),
                fetch="all",
            )
        if len(rows) > idx:
            return rows[idx]["message_id"]
        return None

    def update_message_text(self, chat_id: int, message_id: int, text: str) -> None:
        ph = self._ph()
        self._execute(
            f"UPDATE recent_messages SET text = {ph} WHERE chat_id = {ph} AND message_id = {ph}",
            (text[:1000], chat_id, message_id),
        )

    def link_bot_reply(self, chat_id: int, user_message_id: int, bot_message_id: int) -> None:
        ph = self._ph()
        self._execute(
            f"""
            INSERT INTO bot_reply_links (chat_id, user_message_id, bot_message_id)
            VALUES ({ph}, {ph}, {ph})
            ON CONFLICT (chat_id, user_message_id) DO UPDATE SET bot_message_id = EXCLUDED.bot_message_id
            """,
            (chat_id, user_message_id, bot_message_id),
        )

    def get_bot_reply_id(self, chat_id: int, user_message_id: int) -> int | None:
        ph = self._ph()
        row = self._execute(
            f"SELECT bot_message_id FROM bot_reply_links WHERE chat_id = {ph} AND user_message_id = {ph}",
            (chat_id, user_message_id),
            fetch="one",
        )
        return row["bot_message_id"] if row else None


    # --- Persistent Scheduled Jobs ---
    def _fmt_dt(self, dt: datetime) -> Any:
        utc_dt = dt.astimezone(timezone.utc)
        return utc_dt if self._use_pg else utc_dt.strftime("%Y-%m-%d %H:%M:%S")

    def create_scheduled_job(
        self,
        chat_id: int,
        title: str,
        task_payload: dict[str, Any],
        next_run_at: datetime,
        interval_seconds: int | None = None,
        created_by: int | None = None,
    ) -> int:
        ph = self._ph()
        task_str = json.dumps(task_payload, ensure_ascii=False)
        run_val = self._fmt_dt(next_run_at)
        iv = int(interval_seconds) if interval_seconds and int(interval_seconds) > 0 else None
        with self._lock:
            conn = self._connect()
            try:
                cur = conn.cursor(cursor_factory=RealDictCursor) if self._use_pg else conn.cursor()
                if self._use_pg:
                    cur.execute(
                        f"""
                        INSERT INTO scheduled_jobs (chat_id, created_by, title, task_json, next_run_at, interval_seconds, status)
                        VALUES ({ph}, {ph}, {ph}, {ph}, {ph}, {ph}, 'pending')
                        RETURNING id
                        """,
                        (chat_id, created_by, title[:200], task_str, run_val, iv),
                    )
                    row = cur.fetchone()
                    conn.commit()
                    self._triggers_cache.pop(chat_id, None)
                    self._notify_sched_change()
                    return int(row["id"])
                cur.execute(
                    f"""
                    INSERT INTO scheduled_jobs (chat_id, created_by, title, task_json, next_run_at, interval_seconds, status)
                    VALUES ({ph}, {ph}, {ph}, {ph}, {ph}, {ph}, 'pending')
                    """,
                    (chat_id, created_by, title[:200], task_str, run_val, iv),
                )
                job_id = int(cur.lastrowid)
                conn.commit()
                self._notify_sched_change()
                return job_id
            finally:
                self._release(conn)

    def list_scheduled_jobs(self, chat_id: int, include_done: bool = False) -> list[dict[str, Any]]:
        ph = self._ph()
        where = f"chat_id = {ph}" if include_done else f"chat_id = {ph} AND status = 'pending'"
        rows = self._execute(
            f"SELECT id, chat_id, created_by, title, task_json, next_run_at, interval_seconds, status, last_run_at FROM scheduled_jobs WHERE {where} ORDER BY next_run_at ASC LIMIT 50",
            (chat_id,),
            fetch="all",
        )
        for r in rows:
            try:
                r["task"] = json.loads(r.get("task_json") or "{}")
            except ValueError:
                r["task"] = {}
        return rows

    def cancel_scheduled_job(self, chat_id: int, job_id: int | None = None, title: str = "") -> bool:
        ph = self._ph()
        with self._lock:
            conn = self._connect()
            try:
                cur = conn.cursor(cursor_factory=RealDictCursor) if self._use_pg else conn.cursor()
                if job_id is not None:
                    cur.execute(
                        f"UPDATE scheduled_jobs SET status = 'cancelled' WHERE chat_id = {ph} AND id = {ph} AND status = 'pending'",
                        (chat_id, int(job_id)),
                    )
                elif title.strip():
                    cur.execute(
                        f"UPDATE scheduled_jobs SET status = 'cancelled' WHERE chat_id = {ph} AND LOWER(title) LIKE {ph} AND status = 'pending'",
                        (chat_id, f"%{title.strip().lower()}%"),
                    )
                else:
                    return False
                changed = cur.rowcount > 0
                conn.commit()
                if changed:
                    self._triggers_cache.pop(chat_id, None)
                    self._notify_sched_change()
                return changed
            finally:
                self._release(conn)

    def claim_due_jobs(self, limit: int = 10, now_utc: datetime | None = None) -> list[dict[str, Any]]:
        ph = self._ph()
        now_dt = now_utc or datetime.now(timezone.utc)
        now_val = self._fmt_dt(now_dt)
        with self._lock:
            conn = self._connect()
            try:
                cur = conn.cursor(cursor_factory=RealDictCursor) if self._use_pg else conn.cursor()
                cur.execute(
                    f"""
                    SELECT id, chat_id, created_by, title, task_json, next_run_at, interval_seconds
                    FROM scheduled_jobs
                    WHERE status = 'pending' AND next_run_at <= {ph}
                    ORDER BY next_run_at ASC
                    LIMIT {ph}
                    """,
                    (now_val, limit),
                )
                rows = [dict(r) for r in cur.fetchall()]
                claimed = []
                for r in rows:
                    iv = r.get("interval_seconds")
                    if iv and int(iv) > 0:
                        nxt = self._fmt_dt(now_dt + timedelta(seconds=int(iv)))
                        cur.execute(
                            f"UPDATE scheduled_jobs SET next_run_at = {ph}, last_run_at = {ph} WHERE id = {ph}",
                            (nxt, now_val, r["id"]),
                        )
                    else:
                        cur.execute(
                            f"UPDATE scheduled_jobs SET status = 'done', last_run_at = {ph} WHERE id = {ph}",
                            (now_val, r["id"]),
                        )
                    try:
                        r["task"] = json.loads(r.get("task_json") or "{}")
                    except ValueError:
                        r["task"] = {}
                    claimed.append(r)
                conn.commit()
                self._sched_dirty = True
                return claimed
            finally:
                self._release(conn)

    # --- Persistent Event Triggers ---
    def create_event_trigger(
        self,
        chat_id: int,
        event_type: str,
        title: str,
        task_payload: dict[str, Any],
        filter_text: str = "",
        filter_user_id: int | None = None,
        created_by: int | None = None,
    ) -> int:
        ph = self._ph()
        clean_evt = event_type.strip().lower()
        task_str = json.dumps(task_payload, ensure_ascii=False)
        enabled_val = True if self._use_pg else 1
        with self._lock:
            conn = self._connect()
            try:
                cur = conn.cursor(cursor_factory=RealDictCursor) if self._use_pg else conn.cursor()
                if self._use_pg:
                    cur.execute(
                        f"""
                        INSERT INTO event_triggers (chat_id, created_by, title, event_type, filter_text, filter_user_id, task_json, enabled)
                        VALUES ({ph}, {ph}, {ph}, {ph}, {ph}, {ph}, {ph}, {ph})
                        RETURNING id
                        """,
                        (chat_id, created_by, title[:200], clean_evt, filter_text.strip()[:200], filter_user_id, task_str, enabled_val),
                    )
                    row = cur.fetchone()
                    conn.commit()
                    return int(row["id"])
                cur.execute(
                    f"""
                    INSERT INTO event_triggers (chat_id, created_by, title, event_type, filter_text, filter_user_id, task_json, enabled)
                    VALUES ({ph}, {ph}, {ph}, {ph}, {ph}, {ph}, {ph}, {ph})
                    """,
                    (chat_id, created_by, title[:200], clean_evt, filter_text.strip()[:200], filter_user_id, task_str, enabled_val),
                )
                trig_id = int(cur.lastrowid)
                conn.commit()
                self._triggers_cache.pop(chat_id, None)
                return trig_id
            finally:
                self._release(conn)

    def list_event_triggers(self, chat_id: int, event_type: str | None = None) -> list[dict[str, Any]]:
        cached = self._triggers_cache.get(chat_id)
        if cached is None:
            ph = self._ph()
            enabled_cond = "enabled = TRUE" if self._use_pg else "enabled = 1"
            rows = self._execute(
                f"SELECT id, chat_id, created_by, title, event_type, filter_text, filter_user_id, task_json FROM event_triggers WHERE chat_id = {ph} AND {enabled_cond} ORDER BY id ASC",
                (chat_id,),
                fetch="all",
            )
            for r in rows:
                try:
                    r["task"] = json.loads(r.get("task_json") or "{}")
                except ValueError:
                    r["task"] = {}
            self._triggers_cache[chat_id] = rows
            cached = rows
        if event_type:
            et = event_type.strip().lower()
            return [dict(r) for r in cached if r.get("event_type") == et]
        return [dict(r) for r in cached]

    def update_event_trigger(
        self,
        chat_id: int,
        trigger_id: int | None = None,
        match_title: str = "",
        title: str | None = None,
        event_type: str | None = None,
        filter_text: str | None = None,
        filter_user_id: int | None = None,
        clear_filter_user: bool = False,
        task_payload: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        trigs = self.list_event_triggers(chat_id)
        target = None
        if trigger_id is not None:
            target = next((t for t in trigs if int(t["id"]) == int(trigger_id)), None)
        elif match_title.strip():
            mt = match_title.strip().lower()
            target = next((t for t in trigs if mt in str(t.get("title") or "").lower()), None)
        if not target:
            return None

        new_title = (title.strip()[:200] if isinstance(title, str) and title.strip() else target["title"])
        new_evt = (event_type.strip().lower() if isinstance(event_type, str) and event_type.strip() else target["event_type"])
        new_ftext = (filter_text.strip()[:200] if isinstance(filter_text, str) else target.get("filter_text", ""))
        if clear_filter_user:
            new_fuid = None
        elif filter_user_id is not None:
            new_fuid = int(filter_user_id)
        else:
            new_fuid = target.get("filter_user_id")
        new_task = task_payload if isinstance(task_payload, dict) and task_payload.get("action") else target["task"]
        task_str = json.dumps(new_task, ensure_ascii=False)

        ph = self._ph()
        self._execute(
            f"""
            UPDATE event_triggers
            SET title = {ph}, event_type = {ph}, filter_text = {ph}, filter_user_id = {ph}, task_json = {ph}
            WHERE chat_id = {ph} AND id = {ph}
            """,
            (new_title, new_evt, new_ftext, new_fuid, task_str, chat_id, target["id"]),
        )
        self._triggers_cache.pop(chat_id, None)
        return {
            "id": target["id"],
            "chat_id": chat_id,
            "title": new_title,
            "event_type": new_evt,
            "filter_text": new_ftext,
            "filter_user_id": new_fuid,
            "task": new_task,
        }

    def delete_event_trigger(self, chat_id: int, trigger_id: int | None = None, title: str = "") -> bool:
        ph = self._ph()
        with self._lock:
            conn = self._connect()
            try:
                cur = conn.cursor(cursor_factory=RealDictCursor) if self._use_pg else conn.cursor()
                if trigger_id is not None:
                    cur.execute(
                        f"DELETE FROM event_triggers WHERE chat_id = {ph} AND id = {ph}",
                        (chat_id, int(trigger_id)),
                    )
                elif title.strip():
                    cur.execute(
                        f"DELETE FROM event_triggers WHERE chat_id = {ph} AND LOWER(title) LIKE {ph}",
                        (chat_id, f"%{title.strip().lower()}%"),
                    )
                else:
                    return False
                changed = cur.rowcount > 0
                conn.commit()
                if changed:
                    self._triggers_cache.pop(chat_id, None)
                return changed
            finally:
                self._release(conn)

    # --- Chat Listening & Response Settings ---
    def migrate_chat_settings_to_smart_v1(self) -> int:
        """One-time cleanup: reset stale off/mention_only/owner-locked chat_settings rows to public smart mode."""
        marker_key = "migration_smart_mode_v1"
        if self.get_active_prompt(marker_key):
            return 0
        ph = self._ph()
        true_val = True if self._use_pg else 1
        self._execute(
            f"""
            UPDATE chat_settings
            SET watch_all_messages = {ph},
                response_mode = 'smart',
                allowed_user_id = -1,
                updated_at = CURRENT_TIMESTAMP
            """,
            (true_val,),
        )
        self._execute(
            f"""
            INSERT INTO chat_settings (chat_id, watch_all_messages, response_mode, allowed_user_id)
            VALUES (0, {ph}, 'smart', -1)
            ON CONFLICT (chat_id) DO UPDATE SET
                watch_all_messages = EXCLUDED.watch_all_messages,
                response_mode = EXCLUDED.response_mode,
                allowed_user_id = EXCLUDED.allowed_user_id,
                updated_at = CURRENT_TIMESTAMP
            """,
            (true_val,),
        )
        self.sync_prompt_version(marker_key, "done")
        self._settings_cache.clear()
        return 1

    def get_chat_settings(self, chat_id: int, is_private: bool = False) -> dict[str, Any]:
        if chat_id in self._settings_cache:
            return dict(self._settings_cache[chat_id])
        ph = self._ph()
        row = self._execute(
            f"SELECT chat_id, watch_all_messages, response_mode, allowed_user_id, learning_mode, last_learned_msg_id FROM chat_settings WHERE chat_id = {ph}",
            (chat_id,),
            fetch="one",
        )
        if not row:
            scope_id = -1 if is_private else 0
            row = self._execute(
                f"SELECT chat_id, watch_all_messages, response_mode, allowed_user_id, learning_mode, last_learned_msg_id FROM chat_settings WHERE chat_id = {ph}",
                (scope_id,),
                fetch="one",
            )
        if not row:
            return {
                "chat_id": chat_id,
                "watch_all_messages": True,
                "response_mode": "smart",
                "allowed_user_id": None,
                "learning_mode": False,
                "last_learned_msg_id": None,
            }
        res = {
            "chat_id": row["chat_id"],
            "watch_all_messages": bool(row["watch_all_messages"]),
            "response_mode": str(row.get("response_mode") or "smart"),
            "allowed_user_id": row.get("allowed_user_id"),
            "learning_mode": bool(row.get("learning_mode")),
            "last_learned_msg_id": row.get("last_learned_msg_id"),
        }
        self._settings_cache[chat_id] = res
        return dict(res)

    def set_chat_settings(
        self,
        chat_id: int,
        watch_all_messages: bool | None = None,
        response_mode: str | None = None,
        allowed_user_id: int | None = None,
        clear_allowed_user: bool = False,
        learning_mode: bool | None = None,
        last_learned_msg_id: int | None = None,
    ) -> dict[str, Any]:
        cur = self.get_chat_settings(chat_id, is_private=(chat_id == -1))
        new_watch = cur["watch_all_messages"] if watch_all_messages is None else bool(watch_all_messages)
        new_mode = cur["response_mode"] if response_mode is None else str(response_mode).strip().lower()
        new_learn = bool(cur.get("learning_mode")) if learning_mode is None else bool(learning_mode)
        new_last_learned = cur.get("last_learned_msg_id") if last_learned_msg_id is None else int(last_learned_msg_id)
        if clear_allowed_user:
            new_uid = None
        elif allowed_user_id is not None:
            new_uid = int(allowed_user_id)
        else:
            new_uid = cur.get("allowed_user_id")

        ph = self._ph()
        watch_val = new_watch if self._use_pg else int(new_watch)
        learn_val = new_learn if self._use_pg else int(new_learn)
        self._execute(
            f"""
            INSERT INTO chat_settings (chat_id, watch_all_messages, response_mode, allowed_user_id, learning_mode, last_learned_msg_id)
            VALUES ({ph}, {ph}, {ph}, {ph}, {ph}, {ph})
            ON CONFLICT (chat_id) DO UPDATE SET
                watch_all_messages = EXCLUDED.watch_all_messages,
                response_mode = EXCLUDED.response_mode,
                allowed_user_id = EXCLUDED.allowed_user_id,
                learning_mode = EXCLUDED.learning_mode,
                last_learned_msg_id = EXCLUDED.last_learned_msg_id,
                updated_at = CURRENT_TIMESTAMP
            """,
            (chat_id, watch_val, new_mode, new_uid, learn_val, new_last_learned),
        )
        if chat_id in (0, -1):
            self._settings_cache.clear()
        else:
            self._settings_cache.pop(chat_id, None)
        return {
            "chat_id": chat_id,
            "watch_all_messages": new_watch,
            "response_mode": new_mode,
            "allowed_user_id": new_uid,
            "learning_mode": new_learn,
            "last_learned_msg_id": new_last_learned,
        }

    # --- Persistent Ephemeral Message Deletes ---
    def schedule_message_delete(self, chat_id: int, message_id: int, delete_at: datetime) -> None:
        ph = self._ph()
        dt_val = self._fmt_dt(delete_at)
        self._execute(
            f"""
            INSERT INTO scheduled_deletes (chat_id, message_id, delete_at)
            VALUES ({ph}, {ph}, {ph})
            ON CONFLICT (chat_id, message_id) DO UPDATE SET delete_at = EXCLUDED.delete_at
            """,
            (chat_id, message_id, dt_val),
        )
        self._notify_sched_change()

    def remove_scheduled_delete(self, chat_id: int, message_id: int) -> None:
        ph = self._ph()
        self._execute(
            f"DELETE FROM scheduled_deletes WHERE chat_id = {ph} AND message_id = {ph}",
            (chat_id, message_id),
        )
        self._notify_sched_change()

    def claim_due_deletes(self, limit: int = 20, now_utc: datetime | None = None) -> list[dict[str, Any]]:
        ph = self._ph()
        now_dt = now_utc or datetime.now(timezone.utc)
        now_val = self._fmt_dt(now_dt)
        with self._lock:
            conn = self._connect()
            try:
                cur = conn.cursor(cursor_factory=RealDictCursor) if self._use_pg else conn.cursor()
                cur.execute(
                    f"""
                    SELECT id, chat_id, message_id, delete_at
                    FROM scheduled_deletes
                    WHERE delete_at <= {ph}
                    ORDER BY delete_at ASC
                    LIMIT {ph}
                    """,
                    (now_val, limit),
                )
                rows = [dict(r) for r in cur.fetchall()]
                for r in rows:
                    cur.execute(f"DELETE FROM scheduled_deletes WHERE id = {ph}", (r["id"],))
                conn.commit()
                self._sched_dirty = True
                return rows
            finally:
                self._release(conn)

    # --- Observation / Learning Mode & Review Drafts ---
    def get_messages_for_learning(self, chat_id: int, limit: int = 100) -> list[dict[str, Any]]:
        settings = self.get_chat_settings(chat_id)
        since_id = settings.get("last_learned_msg_id")
        ph = self._ph()
        if since_id:
            rows = self._execute(
                f"""
                SELECT message_id, user_id, username, text, is_bot, created_at
                FROM recent_messages
                WHERE chat_id = {ph} AND message_id > {ph} AND text <> ''
                ORDER BY message_id ASC
                LIMIT {ph}
                """,
                (chat_id, int(since_id), limit),
                fetch="all",
            )
        else:
            rows = self._execute(
                f"""
                SELECT message_id, user_id, username, text, is_bot, created_at
                FROM recent_messages
                WHERE chat_id = {ph} AND text <> ''
                ORDER BY message_id DESC
                LIMIT {ph}
                """,
                (chat_id, limit),
                fetch="all",
            )
            rows = list(reversed(rows))
        return rows

    def create_learning_draft(
        self,
        chat_id: int,
        source_label: str,
        summary: str,
        draft_data: dict[str, Any],
        created_by: int | None = None,
    ) -> dict[str, Any]:
        ph = self._ph()
        items_json = json.dumps(draft_data, ensure_ascii=False)
        if self._use_pg:
            row = self._execute(
                f"""
                INSERT INTO learning_drafts (chat_id, source_label, summary, items_json, status, created_by)
                VALUES ({ph}, {ph}, {ph}, {ph}, 'pending', {ph})
                RETURNING id, chat_id, source_label, summary, items_json, status, created_by, created_at
                """,
                (chat_id, source_label[:200], summary[:1000], items_json, created_by),
                fetch="one",
            )
        else:
            self._execute(
                f"""
                INSERT INTO learning_drafts (chat_id, source_label, summary, items_json, status, created_by)
                VALUES ({ph}, {ph}, {ph}, {ph}, 'pending', {ph})
                """,
                (chat_id, source_label[:200], summary[:1000], items_json, created_by),
            )
            row = self._execute(
                f"SELECT id, chat_id, source_label, summary, items_json, status, created_by, created_at FROM learning_drafts WHERE chat_id = {ph} ORDER BY id DESC LIMIT 1",
                (chat_id,),
                fetch="one",
            )
        row["items"] = json.loads(row.get("items_json") or "{}")
        return row

    def get_learning_draft(self, chat_id: int, draft_id: int) -> dict[str, Any] | None:
        ph = self._ph()
        row = self._execute(
            f"SELECT id, chat_id, source_label, summary, items_json, status, created_by, created_at FROM learning_drafts WHERE chat_id = {ph} AND id = {ph}",
            (chat_id, draft_id),
            fetch="one",
        )
        if not row:
            return None
        row["items"] = json.loads(row.get("items_json") or "{}")
        return row

    def list_learning_drafts(self, chat_id: int, status: str | None = None, limit: int = 15) -> list[dict[str, Any]]:
        ph = self._ph()
        if status:
            rows = self._execute(
                f"SELECT id, chat_id, source_label, summary, items_json, status, created_by, created_at FROM learning_drafts WHERE chat_id = {ph} AND status = {ph} ORDER BY id DESC LIMIT {ph}",
                (chat_id, status, limit),
                fetch="all",
            )
        else:
            rows = self._execute(
                f"SELECT id, chat_id, source_label, summary, items_json, status, created_by, created_at FROM learning_drafts WHERE chat_id = {ph} ORDER BY id DESC LIMIT {ph}",
                (chat_id, limit),
                fetch="all",
            )
        for r in rows:
            r["items"] = json.loads(r.get("items_json") or "{}")
        return rows

    def update_learning_draft_status(self, chat_id: int, draft_id: int, status: str) -> bool:
        ph = self._ph()
        row = self.get_learning_draft(chat_id, draft_id)
        if not row:
            return False
        self._execute(
            f"UPDATE learning_drafts SET status = {ph} WHERE chat_id = {ph} AND id = {ph}",
            (status, chat_id, draft_id),
        )
        return True

    # --- Message Reactions (Live Telegram Reaction Tracking) ---
    def record_message_reaction(
        self,
        chat_id: int,
        message_id: int,
        user_id: int,
        username: str = "",
        full_name: str = "",
        emojis: list[str] | None = None,
    ) -> None:
        ph = self._ph()
        clean_emojis = [str(e).strip() for e in (emojis or []) if str(e).strip()]
        if not clean_emojis:
            self._execute(
                f"DELETE FROM message_reactions WHERE chat_id = {ph} AND message_id = {ph} AND user_id = {ph}",
                (chat_id, message_id, user_id),
            )
            return
        self._execute(
            f"""
            INSERT INTO message_reactions (chat_id, message_id, user_id, username, full_name, emojis_json)
            VALUES ({ph}, {ph}, {ph}, {ph}, {ph}, {ph})
            ON CONFLICT (chat_id, message_id, user_id) DO UPDATE SET
                username = CASE WHEN EXCLUDED.username <> '' THEN EXCLUDED.username ELSE message_reactions.username END,
                full_name = CASE WHEN EXCLUDED.full_name <> '' THEN EXCLUDED.full_name ELSE message_reactions.full_name END,
                emojis_json = EXCLUDED.emojis_json,
                updated_at = CURRENT_TIMESTAMP
            """,
            (
                chat_id,
                message_id,
                user_id,
                (username or "").lstrip("@").lower().strip(),
                (full_name or "").strip(),
                json.dumps(clean_emojis, ensure_ascii=False),
            ),
        )

    def get_message_reactions(self, chat_id: int, message_id: int) -> list[dict[str, Any]]:
        ph = self._ph()
        rows = self._execute(
            f"""
            SELECT message_id, user_id, username, full_name, emojis_json, updated_at
            FROM message_reactions
            WHERE chat_id = {ph} AND message_id = {ph}
            ORDER BY updated_at DESC
            """,
            (chat_id, message_id),
            fetch="all",
        )
        out: list[dict[str, Any]] = []
        for r in rows:
            try:
                emojis = json.loads(r.get("emojis_json") or "[]")
            except ValueError:
                emojis = []
            out.append({
                "message_id": r["message_id"],
                "user_id": r["user_id"],
                "username": f"@{r['username']}" if r.get("username") else "",
                "full_name": r.get("full_name") or "",
                "emojis": emojis,
                "updated_at": str(r.get("updated_at") or ""),
            })
        return out

    def get_recent_reactions(self, chat_id: int, limit: int = 12) -> list[dict[str, Any]]:
        ph = self._ph()
        rows = self._execute(
            f"""
            SELECT message_id, user_id, username, full_name, emojis_json, updated_at
            FROM message_reactions
            WHERE chat_id = {ph}
            ORDER BY updated_at DESC
            LIMIT {ph}
            """,
            (chat_id, limit),
            fetch="all",
        )
        out: list[dict[str, Any]] = []
        for r in rows:
            try:
                emojis = json.loads(r.get("emojis_json") or "[]")
            except ValueError:
                emojis = []
            out.append({
                "message_id": r["message_id"],
                "user_id": r["user_id"],
                "username": f"@{r['username']}" if r.get("username") else "",
                "full_name": r.get("full_name") or "",
                "emojis": emojis,
                "updated_at": str(r.get("updated_at") or ""),
            })
        return out

    # --- Chat Archive (On-demand recall, never auto-fed into every prompt) ---
    def archive_chat_entry(
        self,
        chat_id: int,
        role: str,
        content: str,
        message_id: int | None = None,
    ) -> None:
        text = (content or "").strip()
        if not text:
            return
        ph = self._ph()
        self._execute(
            f"INSERT INTO chat_archive (chat_id, role, content, message_id) VALUES ({ph}, {ph}, {ph}, {ph})",
            (chat_id, (role or "User")[:100], text[:1500], message_id),
        )

    def search_chat_archive(self, chat_id: int, query: str = "", limit: int = 12) -> list[dict[str, Any]]:
        ph = self._ph()
        lim = max(1, min(int(limit or 12), 25))
        q = (query or "").strip()
        if q:
            pattern = f"%{q}%"
            if self._use_pg:
                rows = self._execute(
                    f"""
                    SELECT role, content, message_id, created_at
                    FROM chat_archive
                    WHERE chat_id = {ph} AND (content ILIKE {ph} OR role ILIKE {ph})
                    ORDER BY id DESC
                    LIMIT {ph}
                    """,
                    (chat_id, pattern, pattern, lim),
                    fetch="all",
                )
            else:
                rows = self._execute(
                    f"""
                    SELECT role, content, message_id, created_at
                    FROM chat_archive
                    WHERE chat_id = {ph} AND (LOWER(content) LIKE LOWER({ph}) OR LOWER(role) LIKE LOWER({ph}))
                    ORDER BY id DESC
                    LIMIT {ph}
                    """,
                    (chat_id, pattern, pattern, lim),
                    fetch="all",
                )
        else:
            rows = self._execute(
                f"""
                SELECT role, content, message_id, created_at
                FROM chat_archive
                WHERE chat_id = {ph}
                ORDER BY id DESC
                LIMIT {ph}
                """,
                (chat_id, lim),
                fetch="all",
            )
        return [
            {
                "role": r.get("role") or "",
                "content": r.get("content") or "",
                "message_id": r.get("message_id"),
                "created_at": str(r.get("created_at") or ""),
            }
            for r in reversed(rows)
        ]

    def count_chat_archive(self, chat_id: int) -> int:
        ph = self._ph()
        row = self._execute(
            f"SELECT COUNT(*) AS cnt FROM chat_archive WHERE chat_id = {ph}",
            (chat_id,),
            fetch="one",
        )
        return int(row["cnt"]) if row else 0


    # --- Custom Emoji Packs & One-Word Tags ---
    def upsert_custom_emoji(
        self,
        pack_name: str,
        custom_emoji_id: str,
        fallback_emoji: str = "",
        tag: str = "",
        description: str = "",
        thumb_file_id: str = "",
    ) -> int:
        import re as _re
        ph = self._ph()
        ceid = str(custom_emoji_id).strip()
        pname = str(pack_name).strip()
        tfid = str(thumb_file_id or "").strip()
        clean_tag = _re.sub(r"[^a-z0-9_-]", "", (tag or "").strip().lower())
        existing = self._execute(
            f"SELECT id, tag, description, thumb_file_id FROM custom_emojis WHERE custom_emoji_id = {ph}",
            (ceid,),
            fetch="one",
        )
        if existing:
            new_tag = clean_tag if clean_tag else (existing.get("tag") or "")
            new_desc = (description or "").strip() or (existing.get("description") or "")
            new_tfid = tfid or (existing.get("thumb_file_id") or "")
            self._execute(
                f"UPDATE custom_emojis SET pack_name = {ph}, fallback_emoji = {ph}, thumb_file_id = {ph}, tag = {ph}, description = {ph} WHERE id = {ph}",
                (pname, (fallback_emoji or "").strip(), new_tfid, new_tag, new_desc[:300], existing["id"]),
            )
            return int(existing["id"])
        self._execute(
            f"INSERT INTO custom_emojis (pack_name, custom_emoji_id, fallback_emoji, thumb_file_id, tag, description) VALUES ({ph}, {ph}, {ph}, {ph}, {ph}, {ph})",
            (pname, ceid, (fallback_emoji or "").strip(), tfid, clean_tag, (description or "").strip()[:300]),
        )
        row = self._execute(
            f"SELECT id FROM custom_emojis WHERE custom_emoji_id = {ph}",
            (ceid,),
            fetch="one",
        )
        return int(row["id"]) if row else 0

    def list_custom_emojis(
        self,
        pack_name: str = "",
        only_tagged: bool = False,
        only_untagged: bool = False,
        limit: int = 200,
    ) -> list[dict[str, Any]]:
        ph = self._ph()
        lim = max(1, min(int(limit or 200), 300))
        clauses: list[str] = []
        params: list[Any] = []
        if (pack_name or "").strip():
            clauses.append(f"LOWER(pack_name) = LOWER({ph})")
            params.append(pack_name.strip())
        if only_tagged:
            clauses.append("tag <> ''")
        if only_untagged:
            clauses.append("(tag IS NULL OR tag = '')")
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(lim)
        rows = self._execute(
            f"SELECT id, pack_name, custom_emoji_id, fallback_emoji, thumb_file_id, tag, description FROM custom_emojis {where} ORDER BY id ASC LIMIT {ph}",
            tuple(params),
            fetch="all",
        )
        return [
            {
                "id": int(r["id"]),
                "pack_name": r.get("pack_name") or "",
                "custom_emoji_id": str(r.get("custom_emoji_id") or ""),
                "fallback_emoji": r.get("fallback_emoji") or "",
                "thumb_file_id": r.get("thumb_file_id") or "",
                "tag": r.get("tag") or "",
                "description": r.get("description") or "",
            }
            for r in rows
        ]

    def tag_custom_emoji(self, ref: str | int, tag: str, description: str = "") -> dict[str, Any] | None:
        import re as _re
        ph = self._ph()
        raw_ref = str(ref).strip().lstrip("#")
        clean_tag = _re.sub(r"[^a-z0-9_-]", "", (tag or "").strip().lower().split()[0] if (tag or "").strip() else "")
        if not raw_ref or not clean_tag:
            return None
        row = None
        if raw_ref.isdigit():
            row = self._execute(
                f"SELECT id, pack_name, custom_emoji_id, fallback_emoji FROM custom_emojis WHERE id = {ph} OR custom_emoji_id = {ph} LIMIT 1",
                (int(raw_ref), raw_ref),
                fetch="one",
            )
        else:
            row = self._execute(
                f"SELECT id, pack_name, custom_emoji_id, fallback_emoji FROM custom_emojis WHERE custom_emoji_id = {ph} OR fallback_emoji = {ph} LIMIT 1",
                (raw_ref, raw_ref),
                fetch="one",
            )
        if not row:
            return None
        self._execute(
            f"UPDATE custom_emojis SET tag = {ph}, description = {ph} WHERE id = {ph}",
            (clean_tag, (description or "").strip()[:300], row["id"]),
        )
        return {
            "id": int(row["id"]),
            "pack_name": row.get("pack_name") or "",
            "custom_emoji_id": str(row.get("custom_emoji_id") or ""),
            "fallback_emoji": row.get("fallback_emoji") or "",
            "tag": clean_tag,
            "description": (description or "").strip()[:300],
        }

    def delete_custom_emoji(self, ref: str | int) -> bool:
        ph = self._ph()
        raw_ref = str(ref).strip().lstrip("#")
        if not raw_ref:
            return False
        if raw_ref.isdigit():
            row = self._execute(
                f"SELECT id FROM custom_emojis WHERE id = {ph} OR custom_emoji_id = {ph} LIMIT 1",
                (int(raw_ref), raw_ref),
                fetch="one",
            )
        else:
            row = self._execute(
                f"SELECT id FROM custom_emojis WHERE custom_emoji_id = {ph} LIMIT 1",
                (raw_ref,),
                fetch="one",
            )
        if not row:
            return False
        self._execute(f"DELETE FROM custom_emojis WHERE id = {ph}", (row["id"],))
        return True

    def reset_custom_emoji_tags(self, pack_name: str = "") -> int:
        ph = self._ph()
        pname = (pack_name or "").strip()
        if pname:
            rows = self._execute(
                f"SELECT COUNT(*) AS cnt FROM custom_emojis WHERE LOWER(pack_name) = LOWER({ph}) AND (tag <> '' OR description <> '')",
                (pname,),
                fetch="one",
            )
            self._execute(
                f"UPDATE custom_emojis SET tag = '', description = '' WHERE LOWER(pack_name) = LOWER({ph})",
                (pname,),
            )
        else:
            rows = self._execute(
                "SELECT COUNT(*) AS cnt FROM custom_emojis WHERE tag <> '' OR description <> ''",
                (),
                fetch="one",
            )
            self._execute("UPDATE custom_emojis SET tag = '', description = ''", ())
        return int((rows or {}).get("cnt") or 0)

    def resolve_custom_emojis_in_text(self, text: str) -> str:
        import re as _re
        s = text or ""
        if not s:
            return s
        tagged = self.list_custom_emojis(only_tagged=True, limit=300)
        by_tag: dict[str, dict[str, Any]] = {}
        by_fallback: dict[str, dict[str, Any]] = {}
        for item in tagged:
            t = (item.get("tag") or "").lower()
            if t and t not in by_tag:
                by_tag[t] = item
            fb = (item.get("fallback_emoji") or "").strip()
            if fb and fb not in by_fallback and str(item.get("custom_emoji_id") or "").isdigit():
                by_fallback[fb] = item

        has_token = "{{emoji:" in s
        has_fb = any(fb in s for fb in by_fallback) if by_fallback else False
        if not has_token and not has_fb:
            return s

        if has_token:
            def _repl(m: _re.Match[str]) -> str:
                t = m.group(1).strip().lower()
                item = by_tag.get(t)
                if not item:
                    return ""
                fb = item.get("fallback_emoji") or "✨"
                ceid = item["custom_emoji_id"]
                return f'<tg-emoji emoji-id="{ceid}">{fb}</tg-emoji>'
            s = _re.sub(r"\{\{emoji:([a-zA-Z0-9_-]+)\}\}", _repl, s)

        if by_fallback and any(fb in s for fb in by_fallback):
            stashed: dict[str, str] = {}
            def _stash(m: _re.Match[str]) -> str:
                tok = f"\x00CE_STASH_{len(stashed)}\x00"
                stashed[tok] = m.group(0)
                return tok
            s = _re.sub(r'```[\s\S]*?```|`[^`\n]+`|<tg-emoji\s+emoji-id="\d+">.*?</tg-emoji>', _stash, s)
            fb_keys = sorted(by_fallback.keys(), key=len, reverse=True)
            fb_re = _re.compile("|".join(_re.escape(k) for k in fb_keys))
            def _fb_repl(m: _re.Match[str]) -> str:
                item = by_fallback[m.group(0)]
                return f'<tg-emoji emoji-id="{item["custom_emoji_id"]}">{m.group(0)}</tg-emoji>'
            s = fb_re.sub(_fb_repl, s)
            for tok, orig in stashed.items():
                s = s.replace(tok, orig)

        return s
