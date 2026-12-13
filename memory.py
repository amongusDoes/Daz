import hashlib
import json
import math
import re
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

VECTOR_DIM = 256


def _embed_text(text: str, dim: int = VECTOR_DIM) -> list[float]:
    """Fast deterministic semantic hash embedding (words, bigrams, char-3grams) for pgvector."""
    vec = [0.0] * dim
    tokens = re.findall(r"[a-z0-9_]+", (text or "").lower())
    if not tokens:
        vec[0] = 1.0
        return vec

    features: list[tuple[str, float]] = []
    for tok in tokens:
        features.append((f"w:{tok}", 1.5))
        if len(tok) >= 4:
            for i in range(len(tok) - 2):
                features.append((f"c:{tok[i:i+3]}", 0.5))
    for i in range(len(tokens) - 1):
        features.append((f"b:{tokens[i]}_{tokens[i+1]}", 1.2))

    for feat, weight in features:
        digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
        h = int.from_bytes(digest, "little")
        idx = h % dim
        sign = 1.0 if ((h >> 8) & 1) == 0 else -1.0
        vec[idx] += sign * weight

    norm = math.sqrt(sum(v * v for v in vec))
    if norm <= 1e-12:
        vec[0] = 1.0
        return vec
    return [round(v / norm, 6) for v in vec]


def _vector_literal(vec: list[float]) -> str:
    return "[" + ",".join(f"{v:.6f}" for v in vec) + "]"


def _cosine_sim(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


class MemoryStore:
    """Thread-safe persistent store (pooled PostgreSQL via DATABASE_URL, or SQLite fallback) with read-through cache."""

    def __init__(self, db_path: Path, database_url: str = "") -> None:
        self.db_path = db_path
        self.database_url = database_url.strip()
        if self.database_url.startswith("postgres://"):
            self.database_url = "postgresql://" + self.database_url[len("postgres://"):]
        self.is_postgres = self.database_url.startswith("postgresql://")
        self._pg_pool: Any = None
        self._lock = threading.Lock()
        self._active_provider_cache: dict[str, Any] | None = None
        self._active_provider_cached = False
        self._facts_cache: dict[str, str] | None = None
        self._learnings_cache: list[dict[str, Any]] | None = None
        self._apis_cache: list[dict[str, Any]] | None = None
        self._wake_words_cache: list[str] | None = None
        self._internal_facts_cache: dict[str, str] | None = None
        self._chat_rules_cache: dict[int, str] | None = None
        self._user_rules_cache: dict[int, dict[str, Any]] | None = None
        self._owner_instructions_cache: list[dict[str, Any]] | None = None
        self._prompt_modules_cache: list[dict[str, Any]] | None = None
        self.has_pgvector = False
        if self.is_postgres:
            self._init_pg_pool()
        self._init_db()
        self._seed_default_wake_words()

    def _init_pg_pool(self) -> None:
        from psycopg2.extras import RealDictCursor
        from psycopg2.pool import ThreadedConnectionPool

        self._pg_pool = ThreadedConnectionPool(
            minconn=1,
            maxconn=6,
            dsn=self.database_url,
            cursor_factory=RealDictCursor,
            connect_timeout=10,
            keepalives=1,
            keepalives_idle=30,
            keepalives_interval=10,
            keepalives_count=5,
        )

    def _ph(self, sql: str) -> str:
        return sql.replace("?", "%s") if self.is_postgres else sql

    def _exec(self, sql: str, params: tuple[Any, ...] = (), fetch: str = "none") -> Any:
        q = self._ph(sql)
        if self.is_postgres:
            last_exc: Exception | None = None
            for attempt in range(2):
                conn = self._pg_pool.getconn()
                broken = False
                try:
                    with conn:
                        with conn.cursor() as cur:
                            cur.execute(q, params or None)
                            if fetch == "one":
                                row = cur.fetchone()
                                return dict(row) if row else None
                            if fetch == "all":
                                return [dict(r) for r in cur.fetchall()]
                            return cur.rowcount
                except Exception as exc:
                    broken = True
                    last_exc = exc
                    if attempt == 0:
                        try:
                            self._pg_pool.putconn(conn, close=True)
                        except Exception:
                            pass
                        continue
                    raise
                finally:
                    if not broken:
                        try:
                            self._pg_pool.putconn(conn)
                        except Exception:
                            pass
            if last_exc:
                raise last_exc

        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            with conn:
                cur = conn.execute(q, params)
                if fetch == "one":
                    row = cur.fetchone()
                    return dict(row) if row else None
                if fetch == "all":
                    return [dict(r) for r in cur.fetchall()]
                return cur.rowcount
        finally:
            conn.close()

    def _init_db(self) -> None:
        if self.is_postgres:
            try:
                self._exec("CREATE EXTENSION IF NOT EXISTS vector")
                self.has_pgvector = True
            except Exception:
                self.has_pgvector = False
            vec_col = f"vector({VECTOR_DIM})" if self.has_pgvector else "TEXT" 
            self._exec(
                """
                CREATE TABLE IF NOT EXISTS chat_history (
                    id SERIAL PRIMARY KEY,
                    chat_id BIGINT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            self._exec(
                """
                CREATE INDEX IF NOT EXISTS idx_chat_history_chat_id
                ON chat_history (chat_id, id)
                """
            )
            self._exec(
                """
                CREATE TABLE IF NOT EXISTS facts (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            self._exec(
                """
                CREATE TABLE IF NOT EXISTS learnings (
                    topic TEXT PRIMARY KEY,
                    category TEXT NOT NULL DEFAULT 'general',
                    lesson TEXT NOT NULL,
                    use_count INTEGER NOT NULL DEFAULT 1,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            self._exec(
                """
                CREATE TABLE IF NOT EXISTS ai_providers (
                    name TEXT PRIMARY KEY,
                    provider_type TEXT NOT NULL,
                    base_url TEXT NOT NULL DEFAULT '',
                    api_key TEXT NOT NULL DEFAULT '',
                    model TEXT NOT NULL DEFAULT '',
                    is_active INTEGER NOT NULL DEFAULT 0,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            self._exec(
                """
                CREATE TABLE IF NOT EXISTS custom_apis (
                    name TEXT PRIMARY KEY,
                    use_case TEXT NOT NULL,
                    base_url TEXT NOT NULL,
                    http_method TEXT NOT NULL DEFAULT 'GET',
                    params_template TEXT NOT NULL DEFAULT '{}',
                    headers_json TEXT NOT NULL DEFAULT '{}',
                    response_hint TEXT NOT NULL DEFAULT '',
                    use_count INTEGER NOT NULL DEFAULT 1,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            self._exec(
                """
                CREATE TABLE IF NOT EXISTS wake_words (
                    word TEXT PRIMARY KEY,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            self._exec(
                """
                CREATE TABLE IF NOT EXISTS chat_access_rules (
                    chat_id BIGINT PRIMARY KEY,
                    mode TEXT NOT NULL DEFAULT 'owner_only',
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            self._exec(
                """
                CREATE TABLE IF NOT EXISTS user_access_rules (
                    user_id BIGINT PRIMARY KEY,
                    username TEXT NOT NULL DEFAULT '',
                    display_name TEXT NOT NULL DEFAULT '',
                    allow_private INTEGER NOT NULL DEFAULT 1,
                    allow_group INTEGER NOT NULL DEFAULT 1,
                    allowed_chat_id BIGINT NOT NULL DEFAULT 0,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            self._exec(
                """
                CREATE TABLE IF NOT EXISTS automation_rules (
                    id SERIAL PRIMARY KEY,
                    trigger_type TEXT NOT NULL,
                    chat_id BIGINT NOT NULL DEFAULT 0,
                    target_user_id BIGINT NOT NULL DEFAULT 0,
                    target_username TEXT NOT NULL DEFAULT '',
                    target_name TEXT NOT NULL DEFAULT '',
                    action_type TEXT NOT NULL,
                    params_json TEXT NOT NULL DEFAULT '{}',
                    keyword_filter TEXT NOT NULL DEFAULT '',
                    one_shot INTEGER NOT NULL DEFAULT 0,
                    notify_owner INTEGER NOT NULL DEFAULT 1,
                    active INTEGER NOT NULL DEFAULT 1,
                    fired_count INTEGER NOT NULL DEFAULT 0,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            self._exec(
                """
                CREATE TABLE IF NOT EXISTS scheduled_tasks (
                    id SERIAL PRIMARY KEY,
                    target_chat_id BIGINT NOT NULL,
                    message TEXT NOT NULL,
                    run_at DOUBLE PRECISION NOT NULL,
                    repeat_interval_sec INTEGER NOT NULL DEFAULT 0,
                    active INTEGER NOT NULL DEFAULT 1,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            self._exec(
                f"""
                CREATE TABLE IF NOT EXISTS prompt_modules (
                    module_key TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    category TEXT NOT NULL DEFAULT 'general',
                    content TEXT NOT NULL,
                    embedding {vec_col},
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            self._exec(
                f"""
                CREATE TABLE IF NOT EXISTS chat_summaries (
                    id SERIAL PRIMARY KEY,
                    chat_id BIGINT NOT NULL,
                    summary TEXT NOT NULL,
                    msg_count INTEGER NOT NULL DEFAULT 0,
                    embedding {vec_col},
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            self._exec(
                """
                CREATE INDEX IF NOT EXISTS idx_chat_summaries_chat_id
                ON chat_summaries (chat_id, id)
                """
            )
            self._exec(
                """
                CREATE TABLE IF NOT EXISTS group_observations (
                    id SERIAL PRIMARY KEY,
                    chat_id BIGINT NOT NULL,
                    sender TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            self._exec(
                """
                CREATE INDEX IF NOT EXISTS idx_group_obs_chat_id
                ON group_observations (chat_id, id)
                """
            )
            self._exec(
                """
                CREATE TABLE IF NOT EXISTS training_episodes (
                    id SERIAL PRIMARY KEY,
                    category TEXT NOT NULL,
                    prompt TEXT NOT NULL,
                    daz_reply TEXT NOT NULL,
                    score INTEGER NOT NULL DEFAULT 5,
                    passed INTEGER NOT NULL DEFAULT 1,
                    feedback TEXT NOT NULL DEFAULT '',
                    lesson_topic TEXT NOT NULL DEFAULT '',
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            self._exec(
                """
                CREATE TABLE IF NOT EXISTS activity_logs (
                    id SERIAL PRIMARY KEY,
                    chat_id BIGINT NOT NULL DEFAULT 0,
                    action_type TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    details_json TEXT NOT NULL DEFAULT '{}',
                    source TEXT NOT NULL DEFAULT 'agent',
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            self._exec(
                """
                CREATE INDEX IF NOT EXISTS idx_activity_logs_chat
                ON activity_logs (chat_id, id)
                """
            )
            self._exec(
                """
                CREATE TABLE IF NOT EXISTS tg_method_registry (
                    name TEXT PRIMARY KEY,
                    required_json TEXT NOT NULL DEFAULT '[]',
                    optional_json TEXT NOT NULL DEFAULT '[]',
                    requires_owner INTEGER NOT NULL DEFAULT 0,
                    mutating INTEGER NOT NULL DEFAULT 1,
                    idempotent INTEGER NOT NULL DEFAULT 1,
                    description TEXT NOT NULL DEFAULT '',
                    source TEXT NOT NULL DEFAULT 'docs_bot',
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            if self.has_pgvector:
                try:
                    self._exec(f"ALTER TABLE learnings ADD COLUMN IF NOT EXISTS embedding vector(256)")
                except Exception:
                    pass
            return

        conn = sqlite3.connect(self.db_path)
        try:
            with conn:
                conn.execute("PRAGMA journal_mode=WAL;")
                conn.execute("PRAGMA synchronous=NORMAL;")
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS chat_history (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        chat_id INTEGER NOT NULL,
                        role TEXT NOT NULL,
                        content TEXT NOT NULL,
                        created_at DATETIME DEFAULT CURRENT_TIMESTAMP
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_chat_history_chat_id
                    ON chat_history (chat_id, id)
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS facts (
                        key TEXT PRIMARY KEY,
                        value TEXT NOT NULL,
                        updated_at DATETIME DEFAULT CURRENT_TIMESTAMP
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS learnings (
                        topic TEXT PRIMARY KEY,
                        category TEXT NOT NULL DEFAULT 'general',
                        lesson TEXT NOT NULL,
                        use_count INTEGER NOT NULL DEFAULT 1,
                        updated_at DATETIME DEFAULT CURRENT_TIMESTAMP
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS ai_providers (
                        name TEXT PRIMARY KEY,
                        provider_type TEXT NOT NULL,
                        base_url TEXT NOT NULL DEFAULT '',
                        api_key TEXT NOT NULL DEFAULT '',
                        model TEXT NOT NULL DEFAULT '',
                        is_active INTEGER NOT NULL DEFAULT 0,
                        updated_at DATETIME DEFAULT CURRENT_TIMESTAMP
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS custom_apis (
                        name TEXT PRIMARY KEY,
                        use_case TEXT NOT NULL,
                        base_url TEXT NOT NULL,
                        http_method TEXT NOT NULL DEFAULT 'GET',
                        params_template TEXT NOT NULL DEFAULT '{}',
                        headers_json TEXT NOT NULL DEFAULT '{}',
                        response_hint TEXT NOT NULL DEFAULT '',
                        use_count INTEGER NOT NULL DEFAULT 1,
                        updated_at DATETIME DEFAULT CURRENT_TIMESTAMP
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS wake_words (
                        word TEXT PRIMARY KEY,
                        created_at DATETIME DEFAULT CURRENT_TIMESTAMP
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS chat_access_rules (
                        chat_id INTEGER PRIMARY KEY,
                        mode TEXT NOT NULL DEFAULT 'owner_only',
                        updated_at DATETIME DEFAULT CURRENT_TIMESTAMP
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS user_access_rules (
                        user_id INTEGER PRIMARY KEY,
                        username TEXT NOT NULL DEFAULT '',
                        display_name TEXT NOT NULL DEFAULT '',
                        allow_private INTEGER NOT NULL DEFAULT 1,
                        allow_group INTEGER NOT NULL DEFAULT 1,
                        allowed_chat_id INTEGER NOT NULL DEFAULT 0,
                        updated_at DATETIME DEFAULT CURRENT_TIMESTAMP
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS automation_rules (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        trigger_type TEXT NOT NULL,
                        chat_id INTEGER NOT NULL DEFAULT 0,
                        target_user_id INTEGER NOT NULL DEFAULT 0,
                        target_username TEXT NOT NULL DEFAULT '',
                        target_name TEXT NOT NULL DEFAULT '',
                        action_type TEXT NOT NULL,
                        params_json TEXT NOT NULL DEFAULT '{}',
                        keyword_filter TEXT NOT NULL DEFAULT '',
                        one_shot INTEGER NOT NULL DEFAULT 0,
                        notify_owner INTEGER NOT NULL DEFAULT 1,
                        active INTEGER NOT NULL DEFAULT 1,
                        fired_count INTEGER NOT NULL DEFAULT 0,
                        created_at DATETIME DEFAULT CURRENT_TIMESTAMP
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS scheduled_tasks (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        target_chat_id INTEGER NOT NULL,
                        message TEXT NOT NULL,
                        run_at REAL NOT NULL,
                        repeat_interval_sec INTEGER NOT NULL DEFAULT 0,
                        active INTEGER NOT NULL DEFAULT 1,
                        created_at DATETIME DEFAULT CURRENT_TIMESTAMP
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS prompt_modules (
                        module_key TEXT PRIMARY KEY,
                        title TEXT NOT NULL,
                        category TEXT NOT NULL DEFAULT 'general',
                        content TEXT NOT NULL,
                        embedding TEXT NOT NULL DEFAULT '[]',
                        updated_at DATETIME DEFAULT CURRENT_TIMESTAMP
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS chat_summaries (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        chat_id INTEGER NOT NULL,
                        summary TEXT NOT NULL,
                        msg_count INTEGER NOT NULL DEFAULT 0,
                        embedding TEXT NOT NULL DEFAULT '[]',
                        created_at DATETIME DEFAULT CURRENT_TIMESTAMP
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_chat_summaries_chat_id
                    ON chat_summaries (chat_id, id)
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS group_observations (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        chat_id INTEGER NOT NULL,
                        sender TEXT NOT NULL,
                        content TEXT NOT NULL,
                        created_at DATETIME DEFAULT CURRENT_TIMESTAMP
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_group_obs_chat_id
                    ON group_observations (chat_id, id)
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS training_episodes (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        category TEXT NOT NULL,
                        prompt TEXT NOT NULL,
                        daz_reply TEXT NOT NULL,
                        score INTEGER NOT NULL DEFAULT 5,
                        passed INTEGER NOT NULL DEFAULT 1,
                        feedback TEXT NOT NULL DEFAULT '',
                        lesson_topic TEXT NOT NULL DEFAULT '',
                        created_at DATETIME DEFAULT CURRENT_TIMESTAMP
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS activity_logs (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        chat_id INTEGER NOT NULL DEFAULT 0,
                        action_type TEXT NOT NULL,
                        summary TEXT NOT NULL,
                        details_json TEXT NOT NULL DEFAULT '{}',
                        source TEXT NOT NULL DEFAULT 'agent',
                        created_at DATETIME DEFAULT CURRENT_TIMESTAMP
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_activity_logs_chat
                    ON activity_logs (chat_id, id)
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS tg_method_registry (
                        name TEXT PRIMARY KEY,
                        required_json TEXT NOT NULL DEFAULT '[]',
                        optional_json TEXT NOT NULL DEFAULT '[]',
                        requires_owner INTEGER NOT NULL DEFAULT 0,
                        mutating INTEGER NOT NULL DEFAULT 1,
                        idempotent INTEGER NOT NULL DEFAULT 1,
                        description TEXT NOT NULL DEFAULT '',
                        source TEXT NOT NULL DEFAULT 'docs_bot',
                        updated_at DATETIME DEFAULT CURRENT_TIMESTAMP
                    )
                    """
                )
        finally:
            conn.close()

    def _seed_default_wake_words(self) -> None:
        seeded = self.recall("_wake_words_seeded")
        if seeded:
            return
        for w in ("daz", "dazai"):
            self.add_wake_word(w)
        self.remember("_wake_words_seeded", "1")

    def add_message(self, chat_id: int, role: str, content: str) -> None:
        self._exec(
            "INSERT INTO chat_history (chat_id, role, content) VALUES (?, ?, ?)",
            (chat_id, role, content),
        )

    def get_history(self, chat_id: int, limit: int = 24) -> list[dict[str, str]]:
        rows = self._exec(
            """
            SELECT role, content FROM (
                SELECT id, role, content
                FROM chat_history
                WHERE chat_id = ?
                ORDER BY id DESC
                LIMIT ?
            ) sub ORDER BY id ASC
            """,
            (chat_id, limit),
            fetch="all",
        )
        return [{"role": row["role"], "content": row["content"]} for row in rows]

    def clear_history(self, chat_id: int) -> None:
        self._exec("DELETE FROM chat_history WHERE chat_id = ?", (chat_id,))

    def _get_internal_facts(self) -> dict[str, str]:
        with self._lock:
            if self._internal_facts_cache is not None:
                return dict(self._internal_facts_cache)
        rows = self._exec(
            "SELECT key, value FROM facts WHERE key LIKE ?",
            ("_%",),
            fetch="all",
        )
        internal = {str(r["key"]): str(r["value"]) for r in rows}
        with self._lock:
            self._internal_facts_cache = internal
        return dict(internal)

    def remember(self, key: str, value: str) -> None:
        clean_k = key.strip()
        clean_v = value.strip()
        self._exec(
            """
            INSERT INTO facts (key, value, updated_at)
            VALUES (?, ?, CURRENT_TIMESTAMP)
            ON CONFLICT(key) DO UPDATE SET
                value = excluded.value,
                updated_at = CURRENT_TIMESTAMP
            """,
            (clean_k, clean_v),
        )
        with self._lock:
            self._facts_cache = None
            if clean_k.startswith("_"):
                if self._internal_facts_cache is not None:
                    self._internal_facts_cache[clean_k] = clean_v

    def recall(self, key: str | None = None) -> dict[str, Any]:
        if key:
            clean_k = key.strip()
            if clean_k.startswith("_"):
                val = self._get_internal_facts().get(clean_k)
                return {"key": clean_k, "value": val} if val is not None else {}
            row = self._exec(
                "SELECT key, value, updated_at FROM facts WHERE key = ?",
                (clean_k,),
                fetch="one",
            )
            return row or {}
        with self._lock:
            if self._facts_cache is not None:
                return dict(self._facts_cache)
        rows = self._exec(
            "SELECT key, value, updated_at FROM facts ORDER BY updated_at DESC",
            fetch="all",
        )
        facts = {row["key"]: row["value"] for row in rows if not str(row["key"]).startswith("_")}
        with self._lock:
            self._facts_cache = facts
        return dict(facts)

    def forget(self, key: str) -> bool:
        clean_k = key.strip()
        count = self._exec("DELETE FROM facts WHERE key = ?", (clean_k,))
        with self._lock:
            self._facts_cache = None
            if self._internal_facts_cache is not None:
                self._internal_facts_cache.pop(clean_k, None)
        return count > 0

    # --- Wake Words ---

    def get_wake_words(self) -> list[str]:
        with self._lock:
            if self._wake_words_cache is not None:
                return list(self._wake_words_cache)
        rows = self._exec("SELECT word FROM wake_words ORDER BY word ASC", fetch="all")
        words = [r["word"] for r in rows]
        with self._lock:
            self._wake_words_cache = words
        return list(words)

    def add_wake_word(self, word: str) -> None:
        clean = word.strip().lower()
        if not clean:
            return
        self._exec(
            """
            INSERT INTO wake_words (word) VALUES (?)
            ON CONFLICT(word) DO NOTHING
            """,
            (clean,),
        )
        with self._lock:
            self._wake_words_cache = None

    def remove_wake_word(self, word: str) -> bool:
        clean = word.strip().lower()
        count = self._exec("DELETE FROM wake_words WHERE word = ?", (clean,))
        with self._lock:
            self._wake_words_cache = None
        return count > 0

    def set_wake_words(self, words: list[str]) -> list[str]:
        self._exec("DELETE FROM wake_words")
        cleaned = []
        for w in words:
            cw = w.strip().lower()
            if cw and cw not in cleaned:
                self._exec("INSERT INTO wake_words (word) VALUES (?) ON CONFLICT(word) DO NOTHING", (cw,))
                cleaned.append(cw)
        with self._lock:
            self._wake_words_cache = None
        return cleaned

    # --- Response & Access Rules ---

    def _get_chat_rules_map(self) -> dict[int, str]:
        with self._lock:
            if self._chat_rules_cache is not None:
                return dict(self._chat_rules_cache)
        rows = self._exec("SELECT chat_id, mode FROM chat_access_rules", fetch="all")
        rules = {int(r["chat_id"]): str(r["mode"]) for r in rows}
        with self._lock:
            self._chat_rules_cache = rules
        return dict(rules)

    def _get_user_rules_map(self) -> dict[int, dict[str, Any]]:
        with self._lock:
            if self._user_rules_cache is not None:
                return dict(self._user_rules_cache)
        rows = self._exec(
            "SELECT user_id, username, display_name, allow_private, allow_group, allowed_chat_id FROM user_access_rules",
            fetch="all",
        )
        rules = {int(r["user_id"]): dict(r) for r in rows}
        with self._lock:
            self._user_rules_cache = rules
        return dict(rules)

    def set_chat_rule(self, chat_id: int, mode: str) -> None:
        cid = int(chat_id)
        m = mode.strip().lower()
        self._exec(
            """
            INSERT INTO chat_access_rules (chat_id, mode, updated_at)
            VALUES (?, ?, CURRENT_TIMESTAMP)
            ON CONFLICT(chat_id) DO UPDATE SET
                mode = excluded.mode,
                updated_at = CURRENT_TIMESTAMP
            """,
            (cid, m),
        )
        with self._lock:
            if self._chat_rules_cache is not None:
                self._chat_rules_cache[cid] = m

    def clear_chat_rules(self) -> None:
        self._exec("DELETE FROM chat_access_rules")
        self.forget("_only_chat_id")
        self.forget("_private_disabled")
        self.forget("_groups_disabled")
        self.forget("_always_reply_all_groups")
        self._exec("DELETE FROM facts WHERE key LIKE ?", ("_always_reply_chat_%",))
        with self._lock:
            self._chat_rules_cache = None
            self._internal_facts_cache = None

    def get_random_reply_chance(self) -> int:
        val = self._get_internal_facts().get("_random_reply_chance", "")
        if str(val).isdigit():
            return max(0, min(100, int(str(val))))
        return 15

    def set_random_reply_chance(self, pct: int) -> int:
        val = max(0, min(100, int(pct)))
        self.remember("_random_reply_chance", str(val))
        return val

    def should_require_wake_word(self, chat_id: int) -> bool:
        internal = self._get_internal_facts()
        if internal.get("_always_reply_all_groups") == "1":
            return False
        if internal.get(f"_always_reply_chat_{int(chat_id)}") == "1":
            return False
        return True

    def set_user_rule(
        self,
        user_id: int,
        username: str = "",
        display_name: str = "",
        allow_private: bool = True,
        allow_group: bool = True,
        allowed_chat_id: int = 0,
    ) -> None:
        self._exec(
            """
            INSERT INTO user_access_rules (
                user_id, username, display_name, allow_private, allow_group, allowed_chat_id, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
            ON CONFLICT(user_id) DO UPDATE SET
                username = CASE WHEN excluded.username != '' THEN excluded.username ELSE user_access_rules.username END,
                display_name = CASE WHEN excluded.display_name != '' THEN excluded.display_name ELSE user_access_rules.display_name END,
                allow_private = excluded.allow_private,
                allow_group = excluded.allow_group,
                allowed_chat_id = excluded.allowed_chat_id,
                updated_at = CURRENT_TIMESTAMP
            """,
            (
                int(user_id),
                username.lstrip("@").strip().lower(),
                display_name.strip(),
                1 if allow_private else 0,
                1 if allow_group else 0,
                int(allowed_chat_id),
            ),
        )
        with self._lock:
            self._user_rules_cache = None

    def remove_user_rule(self, user_id: int) -> bool:
        cnt = self._exec("DELETE FROM user_access_rules WHERE user_id = ?", (int(user_id),))
        with self._lock:
            self._user_rules_cache = None
        return cnt > 0

    def clear_user_rules(self) -> None:
        self._exec("DELETE FROM user_access_rules")
        with self._lock:
            self._user_rules_cache = None

    def get_access_summary(self) -> dict[str, Any]:
        chat_map = self._get_chat_rules_map()
        user_map = self._get_user_rules_map()
        internal = self._get_internal_facts()
        only_val = internal.get("_only_chat_id", "")
        ar_chats = [
            int(k.replace("_always_reply_chat_", ""))
            for k, v in internal.items()
            if k.startswith("_always_reply_chat_") and v == "1" and k.replace("_always_reply_chat_", "").lstrip("-").isdigit()
        ]
        return {
            "only_chat_id": int(only_val) if only_val and str(only_val).lstrip("-").isdigit() else None,
            "private_disabled": internal.get("_private_disabled") == "1",
            "groups_disabled": internal.get("_groups_disabled") == "1",
            "always_reply_all_groups": internal.get("_always_reply_all_groups") == "1",
            "always_reply_chats": ar_chats,
            "chat_rules": [{"chat_id": cid, "mode": mode} for cid, mode in sorted(chat_map.items())],
            "user_rules": list(user_map.values()),
        }

    def evaluate_access(
        self,
        user_id: int,
        chat_id: int,
        chat_type: str,
        owner_ids: set[int],
    ) -> tuple[bool, bool]:
        """Return (allowed_to_respond, is_owner). Respects global/chat/user rules."""
        is_own = user_id in owner_ids
        is_private = chat_type == "private"
        internal = self._get_internal_facts()

        only_val = internal.get("_only_chat_id", "")
        if only_val and str(only_val).lstrip("-").isdigit():
            only_id = int(only_val)
            if only_id != 0 and chat_id != only_id:
                return False, is_own

        if is_private:
            if internal.get("_private_disabled") == "1":
                return False, is_own
        else:
            if internal.get("_groups_disabled") == "1":
                return False, is_own

        chat_map = self._get_chat_rules_map()
        chat_mode = chat_map.get(int(chat_id))
        if chat_mode is None:
            chat_mode = chat_map.get(0, "owner_only")

        if chat_mode == "muted":
            return False, is_own

        if is_own:
            return True, True

        user_rule = self._get_user_rules_map().get(int(user_id))
        if user_rule:
            if is_private:
                return bool(user_rule["allow_private"]), False
            if not user_rule["allow_group"]:
                return False, False
            allowed_cid = int(user_rule["allowed_chat_id"] or 0)
            if allowed_cid != 0 and allowed_cid != chat_id:
                return False, False
            return True, False

        if chat_mode == "everyone":
            return True, False

        return False, False

    # --- Automation Rules ---

    def add_automation_rule(
        self,
        trigger_type: str,
        action_type: str,
        chat_id: int = 0,
        target_user_id: int = 0,
        target_username: str = "",
        target_name: str = "",
        params: dict[str, Any] | None = None,
        keyword_filter: str = "",
        one_shot: bool = False,
        notify_owner: bool = True,
    ) -> int:
        if self.is_postgres:
            row = self._exec(
                """
                INSERT INTO automation_rules (
                    trigger_type, chat_id, target_user_id, target_username, target_name,
                    action_type, params_json, keyword_filter, one_shot, notify_owner, active
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1)
                RETURNING id
                """,
                (
                    trigger_type.strip().lower(),
                    int(chat_id),
                    int(target_user_id),
                    target_username.lstrip("@").strip().lower(),
                    target_name.strip(),
                    action_type.strip().lower(),
                    json.dumps(params or {}, ensure_ascii=False),
                    keyword_filter.strip(),
                    1 if one_shot else 0,
                    1 if notify_owner else 0,
                ),
                fetch="one",
            )
            return int(row["id"]) if row else 0

        conn = sqlite3.connect(self.db_path)
        try:
            with conn:
                cur = conn.execute(
                    """
                    INSERT INTO automation_rules (
                        trigger_type, chat_id, target_user_id, target_username, target_name,
                        action_type, params_json, keyword_filter, one_shot, notify_owner, active
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1)
                    """,
                    (
                        trigger_type.strip().lower(),
                        int(chat_id),
                        int(target_user_id),
                        target_username.lstrip("@").strip().lower(),
                        target_name.strip(),
                        action_type.strip().lower(),
                        json.dumps(params or {}, ensure_ascii=False),
                        keyword_filter.strip(),
                        1 if one_shot else 0,
                        1 if notify_owner else 0,
                    ),
                )
                return int(cur.lastrowid or 0)
        finally:
            conn.close()

    def list_automation_rules(self, active_only: bool = True) -> list[dict[str, Any]]:
        where = "WHERE active = 1" if active_only else ""
        return self._exec(
            f"SELECT id, trigger_type, chat_id, target_user_id, target_username, target_name, action_type, params_json, keyword_filter, one_shot, notify_owner, active, fired_count FROM automation_rules {where} ORDER BY id DESC LIMIT 50",
            fetch="all",
        )

    def get_matching_automations(
        self,
        trigger_type: str,
        chat_id: int,
        user_id: int = 0,
        username: str = "",
    ) -> list[dict[str, Any]]:
        rows = self._exec(
            """
            SELECT id, trigger_type, chat_id, target_user_id, target_username, target_name,
                   action_type, params_json, keyword_filter, one_shot, notify_owner
            FROM automation_rules
            WHERE active = 1 AND trigger_type = ? AND (chat_id = 0 OR chat_id = ?)
            """,
            (trigger_type.strip().lower(), int(chat_id)),
            fetch="all",
        )
        clean_uname = username.lstrip("@").strip().lower()
        matched: list[dict[str, Any]] = []
        for r in rows:
            t_uid = int(r["target_user_id"] or 0)
            t_uname = str(r["target_username"] or "").strip().lower()
            if t_uid == 0 and not t_uname:
                matched.append(r)
            elif t_uid != 0 and t_uid == int(user_id):
                matched.append(r)
            elif t_uname and clean_uname and t_uname == clean_uname:
                matched.append(r)
        return matched

    def mark_automation_fired(self, rule_id: int, deactivate: bool = False) -> None:
        if deactivate:
            self._exec(
                "UPDATE automation_rules SET fired_count = fired_count + 1, active = 0 WHERE id = ?",
                (int(rule_id),),
            )
        else:
            self._exec(
                "UPDATE automation_rules SET fired_count = fired_count + 1 WHERE id = ?",
                (int(rule_id),),
            )

    def delete_automation_rule(self, rule_id: int) -> bool:
        return self._exec("DELETE FROM automation_rules WHERE id = ?", (int(rule_id),)) > 0

    # --- Scheduled Tasks / Reminders ---

    def add_scheduled_task(
        self,
        target_chat_id: int,
        message: str,
        run_at: float,
        repeat_interval_sec: int = 0,
    ) -> int:
        if self.is_postgres:
            row = self._exec(
                """
                INSERT INTO scheduled_tasks (target_chat_id, message, run_at, repeat_interval_sec, active)
                VALUES (?, ?, ?, ?, 1)
                RETURNING id
                """,
                (int(target_chat_id), message.strip(), float(run_at), int(repeat_interval_sec)),
                fetch="one",
            )
            return int(row["id"]) if row else 0

        conn = sqlite3.connect(self.db_path)
        try:
            with conn:
                cur = conn.execute(
                    """
                    INSERT INTO scheduled_tasks (target_chat_id, message, run_at, repeat_interval_sec, active)
                    VALUES (?, ?, ?, ?, 1)
                    """,
                    (int(target_chat_id), message.strip(), float(run_at), int(repeat_interval_sec)),
                )
                return int(cur.lastrowid or 0)
        finally:
            conn.close()

    def list_scheduled_tasks(self, active_only: bool = True) -> list[dict[str, Any]]:
        where = "WHERE active = 1" if active_only else ""
        return self._exec(
            f"SELECT id, target_chat_id, message, run_at, repeat_interval_sec, active FROM scheduled_tasks {where} ORDER BY run_at ASC LIMIT 50",
            fetch="all",
        )

    def get_due_tasks(self, now_ts: float | None = None) -> list[dict[str, Any]]:
        ts = now_ts if now_ts is not None else time.time()
        return self._exec(
            "SELECT id, target_chat_id, message, run_at, repeat_interval_sec FROM scheduled_tasks WHERE active = 1 AND run_at <= ?",
            (float(ts),),
            fetch="all",
        )

    def mark_task_done(self, task_id: int, next_run_at: float | None = None) -> None:
        if next_run_at is not None:
            self._exec(
                "UPDATE scheduled_tasks SET run_at = ? WHERE id = ?",
                (float(next_run_at), int(task_id)),
            )
        else:
            self._exec("UPDATE scheduled_tasks SET active = 0 WHERE id = ?", (int(task_id),))

    def delete_scheduled_task(self, task_id: int) -> bool:
        return self._exec("DELETE FROM scheduled_tasks WHERE id = ?", (int(task_id),)) > 0

    # --- Gradual Learning Store ---

    def save_learning(self, topic: str, lesson: str, category: str = "general") -> None:
        if self.has_pgvector:
            emb = _vector_literal(_embed_text(f"{topic} {category} {lesson}"))
            self._exec(
                """
                INSERT INTO learnings (topic, category, lesson, embedding, use_count, updated_at)
                VALUES (?, ?, ?, ?::vector, 1, CURRENT_TIMESTAMP)
                ON CONFLICT(topic) DO UPDATE SET
                    category = excluded.category,
                    lesson = excluded.lesson,
                    embedding = excluded.embedding,
                    use_count = learnings.use_count + 1,
                    updated_at = CURRENT_TIMESTAMP
                """,
                (topic.strip(), category.strip() or "general", lesson.strip(), emb),
            )
        else:
            self._exec(
                """
                INSERT INTO learnings (topic, category, lesson, use_count, updated_at)
                VALUES (?, ?, ?, 1, CURRENT_TIMESTAMP)
                ON CONFLICT(topic) DO UPDATE SET
                    category = excluded.category,
                    lesson = excluded.lesson,
                    use_count = learnings.use_count + 1,
                    updated_at = CURRENT_TIMESTAMP
                """,
                (topic.strip(), category.strip() or "general", lesson.strip()),
            )
        with self._lock:
            self._learnings_cache = None
            self._owner_instructions_cache = None

    def get_learnings_by_category(self, category: str, limit: int = 30) -> list[dict[str, Any]]:
        clean_cat = category.strip()
        if clean_cat == "owner_instruction" and limit <= 30:
            with self._lock:
                if self._owner_instructions_cache is not None:
                    return list(self._owner_instructions_cache[:limit])
        rows = self._exec(
            """
            SELECT topic, category, lesson, use_count
            FROM learnings
            WHERE category = ?
            ORDER BY updated_at DESC, use_count DESC
            LIMIT ?
            """,
            (clean_cat, max(limit, 30) if clean_cat == "owner_instruction" else limit),
            fetch="all",
        )
        if clean_cat == "owner_instruction":
            with self._lock:
                self._owner_instructions_cache = rows
        return list(rows[:limit])

    def get_learnings(self, query: str = "", limit: int = 20) -> list[dict[str, Any]]:
        if query.strip():
            like = f"%{query.strip()}%"
            return self._exec(
                """
                SELECT topic, category, lesson, use_count
                FROM learnings
                WHERE topic LIKE ? OR lesson LIKE ? OR category LIKE ?
                ORDER BY use_count DESC, updated_at DESC
                LIMIT ?
                """,
                (like, like, like, limit),
                fetch="all",
            )
        with self._lock:
            if self._learnings_cache is not None and limit <= 20:
                return list(self._learnings_cache[:limit])
        rows = self._exec(
            """
            SELECT topic, category, lesson, use_count
            FROM learnings
            ORDER BY use_count DESC, updated_at DESC
            LIMIT ?
            """,
            (max(limit, 20),),
            fetch="all",
        )
        with self._lock:
            self._learnings_cache = rows
        return list(rows[:limit])

    def forget_learning(self, topic: str) -> bool:
        count = self._exec("DELETE FROM learnings WHERE topic = ?", (topic.strip(),))
        with self._lock:
            self._learnings_cache = None
            self._owner_instructions_cache = None
        return count > 0

    # --- Generic Saved External APIs Registry ---

    def upsert_custom_api(
        self,
        name: str,
        use_case: str,
        base_url: str,
        http_method: str = "GET",
        params_template: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
        response_hint: str = "",
    ) -> None:
        self._exec(
            """
            INSERT INTO custom_apis (
                name, use_case, base_url, http_method, params_template, headers_json, response_hint, use_count, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, 1, CURRENT_TIMESTAMP)
            ON CONFLICT(name) DO UPDATE SET
                use_case = excluded.use_case,
                base_url = excluded.base_url,
                http_method = excluded.http_method,
                params_template = excluded.params_template,
                headers_json = excluded.headers_json,
                response_hint = excluded.response_hint,
                updated_at = CURRENT_TIMESTAMP
            """,
            (
                name.strip(),
                use_case.strip(),
                base_url.strip(),
                http_method.strip().upper() or "GET",
                json.dumps(params_template or {}, ensure_ascii=False),
                json.dumps(headers or {}, ensure_ascii=False),
                response_hint.strip(),
            ),
        )
        with self._lock:
            self._apis_cache = None

    def get_custom_api(self, name_or_use_case: str) -> dict[str, Any] | None:
        key = name_or_use_case.strip()
        row = self._exec(
            "SELECT name, use_case, base_url, http_method, params_template, headers_json, response_hint, use_count FROM custom_apis WHERE LOWER(name) = LOWER(?)",
            (key,),
            fetch="one",
        )
        if row:
            return row
        like = f"%{key}%"
        return self._exec(
            "SELECT name, use_case, base_url, http_method, params_template, headers_json, response_hint, use_count FROM custom_apis WHERE LOWER(name) LIKE LOWER(?) OR LOWER(use_case) LIKE LOWER(?) ORDER BY use_count DESC LIMIT 1",
            (like, like),
            fetch="one",
        )

    def list_custom_apis(self, query: str = "", limit: int = 25) -> list[dict[str, Any]]:
        if query.strip():
            like = f"%{query.strip()}%"
            return self._exec(
                """
                SELECT name, use_case, base_url, http_method, params_template, response_hint, use_count
                FROM custom_apis
                WHERE LOWER(name) LIKE LOWER(?) OR LOWER(use_case) LIKE LOWER(?) OR LOWER(base_url) LIKE LOWER(?)
                ORDER BY use_count DESC, updated_at DESC
                LIMIT ?
                """,
                (like, like, like, limit),
                fetch="all",
            )
        with self._lock:
            if self._apis_cache is not None and limit <= 25:
                return list(self._apis_cache[:limit])
        rows = self._exec(
            """
            SELECT name, use_case, base_url, http_method, params_template, response_hint, use_count
            FROM custom_apis
            ORDER BY use_count DESC, updated_at DESC
            LIMIT ?
            """,
            (max(limit, 25),),
            fetch="all",
        )
        with self._lock:
            self._apis_cache = rows
        return list(rows[:limit])

    def increment_custom_api_use(self, name: str) -> None:
        self._exec(
            "UPDATE custom_apis SET use_count = use_count + 1, updated_at = CURRENT_TIMESTAMP WHERE name = ?",
            (name.strip(),),
        )
        with self._lock:
            self._apis_cache = None

    def delete_custom_api(self, name: str) -> bool:
        count = self._exec("DELETE FROM custom_apis WHERE LOWER(name) = LOWER(?)", (name.strip(),))
        with self._lock:
            self._apis_cache = None
        return count > 0

    # --- Dynamic AI Provider Registry ---

    def upsert_provider(
        self,
        name: str,
        provider_type: str,
        base_url: str = "",
        api_key: str = "",
        model: str = "",
        activate: bool = True,
    ) -> None:
        if activate:
            self._exec("UPDATE ai_providers SET is_active = 0")
        self._exec(
            """
            INSERT INTO ai_providers (name, provider_type, base_url, api_key, model, is_active, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
            ON CONFLICT(name) DO UPDATE SET
                provider_type = excluded.provider_type,
                base_url = excluded.base_url,
                api_key = excluded.api_key,
                model = excluded.model,
                is_active = CASE WHEN ? = 1 THEN 1 ELSE ai_providers.is_active END,
                updated_at = CURRENT_TIMESTAMP
            """,
            (
                name.strip(),
                provider_type.strip(),
                base_url.strip(),
                api_key.strip(),
                model.strip(),
                1 if activate else 0,
                1 if activate else 0,
            ),
        )
        with self._lock:
            self._active_provider_cached = False

    def get_active_provider(self) -> dict[str, Any] | None:
        with self._lock:
            if self._active_provider_cached:
                return dict(self._active_provider_cache) if self._active_provider_cache else None
        row = self._exec(
            "SELECT name, provider_type, base_url, api_key, model, is_active FROM ai_providers WHERE is_active = 1 LIMIT 1",
            fetch="one",
        )
        with self._lock:
            self._active_provider_cache = row
            self._active_provider_cached = True
        return dict(row) if row else None

    def list_providers(self) -> list[dict[str, Any]]:
        rows = self._exec(
            "SELECT name, provider_type, base_url, api_key, model, is_active, updated_at FROM ai_providers ORDER BY is_active DESC, name ASC",
            fetch="all",
        )
        result = []
        for item in rows:
            key = item.get("api_key", "")
            item["has_key"] = bool(key)
            item["api_key_preview"] = f"{key[:4]}...{key[-3:]}" if len(key) > 8 else ("set" if key else "keyless")
            item.pop("api_key", None)
            if item.get("updated_at") is not None:
                item["updated_at"] = str(item["updated_at"])
            result.append(item)
        return result

    def set_active_provider(self, name: str) -> bool:
        row = self._exec("SELECT name FROM ai_providers WHERE name = ?", (name.strip(),), fetch="one")
        if not row:
            return False
        self._exec("UPDATE ai_providers SET is_active = 0")
        self._exec("UPDATE ai_providers SET is_active = 1 WHERE name = ?", (name.strip(),))
        with self._lock:
            self._active_provider_cached = False
        return True

    def delete_provider(self, name: str) -> bool:
        count = self._exec("DELETE FROM ai_providers WHERE name = ?", (name.strip(),))
        with self._lock:
            self._active_provider_cached = False
        return count > 0


    # --- pgvector Prompt Modules, Sliding Window Compaction & Semantic Recall ---

    def seed_prompt_modules(self, modules: list[dict[str, str]]) -> None:
        for mod in modules:
            key = mod["module_key"].strip()
            title = mod["title"].strip()
            category = mod.get("category", "general").strip()
            content = mod["content"].strip()
            emb_vec = _embed_text(f"{key} {title} {category} {content}")
            if self.has_pgvector:
                self._exec(
                    """
                    INSERT INTO prompt_modules (module_key, title, category, content, embedding, updated_at)
                    VALUES (?, ?, ?, ?, ?::vector, CURRENT_TIMESTAMP)
                    ON CONFLICT(module_key) DO UPDATE SET
                        title = excluded.title,
                        category = excluded.category,
                        content = excluded.content,
                        embedding = excluded.embedding,
                        updated_at = CURRENT_TIMESTAMP
                    """,
                    (key, title, category, content, _vector_literal(emb_vec)),
                )
            else:
                self._exec(
                    """
                    INSERT INTO prompt_modules (module_key, title, category, content, embedding, updated_at)
                    VALUES (?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
                    ON CONFLICT(module_key) DO UPDATE SET
                        title = excluded.title,
                        category = excluded.category,
                        content = excluded.content,
                        embedding = excluded.embedding,
                        updated_at = CURRENT_TIMESTAMP
                    """,
                    (key, title, category, content, json.dumps(emb_vec)),
                )
        cached_mods: list[dict[str, Any]] = []
        for mod in modules:
            key = mod["module_key"].strip()
            title = mod["title"].strip()
            category = mod.get("category", "general").strip()
            content = mod["content"].strip()
            cached_mods.append({
                "module_key": key,
                "title": title,
                "category": category,
                "content": content,
                "_emb": _embed_text(f"{key} {title} {category} {content}"),
            })
        with self._lock:
            self._prompt_modules_cache = cached_mods

    def search_prompt_modules(
        self,
        query: str,
        intent_keys: list[str] | None = None,
        limit: int = 2,
    ) -> list[dict[str, Any]]:
        with self._lock:
            cached_mods = list(self._prompt_modules_cache) if self._prompt_modules_cache is not None else None
        selected: list[dict[str, Any]] = []
        seen: set[str] = set()
        clean_intents = [k.strip() for k in (intent_keys or []) if k.strip()]
        if cached_mods is not None:
            by_key = {m["module_key"]: m for m in cached_mods}
            for k in clean_intents:
                m = by_key.get(k)
                if m and k not in seen:
                    selected.append(m)
                    seen.add(k)
                if len(selected) >= limit:
                    return selected[:limit]
            if not query.strip() or len(selected) >= limit:
                return selected[:limit]
            q_vec = _embed_text(query)
            scored = []
            for m in cached_mods:
                if m["module_key"] in seen:
                    continue
                sim = _cosine_sim(q_vec, m.get("_emb") or [])
                if sim >= 0.12:
                    scored.append((sim, m))
            scored.sort(key=lambda x: x[0], reverse=True)
            for _, m in scored[: limit - len(selected)]:
                selected.append(m)
            return selected[:limit]

        if clean_intents:
            placeholders = ",".join("?" for _ in clean_intents)
            rows = self._exec(
                f"SELECT module_key, title, category, content FROM prompt_modules WHERE module_key IN ({placeholders})",
                tuple(clean_intents),
                fetch="all",
            )
            for r in rows:
                if r["module_key"] not in seen:
                    selected.append(r)
                    seen.add(r["module_key"])
                if len(selected) >= limit:
                    return selected[:limit]

        if not query.strip() or len(selected) >= limit:
            return selected[:limit]

        q_vec = _embed_text(query)
        needed = limit - len(selected)
        if self.has_pgvector:
            q_lit = _vector_literal(q_vec)
            rows = self._exec(
                """
                SELECT module_key, title, category, content, (1 - (embedding <=> ?::vector)) AS score
                FROM prompt_modules
                ORDER BY embedding <=> ?::vector ASC
                LIMIT ?
                """,
                (q_lit, q_lit, limit + len(seen)),
                fetch="all",
            )
            for r in rows:
                if r["module_key"] not in seen and float(r.get("score") or 0.0) >= 0.12:
                    selected.append(r)
                    seen.add(r["module_key"])
                    if len(selected) >= limit:
                        break
            return selected[:limit]

        rows = self._exec("SELECT module_key, title, category, content, embedding FROM prompt_modules", fetch="all")
        scored_rows: list[tuple[float, dict[str, Any]]] = []
        for r in rows:
            if r["module_key"] in seen:
                continue
            try:
                emb = json.loads(r.get("embedding") or "[]")
            except Exception:
                emb = []
            sim = _cosine_sim(q_vec, emb) if emb else 0.0
            if sim >= 0.12:
                scored_rows.append((sim, r))
        scored_rows.sort(key=lambda x: x[0], reverse=True)
        for _, r in scored_rows[:needed]:
            selected.append(r)
        return selected[:limit]

    def compact_chat_history(self, chat_id: int, keep_last: int = 8, trigger_at: int = 12) -> int:
        """Keep a sliding window of the last keep_last messages; summarize older turns into chat_summaries."""
        count_row = self._exec(
            "SELECT COUNT(*) AS cnt FROM chat_history WHERE chat_id = ?",
            (chat_id,),
            fetch="one",
        )
        total = int((count_row or {}).get("cnt") or 0)
        if total < trigger_at:
            return 0

        to_compact = total - keep_last
        if to_compact <= 0:
            return 0

        old_rows = self._exec(
            """
            SELECT id, role, content
            FROM chat_history
            WHERE chat_id = ?
            ORDER BY id ASC
            LIMIT ?
            """,
            (chat_id, to_compact),
            fetch="all",
        )
        if not old_rows:
            return 0

        snippets = []
        max_id = old_rows[-1]["id"]
        for r in old_rows:
            who = "User" if r["role"] == "user" else "Daz"
            txt = " ".join(str(r["content"]).split())[:140]
            if txt:
                snippets.append(f"{who}: {txt}")
        summary_text = " | ".join(snippets)[:1200]
        if summary_text:
            emb_vec = _embed_text(summary_text)
            if self.has_pgvector:
                self._exec(
                    "INSERT INTO chat_summaries (chat_id, summary, msg_count, embedding) VALUES (?, ?, ?, ?::vector)",
                    (chat_id, summary_text, len(old_rows), _vector_literal(emb_vec)),
                )
            else:
                self._exec(
                    "INSERT INTO chat_summaries (chat_id, summary, msg_count, embedding) VALUES (?, ?, ?, ?)",
                    (chat_id, summary_text, len(old_rows), json.dumps(emb_vec)),
                )

        self._exec(
            "DELETE FROM chat_history WHERE chat_id = ? AND id <= ?",
            (chat_id, max_id),
        )
        return len(old_rows)

    def search_chat_memories(self, chat_id: int, query: str, limit: int = 2) -> list[str]:
        if not query.strip():
            return []
        q_vec = _embed_text(query)
        if self.has_pgvector:
            q_lit = _vector_literal(q_vec)
            rows = self._exec(
                """
                SELECT summary, (1 - (embedding <=> ?::vector)) AS score
                FROM chat_summaries
                WHERE chat_id = ? AND embedding IS NOT NULL
                ORDER BY embedding <=> ?::vector ASC
                LIMIT ?
                """,
                (q_lit, chat_id, q_lit, limit),
                fetch="all",
            )
            return [r["summary"] for r in rows if float(r.get("score") or 0.0) >= 0.10]

        rows = self._exec(
            "SELECT summary, embedding FROM chat_summaries WHERE chat_id = ? ORDER BY id DESC LIMIT 30",
            (chat_id,),
            fetch="all",
        )
        scored: list[tuple[float, str]] = []
        for r in rows:
            try:
                emb = json.loads(r.get("embedding") or "[]")
            except Exception:
                emb = []
            sim = _cosine_sim(q_vec, emb) if emb else 0.0
            if sim >= 0.10:
                scored.append((sim, r["summary"]))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [s for _, s in scored[:limit]]

    def search_learnings_semantic(self, query: str, limit: int = 3) -> list[dict[str, Any]]:
        if not query.strip():
            return self.get_learnings(limit=limit)
        if self.has_pgvector:
            q_lit = _vector_literal(_embed_text(query))
            try:
                rows = self._exec(
                    """
                    SELECT topic, category, lesson, use_count
                    FROM learnings
                    WHERE embedding IS NOT NULL
                    ORDER BY embedding <=> ?::vector ASC
                    LIMIT ?
                    """,
                    (q_lit, limit),
                    fetch="all",
                )
                if rows:
                    return rows
            except Exception:
                pass
        return self.get_learnings(limit=limit)

    # --- Silent Group Observer ---

    def observe_group_message(self, chat_id: int, sender: str, content: str, max_keep: int = 20) -> None:
        clean = content.strip()
        if not clean:
            return
        self._exec(
            "INSERT INTO group_observations (chat_id, sender, content) VALUES (?, ?, ?)",
            (int(chat_id), sender.strip()[:80] or "User", clean[:500]),
        )
        rows = self._exec(
            "SELECT id FROM group_observations WHERE chat_id = ? ORDER BY id DESC LIMIT ?",
            (int(chat_id), max_keep),
            fetch="all",
        )
        if len(rows) >= max_keep:
            cutoff_id = int(rows[-1]["id"])
            self._exec(
                "DELETE FROM group_observations WHERE chat_id = ? AND id < ?",
                (int(chat_id), cutoff_id),
            )

    def get_recent_group_context(self, chat_id: int, limit: int = 8) -> list[dict[str, str]]:
        rows = self._exec(
            "SELECT sender, content FROM group_observations WHERE chat_id = ? ORDER BY id DESC LIMIT ?",
            (int(chat_id), limit),
            fetch="all",
        )
        rows.reverse()
        return [{"sender": str(r["sender"]), "content": str(r["content"])} for r in rows]

    # --- Autonomous Training Episodes ---

    def record_training_episode(
        self,
        category: str,
        prompt: str,
        daz_reply: str,
        score: int,
        passed: bool,
        feedback: str = "",
        lesson_topic: str = "",
    ) -> None:
        self._exec(
            """
            INSERT INTO training_episodes (category, prompt, daz_reply, score, passed, feedback, lesson_topic)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                category.strip()[:60],
                prompt.strip()[:1200],
                daz_reply.strip()[:2000],
                max(1, min(10, int(score))),
                1 if passed else 0,
                feedback.strip()[:1000],
                lesson_topic.strip()[:120],
            ),
        )

    def get_training_stats(self) -> dict[str, Any]:
        rows = self._exec(
            """
            SELECT category,
                   COUNT(*) AS total,
                   AVG(score) AS avg_score,
                   SUM(passed) AS passed_count
            FROM training_episodes
            GROUP BY category
            ORDER BY avg_score ASC
            """,
            fetch="all",
        )
        by_category: dict[str, dict[str, Any]] = {}
        total_eps = 0
        total_passed = 0
        weighted_sum = 0.0
        for r in rows:
            cnt = int(r["total"] or 0)
            avg = round(float(r["avg_score"] or 0.0), 2)
            ps = int(r["passed_count"] or 0)
            by_category[str(r["category"])] = {
                "total": cnt,
                "avg_score": avg,
                "passed": ps,
            }
            total_eps += cnt
            total_passed += ps
            weighted_sum += avg * cnt
        return {
            "total_episodes": total_eps,
            "total_passed": total_passed,
            "overall_avg_score": round(weighted_sum / total_eps, 2) if total_eps else 0.0,
            "by_category": by_category,
        }

    def get_recent_training_episodes(self, limit: int = 8) -> list[dict[str, Any]]:
        return self._exec(
            """
            SELECT id, category, prompt, daz_reply, score, passed, feedback, lesson_topic, created_at
            FROM training_episodes
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
            fetch="all",
        )

    # --- Activity & Root-Cause Audit Logs ---

    def log_activity(
        self,
        chat_id: int,
        action_type: str,
        summary: str,
        details: dict[str, Any] | None = None,
        source: str = "agent",
    ) -> None:
        try:
            self._exec(
                """
                INSERT INTO activity_logs (chat_id, action_type, summary, details_json, source)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    int(chat_id or 0),
                    action_type.strip()[:80],
                    summary.strip()[:500],
                    json.dumps(details or {}, ensure_ascii=False, default=str)[:3000],
                    source.strip()[:40],
                ),
            )
        except Exception:
            pass

    def get_activity_logs(
        self,
        chat_id: int | None = None,
        query: str = "",
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        clauses = []
        params: list[Any] = []
        if chat_id is not None and int(chat_id) != 0:
            clauses.append("(chat_id = ? OR chat_id = 0)")
            params.append(int(chat_id))
        if query.strip():
            like = f"%{query.strip()}%"
            clauses.append("(action_type LIKE ? OR summary LIKE ? OR details_json LIKE ?)")
            params.extend([like, like, like])
        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        params.append(max(1, min(int(limit), 50)))
        rows = self._exec(
            f"""
            SELECT id, chat_id, action_type, summary, details_json, source, created_at
            FROM activity_logs
            {where}
            ORDER BY id DESC
            LIMIT ?
            """,
            tuple(params),
            fetch="all",
        )
        for r in rows:
            if r.get("created_at") is not None:
                r["created_at"] = str(r["created_at"])
        return rows

    # --- Dynamic Telegram Method Registry ---

    def save_tg_methods(self, specs: list[dict[str, Any]]) -> None:
        if not specs:
            return
        sql = self._ph(
            """
            INSERT INTO tg_method_registry
                (name, required_json, optional_json, requires_owner, mutating, idempotent, description, source, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
            ON CONFLICT(name) DO UPDATE SET
                required_json = excluded.required_json,
                optional_json = excluded.optional_json,
                requires_owner = excluded.requires_owner,
                mutating = excluded.mutating,
                idempotent = excluded.idempotent,
                description = excluded.description,
                source = excluded.source,
                updated_at = CURRENT_TIMESTAMP
            """
        )
        rows = []
        for spec in specs:
            name = str(spec.get("name", "")).strip()
            if not name:
                continue
            rows.append((
                name,
                json.dumps(list(spec.get("required") or []), ensure_ascii=False),
                json.dumps(list(spec.get("optional") or []), ensure_ascii=False),
                1 if spec.get("requires_owner") else 0,
                1 if spec.get("mutating", True) else 0,
                1 if spec.get("idempotent", True) else 0,
                str(spec.get("description") or "")[:400],
                str(spec.get("source") or "docs_bot")[:40],
            ))
        if not rows:
            return
        if self.is_postgres:
            conn = self._pg_pool.getconn()
            broken = False
            try:
                with conn:
                    with conn.cursor() as cur:
                        cur.executemany(sql, rows)
            except Exception:
                broken = True
                try:
                    self._pg_pool.putconn(conn, close=True)
                except Exception:
                    pass
                raise
            finally:
                if not broken:
                    try:
                        self._pg_pool.putconn(conn)
                    except Exception:
                        pass
            return
        conn = sqlite3.connect(self.db_path)
        try:
            with conn:
                conn.executemany(sql, rows)
        finally:
            conn.close()

    def save_tg_method(self, spec: dict[str, Any]) -> None:
        name = str(spec.get("name", "")).strip()
        if not name:
            return
        self._exec(
            """
            INSERT INTO tg_method_registry
                (name, required_json, optional_json, requires_owner, mutating, idempotent, description, source, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
            ON CONFLICT(name) DO UPDATE SET
                required_json = excluded.required_json,
                optional_json = excluded.optional_json,
                requires_owner = excluded.requires_owner,
                mutating = excluded.mutating,
                idempotent = excluded.idempotent,
                description = excluded.description,
                source = excluded.source,
                updated_at = CURRENT_TIMESTAMP
            """,
            (
                name,
                json.dumps(list(spec.get("required") or []), ensure_ascii=False),
                json.dumps(list(spec.get("optional") or []), ensure_ascii=False),
                1 if spec.get("requires_owner") else 0,
                1 if spec.get("mutating", True) else 0,
                1 if spec.get("idempotent", True) else 0,
                str(spec.get("description") or "")[:400],
                str(spec.get("source") or "docs_bot")[:40],
            ),
        )

    def list_tg_methods(self) -> list[dict[str, Any]]:
        rows = self._exec(
            """
            SELECT name, required_json, optional_json, requires_owner, mutating, idempotent, description, source
            FROM tg_method_registry
            ORDER BY name ASC
            """,
            fetch="all",
        )
        out: list[dict[str, Any]] = []
        for r in rows:
            try:
                req = json.loads(r.get("required_json") or "[]")
            except Exception:
                req = []
            try:
                opt = json.loads(r.get("optional_json") or "[]")
            except Exception:
                opt = []
            out.append(
                {
                    "name": r["name"],
                    "required": req,
                    "optional": opt,
                    "requires_owner": bool(r.get("requires_owner")),
                    "mutating": bool(r.get("mutating", 1)),
                    "idempotent": bool(r.get("idempotent", 1)),
                    "description": r.get("description") or "",
                    "source": r.get("source") or "docs_bot",
                }
            )
        return out
