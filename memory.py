import json
import sqlite3
import threading
from pathlib import Path
from typing import Any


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
        if self.is_postgres:
            self._init_pg_pool()
        self._init_db()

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
                            cur.execute(q, params)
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
        finally:
            conn.close()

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

    def remember(self, key: str, value: str) -> None:
        self._exec(
            """
            INSERT INTO facts (key, value, updated_at)
            VALUES (?, ?, CURRENT_TIMESTAMP)
            ON CONFLICT(key) DO UPDATE SET
                value = excluded.value,
                updated_at = CURRENT_TIMESTAMP
            """,
            (key.strip(), value.strip()),
        )
        with self._lock:
            self._facts_cache = None

    def recall(self, key: str | None = None) -> dict[str, Any]:
        if key:
            row = self._exec(
                "SELECT key, value, updated_at FROM facts WHERE key = ?",
                (key.strip(),),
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
        facts = {row["key"]: row["value"] for row in rows}
        with self._lock:
            self._facts_cache = facts
        return dict(facts)

    def forget(self, key: str) -> bool:
        count = self._exec("DELETE FROM facts WHERE key = ?", (key.strip(),))
        with self._lock:
            self._facts_cache = None
        return count > 0

    # --- Gradual Learning Store ---

    def save_learning(self, topic: str, lesson: str, category: str = "general") -> None:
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
