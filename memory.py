import sqlite3
from pathlib import Path
from typing import Any


class MemoryStore:
    """SQLite-backed per-chat history, persistent facts, and dynamic AI providers."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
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

    def add_message(self, chat_id: int, role: str, content: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO chat_history (chat_id, role, content) VALUES (?, ?, ?)",
                (chat_id, role, content),
            )

    def get_history(self, chat_id: int, limit: int = 24) -> list[dict[str, str]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT role, content FROM (
                    SELECT id, role, content
                    FROM chat_history
                    WHERE chat_id = ?
                    ORDER BY id DESC
                    LIMIT ?
                ) ORDER BY id ASC
                """,
                (chat_id, limit),
            ).fetchall()
        return [{"role": row["role"], "content": row["content"]} for row in rows]

    def clear_history(self, chat_id: int) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM chat_history WHERE chat_id = ?", (chat_id,))

    def remember(self, key: str, value: str) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO facts (key, value, updated_at)
                VALUES (?, ?, CURRENT_TIMESTAMP)
                ON CONFLICT(key) DO UPDATE SET
                    value = excluded.value,
                    updated_at = CURRENT_TIMESTAMP
                """,
                (key.strip(), value.strip()),
            )

    def recall(self, key: str | None = None) -> dict[str, Any]:
        with self._connect() as conn:
            if key:
                row = conn.execute(
                    "SELECT key, value, updated_at FROM facts WHERE key = ?",
                    (key.strip(),),
                ).fetchone()
                return dict(row) if row else {}
            rows = conn.execute(
                "SELECT key, value, updated_at FROM facts ORDER BY updated_at DESC"
            ).fetchall()
        return {row["key"]: row["value"] for row in rows}

    def forget(self, key: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM facts WHERE key = ?", (key.strip(),))
            return cur.rowcount > 0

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
        with self._connect() as conn:
            if activate:
                conn.execute("UPDATE ai_providers SET is_active = 0")
            conn.execute(
                """
                INSERT INTO ai_providers (name, provider_type, base_url, api_key, model, is_active, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
                ON CONFLICT(name) DO UPDATE SET
                    provider_type = excluded.provider_type,
                    base_url = excluded.base_url,
                    api_key = excluded.api_key,
                    model = excluded.model,
                    is_active = CASE WHEN ? THEN 1 ELSE ai_providers.is_active END,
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

    def get_active_provider(self) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT name, provider_type, base_url, api_key, model, is_active FROM ai_providers WHERE is_active = 1 LIMIT 1"
            ).fetchone()
            return dict(row) if row else None

    def list_providers(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT name, provider_type, base_url, api_key, model, is_active, updated_at FROM ai_providers ORDER BY is_active DESC, name ASC"
            ).fetchall()
            result = []
            for row in rows:
                item = dict(row)
                key = item.get("api_key", "")
                item["has_key"] = bool(key)
                item["api_key_preview"] = f"{key[:4]}...{key[-3:]}" if len(key) > 8 else ("set" if key else "keyless")
                item.pop("api_key", None)
                result.append(item)
            return result

    def set_active_provider(self, name: str) -> bool:
        with self._connect() as conn:
            row = conn.execute("SELECT name FROM ai_providers WHERE name = ?", (name.strip(),)).fetchone()
            if not row:
                return False
            conn.execute("UPDATE ai_providers SET is_active = 0")
            conn.execute("UPDATE ai_providers SET is_active = 1 WHERE name = ?", (name.strip(),))
            return True

    def delete_provider(self, name: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM ai_providers WHERE name = ?", (name.strip(),))
            return cur.rowcount > 0
