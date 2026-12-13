import os
from dataclasses import dataclass, field
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()


def _parse_int_set(raw: str) -> set[int]:
    ids: set[int] = set()
    for part in raw.split(","):
        part = part.strip()
        if part.lstrip("-").isdigit():
            ids.add(int(part))
    return ids


def _parse_port() -> int:
    for key in ("PORT", "SERVER_PORT"):
        val = os.getenv(key, "").strip()
        if val.isdigit():
            return int(val)
    return 10000


@dataclass(frozen=True)
class Config:
    bot_name: str = "Daz"
    base_dir: Path = field(default_factory=lambda: Path(__file__).resolve().parent)
    telegram_bot_token: str = field(
        default_factory=lambda: os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    )
    port: int = field(default_factory=_parse_port)
    database_url: str = field(
        default_factory=lambda: os.getenv("DATABASE_URL", "").strip()
    )
    # Default AI provider settings (can be overridden/added at runtime via chat)
    ai_provider_type: str = field(
        default_factory=lambda: os.getenv("AI_PROVIDER_TYPE", "").strip().lower()
    )
    ai_base_url: str = field(
        default_factory=lambda: os.getenv("AI_BASE_URL", "").strip()
    )
    ai_api_key: str = field(
        default_factory=lambda: os.getenv("AI_API_KEY", "").strip()
    )
    ai_model: str = field(
        default_factory=lambda: os.getenv("AI_MODEL", "").strip()
    )
    gemini_api_key: str = field(
        default_factory=lambda: os.getenv("GEMINI_API_KEY", "").strip()
    )
    gemini_model: str = field(
        default_factory=lambda: os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip()
    )
    owner_ids: set[int] = field(
        default_factory=lambda: _parse_int_set(os.getenv("OWNER_IDS", ""))
    )
    workspace_dir: Path = field(
        default_factory=lambda: Path(os.getenv("WORKSPACE_DIR", "./workspace")).resolve()
    )
    db_path: Path = field(
        default_factory=lambda: Path(os.getenv("DB_PATH", "./daz_data.db")).resolve()
    )
    confirm_dangerous: bool = field(
        default_factory=lambda: os.getenv("CONFIRM_DANGEROUS", "true").lower()
        in {"1", "true", "yes", "on"}
    )
    max_agent_steps: int = field(
        default_factory=lambda: int(os.getenv("MAX_AGENT_STEPS", "8"))
    )
    max_history_turns: int = field(
        default_factory=lambda: int(os.getenv("MAX_HISTORY_TURNS", "8"))
    )
    fast_tg_reply: bool = field(
        default_factory=lambda: os.getenv("FAST_TG_REPLY", "false").lower()
        in {"1", "true", "yes", "on"}
    )
    command_timeout: int = field(
        default_factory=lambda: int(os.getenv("COMMAND_TIMEOUT", "60"))
    )

    def validate(self) -> None:
        if not self.telegram_bot_token:
            raise ValueError("TELEGRAM_BOT_TOKEN is required in .env")
        self.workspace_dir.mkdir(parents=True, exist_ok=True)
