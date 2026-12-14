# Daz (2-Layer v2)

Clean, anti-hallucination 2-layer Telegram AI assistant:
- **Layer 1 (`layer1.py`)**: Small, strict JSON router + grounded reply formatter.
- **Layer 2 (`layer2.py`)**: Deterministic context/ID resolver, direct Telegram Bot API executor, and ground-truth reporter.
- **Docs & Export (`docs_lookup.py`)**: Curated core Bot API methods, live `docs-bot` search, and `/methods` file export.
- **Storage (`db.py`)**: Neon PostgreSQL (with SQLite fallback) for `known_users`, `recent_messages`, `pending_join_requests`, `saved_commands`, `bot_methods_cache`, and `chat_history`.
