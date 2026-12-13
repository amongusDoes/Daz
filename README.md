# Daz

Minimal Telegram chatbot.

## Commands
- `/start` — Greet and start chatting
- `/clear` — Clear in-memory conversation history
- `/whoami` — Show your Telegram user ID

## Environment Variables
- `TELEGRAM_BOT_TOKEN` — Telegram bot token from `@BotFather`
- `AI_BASE_URL` — AI endpoint URL (query-param style like `https://example.com/chat?prompt=` or OpenAI-compatible base URL)
- `AI_API_KEY` — Optional Bearer token for OpenAI-compatible endpoints
- `AI_MODEL` — Optional model name (default: `gpt-4o-mini`)
- `OWNER_IDS` — Optional comma-separated Telegram user IDs (leave empty to allow anyone)
- `MAX_HISTORY_TURNS` — Number of recent turns kept in memory per chat (default: `10`)
