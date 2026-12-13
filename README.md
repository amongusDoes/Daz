# Daz — Autonomous Telegram AI Agent

**Daz** is an autonomous, owner-only Telegram AI agent that executes full natural-language workflows, adapts to its host environment, supports **both keyless and key-based custom AI APIs** (addable and switchable right from Telegram chat), and can **inspect, edit, syntax-check, and restart its own code**.

## Features

- **Full Natural-Language Workflows**: Plans multi-step tasks, runs Python/shell commands, inspects errors, fixes them, and sends back results or files.
- **Custom AI APIs (Keyless & Keyed)**:
  - Works with any OpenAI-compatible endpoint (Ollama, local/free keyless proxies, OpenRouter, OpenAI, custom REST APIs) or Google Gemini.
  - **Add/Switch via Chat**: Paste a URL in plain English (e.g. *"Use this keyless AI API: https://my-endpoint.com/v1"*) or run `/addapi <url> [model] [key]` — Daz probes `/models`, tests completion, saves it in SQLite, and switches on the fly without hardcoding.
- **Self-Editing & Self-Fixing**: Daz can read his own source files (`list_own_code`, `read_own_code`), apply edits with automatic `.bak` backups and `py_compile` syntax verification (`edit_own_code`), roll back if needed, and cleanly restart himself (`restart_self`).
- **Owner-Only Authorization**: Only `OWNER_IDS` can run tasks or approve commands in private or group chats.
- **Private & Group Chats**: Responds directly in private chats (including uploaded files) and via `@mention`, reply, or `/ask` in groups.

- **Every Telegram Bot API method**: on startup Daz loads the complete method list from Telegram's official Bot API index in the background, so it can run any action a bot can do (including methods newer than the built-in seed list). For any method it can pull the official documentation on demand (`discover_telegram_api`) before calling it. Genuine Bot API limits (e.g. a bot cannot join groups or create chats by itself) are explained honestly instead of faked.
- **Natural AI replies**: every reply, including failures such as a missing admin right, is written by the AI from what actually happened. Set `FAST_TG_REPLY=true` only if you prefer instant canned confirmations for simple setting changes over natural wording.

## Hosting on Altare.gg

1. Connect this GitHub repository to your Altare.gg Python server.
2. Set install command: `pip install -r requirements.txt`
3. Set startup command: `python bot.py`
4. Add environment variables (`TELEGRAM_BOT_TOKEN`, `OWNER_IDS`, and either `AI_BASE_URL` + `AI_MODEL` or `GEMINI_API_KEY`).
5. Start the server and send `/whoami` to Daz on Telegram if you need your numeric User ID.

## Commands

- `/start` — Check authorization status
- `/whoami` — Get your User ID and Chat ID
- `/providers` — List saved AI APIs and the active one
- `/addapi <url> [model] [key]` — Probe, save, and activate an AI API
- `/env` — Inspect host OS, Python, disk, and CLI tools
- `/memory` — View saved persistent facts
- `/reset` — Clear chat history
- `/restart` — Restart Daz cleanly
