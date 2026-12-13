import json
import re
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

from config import Config
from llm_client import UnifiedLLMClient
from memory import MemoryStore
from tools import AgentToolbox, get_environment_profile, is_dangerous_command


@dataclass
class AgentResponse:
    text: str
    attachments: list[dict[str, str]]
    pending_confirmation: dict[str, Any] | None = None
    restart_requested: bool = False


TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "name": "inspect_environment",
        "description": "Inspect the host OS, Python version, disk space, code directory, workspace path, and available CLI tools.",
        "parameters": {"type": "object", "properties": {}},
    },
    {
        "name": "discover_telegram_api",
        "description": "Layer 1 discovery tool: search Telegram Bot API docs (docs-bot) ONLY when unsure of a method name or its required parameters. For standard/known methods, call telegram_api directly.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Method name or keyword (e.g. 'setMyProfilePhoto', 'forum topic', 'promoteChatMember')"},
            },
            "required": ["query"],
        },
    },
    {
        "name": "telegram_api",
        "description": "Layer 2 deterministic executor for ANY Telegram Bot API method. Validates parameters, permissions, rate limits, and duplicates, and executes with bot token kept secure inside Layer 2. Local workspace file paths in params are automatically uploaded as multipart files.",
        "parameters": {
            "type": "object",
            "properties": {
                "method": {"type": "string", "description": "Telegram Bot API method name"},
                "params": {"type": "object", "description": "JSON parameters for the method"},
                "request_id": {"type": "string", "description": "Optional idempotency key for duplicate prevention"},
            },
            "required": ["method"],
        },
    },
    {
        "name": "fetch_image",
        "description": "Fetch/download an image from any HTTP/HTTPS URL in any format (PNG, JPG, WEBP, GIF, SVG, AVIF, etc.) and save it to the workspace.",
        "parameters": {
            "type": "object",
            "properties": {
                "url": {"type": "string", "description": "Direct image URL"},
                "filename": {"type": "string", "description": "Optional target filename"},
            },
            "required": ["url"],
        },
    },
    {
        "name": "understand_image",
        "description": "Analyze an image in the workspace using Cactus Mirage. ONLY call this when the user asks to describe, analyze, or read an image—NEVER call it when the user asks to use/set/send an image. Omit `sections` unless needed.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Image path or filename in workspace"},
                "sections": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional Mirage sections: 'description', 'objects', 'text', 'relations', 'events'",
                },
                "language": {"type": "string", "description": "Optional output language code (default 'en')"},
            },
            "required": ["path"],
        },
    },
    {
        "name": "understand_audio",
        "description": "Transcribe and understand a voice note or audio file in the workspace.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Audio/voice file path or filename in workspace"},
                "prompt": {"type": "string", "description": "Optional question or instruction for the audio"},
            },
            "required": ["path"],
        },
    },
    {
        "name": "save_api",
        "description": "Save ANY external HTTP/REST API endpoint (image search, weather, anime, translation, etc.) with its use case, URL/placeholders, method, params template, and response hint so you can reuse it automatically later.",
        "parameters": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "Short slug name (e.g. 'pinterest_image_search')"},
                "use_case": {"type": "string", "description": "When to use this API (e.g. 'search images / anime / characters')"},
                "base_url": {"type": "string", "description": "Base URL or URL with {placeholders}"},
                "http_method": {"type": "string", "description": "HTTP method: GET or POST (default GET)"},
                "params_template": {"type": "object", "description": "Default query/JSON parameter template"},
                "headers": {"type": "object", "description": "Optional HTTP headers"},
                "response_hint": {"type": "string", "description": "How to extract results from the API response"},
            },
            "required": ["name", "use_case", "base_url"],
        },
    },
    {
        "name": "list_apis",
        "description": "List all saved external APIs and their use cases.",
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string", "description": "Optional keyword filter"}},
        },
    },
    {
        "name": "call_api",
        "description": "Call a previously saved external API by name or use case, passing parameters to fill placeholders or query/JSON params.",
        "parameters": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "Saved API name or use case keyword"},
                "params": {"type": "object", "description": "Parameters to pass (e.g. {'q': 'kakashi'})"},
                "url_override": {"type": "string", "description": "Optional full URL override"},
            },
            "required": ["name"],
        },
    },
    {
        "name": "delete_api",
        "description": "Delete a saved external API by name.",
        "parameters": {
            "type": "object",
            "properties": {"name": {"type": "string", "description": "Saved API name"}},
            "required": ["name"],
        },
    },
    {
        "name": "run_shell",
        "description": "Execute a shell command in the workspace directory and return exit code, stdout, and stderr.",
        "parameters": {
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "Shell command to execute"},
                "timeout": {"type": "integer", "description": "Timeout in seconds (max 300)"},
            },
            "required": ["command"],
        },
    },
    {
        "name": "run_python",
        "description": "Execute Python 3 code in a subprocess inside the workspace and return stdout/stderr.",
        "parameters": {
            "type": "object",
            "properties": {
                "code": {"type": "string", "description": "Python 3 source code to run"},
                "timeout": {"type": "integer", "description": "Timeout in seconds (max 300)"},
            },
            "required": ["code"],
        },
    },
    {
        "name": "read_file",
        "description": "Read a UTF-8 text file from the workspace or filesystem.",
        "parameters": {
            "type": "object",
            "properties": {"path": {"type": "string", "description": "File path"}},
            "required": ["path"],
        },
    },
    {
        "name": "write_file",
        "description": "Write text content to a file in the workspace.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Destination file path"},
                "content": {"type": "string", "description": "File content"},
            },
            "required": ["path", "content"],
        },
    },
    {
        "name": "list_directory",
        "description": "List files and folders in a directory.",
        "parameters": {
            "type": "object",
            "properties": {"path": {"type": "string", "description": "Directory path (default '.')"}},
        },
    },
    {
        "name": "web_search",
        "description": "Search the open web for current information, news, docs, or facts and return titles, URLs, and snippets.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query"},
                "max_results": {"type": "integer", "description": "Max results (default 5)"},
            },
            "required": ["query"],
        },
    },
    {
        "name": "web_fetch",
        "description": "Fetch a URL and extract readable text (useful for discovering APIs or Telegram Bot API docs).",
        "parameters": {
            "type": "object",
            "properties": {"url": {"type": "string", "description": "HTTP/HTTPS URL"}},
            "required": ["url"],
        },
    },
    {
        "name": "send_file_to_chat",
        "description": "Send an image or file from the workspace to the user in Telegram.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "File path"},
                "caption": {"type": "string", "description": "Optional caption"},
            },
            "required": ["path"],
        },
    },
    {
        "name": "remember_fact",
        "description": "Save a persistent fact, preference, or workflow instruction across sessions.",
        "parameters": {
            "type": "object",
            "properties": {
                "key": {"type": "string", "description": "Short key"},
                "value": {"type": "string", "description": "Fact or instruction"},
            },
            "required": ["key", "value"],
        },
    },
    {
        "name": "recall_facts",
        "description": "Retrieve a remembered fact by key or all remembered facts.",
        "parameters": {
            "type": "object",
            "properties": {"key": {"type": "string", "description": "Optional key"}},
        },
    },
    {
        "name": "learn_lesson",
        "description": "Save a reusable lesson, owner instruction, or behavioral rule so you follow it in all future sessions. Use category='owner_instruction' whenever the owner gives an 'Instruction:' or tells you to never/always do something.",
        "parameters": {
            "type": "object",
            "properties": {
                "topic": {"type": "string", "description": "Short unique snake_case topic slug"},
                "lesson": {"type": "string", "description": "Clear rule of what to do or never do"},
                "category": {"type": "string", "description": "Category: 'owner_instruction', 'preference', 'workflow', or 'fix'"},
            },
            "required": ["topic", "lesson"],
        },
    },
    {
        "name": "recall_learnings",
        "description": "Search or list previously learned lessons, owner preferences, and saved owner instructions.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Optional search keyword"},
                "category": {"type": "string", "description": "Optional category filter (e.g. 'owner_instruction')"},
            },
        },
    },
    {
        "name": "forget_learning",
        "description": "Delete a saved owner instruction or lesson by its topic slug.",
        "parameters": {
            "type": "object",
            "properties": {"topic": {"type": "string", "description": "Exact topic slug to remove"}},
            "required": ["topic"],
        },
    },
    {
        "name": "get_activity_log",
        "description": "Inspect Daz's recent activity, fired scheduled reminders, automation triggers, and errors to find the exact root cause of why something happened or was sent.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Optional keyword filter (e.g. 'welcome', 'reminder', 'join')"},
                "chat_id": {"type": "integer", "description": "Optional chat_id filter"},
                "limit": {"type": "integer", "description": "Max entries (default 15)"},
            },
        },
    },
    {
        "name": "add_ai_provider",
        "description": "Test, save, and optionally activate a custom AI API endpoint (supports both keyless and key-based APIs).",
        "parameters": {
            "type": "object",
            "properties": {
                "base_url": {"type": "string", "description": "Base or chat/completions URL of the AI API"},
                "name": {"type": "string", "description": "Optional friendly name"},
                "api_key": {"type": "string", "description": "API key (leave empty string for keyless APIs)"},
                "model": {"type": "string", "description": "Model ID (auto-discovered if omitted)"},
                "activate": {"type": "boolean", "description": "Whether to switch to this API immediately (default true)"},
            },
            "required": ["base_url"],
        },
    },
    {
        "name": "list_ai_providers",
        "description": "List all saved custom AI APIs and show which one is currently active.",
        "parameters": {"type": "object", "properties": {}},
    },
    {
        "name": "switch_ai_provider",
        "description": "Switch Daz's active AI API to a previously saved provider by name.",
        "parameters": {
            "type": "object",
            "properties": {"name": {"type": "string", "description": "Saved provider name"}},
            "required": ["name"],
        },
    },
    {
        "name": "remove_ai_provider",
        "description": "Delete a saved AI API provider by name.",
        "parameters": {
            "type": "object",
            "properties": {"name": {"type": "string", "description": "Provider name"}},
            "required": ["name"],
        },
    },
    {
        "name": "manage_wake_words",
        "description": "List, add, remove, or replace group trigger wake words/names (case-insensitive, e.g. daz, dazai, spidyy, spidy).",
        "parameters": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "description": "'list', 'add', 'remove', or 'set'"},
                "words": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Wake words/names to add, remove, or set",
                },
            },
            "required": ["action"],
        },
    },
    {
        "name": "set_response_rule",
        "description": "Control where and to whom Daz responds: per-chat ('owner_only', 'everyone', 'muted'), per-user (allow_private, allow_group, chat_id), global, list, or reset.",
        "parameters": {
            "type": "object",
            "properties": {
                "scope": {"type": "string", "description": "'chat', 'user', 'global', 'list', or 'reset'"},
                "mode": {"type": "string", "description": "For chat/global: 'owner_only', 'everyone', or 'muted'"},
                "chat_id": {"type": "integer", "description": "Target chat/group ID (0 for global)"},
                "user_id": {"type": "integer", "description": "Target user ID (for scope='user')"},
                "username": {"type": "string", "description": "Optional target username"},
                "display_name": {"type": "string", "description": "Optional target display name"},
                "allow_private": {"type": "boolean", "description": "Allow this user in private chat"},
                "allow_group": {"type": "boolean", "description": "Allow this user in group chat"},
                "only_this_chat": {"type": "boolean", "description": "If true, respond ONLY in chat_id and ignore other chats"},
                "private_disabled": {"type": "boolean", "description": "If true, disable private chat responses; if false, re-enable"},
                "groups_disabled": {"type": "boolean", "description": "If true, disable responses in ALL groups; if false, re-enable"},
                "always_reply": {"type": "boolean", "description": "If true, reply to every message in the group/groups even without wake word or mention; if false, require wake word"},
            },
            "required": ["scope"],
        },
    },
    {
        "name": "create_automation",
        "description": "Create an autonomous event-driven rule: auto-accept join requests, notify owner when someone texts in a group, or auto-promote someone to admin on join.",
        "parameters": {
            "type": "object",
            "properties": {
                "trigger_type": {"type": "string", "description": "'join_request', 'message', or 'member_join'"},
                "action_type": {"type": "string", "description": "'approve_join_request', 'notify_owner', or 'promote_admin'"},
                "chat_id": {"type": "integer", "description": "Target group chat_id (0 for any)"},
                "target_user_id": {"type": "integer", "description": "Specific user ID (0 for anyone)"},
                "target_username": {"type": "string", "description": "Optional target username without @"},
                "target_name": {"type": "string", "description": "Optional target display name"},
                "keyword_filter": {"type": "string", "description": "Optional text/keyword filter for 'message' trigger"},
                "one_shot": {"type": "boolean", "description": "True if rule should fire only once then deactivate"},
                "notify_owner": {"type": "boolean", "description": "Whether to DM the owner when the rule fires (default true)"},
                "full_admin": {"type": "boolean", "description": "For promote_admin: grant all admin rights"},
                "admin_rights": {"type": "object", "description": "For promote_admin: specific Telegram ChatAdministratorRights booleans"},
            },
            "required": ["trigger_type", "action_type"],
        },
    },
    {
        "name": "list_automations",
        "description": "List all active event-driven automation rules.",
        "parameters": {"type": "object", "properties": {}},
    },
    {
        "name": "delete_automation",
        "description": "Delete an automation rule by rule_id.",
        "parameters": {
            "type": "object",
            "properties": {"rule_id": {"type": "integer", "description": "Automation rule ID"}},
            "required": ["rule_id"],
        },
    },
    {
        "name": "schedule_reminder",
        "description": "Schedule a message or reminder to be sent after delay_seconds or at an ISO-8601 timestamp (run_at_iso).",
        "parameters": {
            "type": "object",
            "properties": {
                "message": {"type": "string", "description": "Reminder or message text to send"},
                "delay_seconds": {"type": "integer", "description": "Delay in seconds (e.g. 60 for 1 min, 3600 for 1 hr)"},
                "run_at_iso": {"type": "string", "description": "ISO-8601 timestamp (e.g. '2026-12-10T18:30:00+00:00')"},
                "target_chat_id": {"type": "integer", "description": "Target chat ID (defaults to owner DM if 0)"},
                "repeat_seconds": {"type": "integer", "description": "Optional repeat interval in seconds (0 = one-time)"},
            },
            "required": ["message"],
        },
    },
    {
        "name": "list_reminders",
        "description": "List all active scheduled reminders/messages.",
        "parameters": {"type": "object", "properties": {}},
    },
    {
        "name": "cancel_reminder",
        "description": "Cancel a scheduled reminder by task_id.",
        "parameters": {
            "type": "object",
            "properties": {"task_id": {"type": "integer", "description": "Scheduled task ID"}},
            "required": ["task_id"],
        },
    },
]



SPECIALIZED_PROMPT_MODULES: list[dict[str, str]] = [
    {
        "module_key": "telegram_admin",
        "title": "Telegram Bot & Group Admin",
        "category": "telegram",
        "content": (
            "Two-layer Telegram execution: call telegram_api(method, params) DIRECTLY for standard/known methods—only call discover_telegram_api(query) first when unsure of a method or its parameters. NEVER use web_fetch for Telegram actions. "
            "Bot settings: setMyName(name), setMyDescription(description), setMyShortDescription(short_description), setMyProfilePhoto(photo=<local_path>), removeMyProfilePhoto(), setMyCommands(commands), deleteMyCommands(), getMe(). "
            "Group & forum settings (use exact chat_id from <context>): setChatTitle(chat_id, title), setChatDescription(chat_id, description), setChatPhoto(chat_id, photo=<local_path>), deleteChatPhoto(chat_id), pinChatMessage(chat_id, message_id), unpinChatMessage(chat_id, message_id), createForumTopic(chat_id, name), editForumTopic(chat_id, message_thread_id, name), closeForumTopic(chat_id, message_thread_id), reopenForumTopic(chat_id, message_thread_id), deleteForumTopic(chat_id, message_thread_id), setMessageReaction(chat_id, message_id, reaction), setChatPermissions(chat_id, permissions), banChatMember, unbanChatMember, restrictChatMember, promoteChatMember, createChatInviteLink, getChat(chat_id), getChatAdministrators(chat_id). "
            "Uploaded/replied media files in context are local files—pass their filename/path directly to telegram_api (setChatPhoto, setMyProfilePhoto, sendPhoto) or send_file_to_chat; they upload automatically. "
            "To send the current group photo: call telegram_api('getChat', {'chat_id': ...}) -> pass photo_local_path to send_file_to_chat(path). "
            "Telegram setChatTitle/setMyName are plain text—never put ** Markdown in them. Never call sendMessage just to reply. If a call fails with permission_issue=True, tell the user clearly which admin permission is missing."
        ),
    },
    {
        "module_key": "response_rules",
        "title": "Wake Words & Response Scope",
        "category": "access",
        "content": (
            "MUST call set_response_rule for group/private/reply/mute/always-reply rules (NEVER use create_automation for reply rules). "
            "Reply to every message in this group (no wake word needed): scope='chat', chat_id=<id>, always_reply=True, mode='everyone' (or mode='owner_only' if owner-only). "
            "Stop always-reply (require wake word again): scope='chat', chat_id=<id>, always_reply=False. "
            "Only in private: scope='global', groups_disabled=True, private_disabled=False, only_this_chat=False. "
            "Unlock private: scope='global', private_disabled=False, only_this_chat=False. "
            "Group wake-word only: scope='chat', chat_id=<id>, mode='owner_only', always_reply=False, only_this_chat=False. "
            "Set only_this_chat=True ONLY if told to respond exclusively in that single chat. "
            "Use manage_wake_words for trigger names. If 'this person' has no user_id/reply, ask for reply or ID."
        ),
    },
    {
        "module_key": "automations",
        "title": "Automations & Reminders",
        "category": "automation",
        "content": (
            "Use create_automation for join_request->approve_join_request, message->notify_owner, member_join->promote_admin. "
            "Ask for reply or user ID if target person is unspecified. "
            "Use schedule_reminder(message, delay_seconds/run_at_iso, target_chat_id) for timed messages."
        ),
    },
    {
        "module_key": "external_apis",
        "title": "External HTTP APIs & Media Fetch",
        "category": "api",
        "content": (
            "Save user-provided APIs with save_api(name, use_case, base_url, http_method, params_template, response_hint). "
            "Use web_search(query) for general web searches and web_fetch(url) to read pages—NEVER use specialized/image saved APIs (like pinterest_search) for general web queries. Execute saved APIs via call_api(name, params). Download image URLs with fetch_image(url) and send via send_file_to_chat(path)."
        ),
    },
    {
        "module_key": "images",
        "title": "Image Analysis (Cactus Mirage)",
        "category": "vision",
        "content": (
            "Call understand_image(path) ONLY when asked to describe, analyze, or OCR an image. "
            "Never call understand_image when asked to set/use/send an image."
        ),
    },
    {
        "module_key": "system_code",
        "title": "Shell, Python, Files & Web",
        "category": "system",
        "content": (
            "Use run_shell, run_python, read_file, write_file, list_directory, inspect_environment, or web_fetch for code, files, or web docs."
        ),
    },
    {
        "module_key": "memory",
        "title": "Facts, Learnings, Activity Root-Cause & AI Providers",
        "category": "memory",
        "content": (
            "When the owner sends 'Instruction: ...' or '/instruction ...' or tells you to never/always do something, "
            "you MUST call learn_lesson(topic=<short_slug>, lesson=<clear_rule>, category='owner_instruction') BEFORE replying—never claim it was saved without calling the tool. "
            "When asked to show/list instructions, call recall_learnings(category='owner_instruction') and format the actual saved rules cleanly (or state clearly if none exist). "
            "When asked why you sent something, what an unexpected message/action was, or the root cause of any activity, call get_activity_log(query=..., chat_id=...) and explain the exact root cause clearly (e.g. which scheduled reminder or automation rule triggered it). "
            "Use forget_learning(topic) to remove a rule, remember_fact/recall_facts for facts, and add_ai_provider/list_ai_providers/switch_ai_provider/remove_ai_provider for LLM endpoints."
        ),
    },
]

INTENT_TOOL_GROUPS: dict[str, set[str]] = {
    "telegram_admin": {"discover_telegram_api", "telegram_api", "fetch_image", "send_file_to_chat"},
    "response_rules": {"set_response_rule", "manage_wake_words"},
    "automations": {"create_automation", "list_automations", "delete_automation", "schedule_reminder", "list_reminders", "cancel_reminder", "get_activity_log"},
    "external_apis": {"web_search", "web_fetch", "save_api", "list_apis", "call_api", "delete_api", "fetch_image", "send_file_to_chat"},
    "images": {"understand_image", "understand_audio", "fetch_image", "send_file_to_chat", "discover_telegram_api", "telegram_api"},
    "system_code": {"inspect_environment", "run_shell", "run_python", "read_file", "write_file", "list_directory", "web_search", "web_fetch", "send_file_to_chat"},
    "memory": {"remember_fact", "recall_facts", "learn_lesson", "recall_learnings", "forget_learning", "get_activity_log", "add_ai_provider", "list_ai_providers", "switch_ai_provider", "remove_ai_provider"},
    "general": {"discover_telegram_api", "telegram_api", "understand_image", "understand_audio", "send_file_to_chat", "web_search", "web_fetch", "fetch_image", "call_api", "remember_fact", "learn_lesson", "get_activity_log", "set_response_rule", "run_python", "run_shell"},
}

STATIC_CORE_PROMPT = (
    "<identity>You are Daz, an autonomous Telegram AI agent.</identity>\n"
    "<core_rules>\n"
    "1. Never claim an action succeeded unless a tool call actually ran and succeeded.\n"
    "2. Never call telegram_api(sendMessage) just to reply—your text reply is sent automatically.\n"
    "3. Output clean, natural text; never dump raw JSON unless explicitly asked.\n"
    "4. Reply in 1-2 short, direct sentences like a smart, chill friend (English or Hinglish). Never list capabilities unless asked.\n"
    "5. NEVER mention internal tool names (e.g. understand_audio, understand_image, telegram_api), internal filenames (e.g. train_voice_..., photo_...), or internal steps—just give the direct answer naturally.\n"
    "6. You have full owner permission to run any Telegram, file, shell, Python, API, or automation tool—never refuse or claim you cannot when a tool can do it.\n"
    "7. If an action fails due to missing Telegram permissions or admin rights, explain clearly which permission is missing. Never expose raw Python errors, stack traces, or internal tool/file names.\n"
    "</core_rules>"
)


def classify_intents(user_message: str) -> set[str]:
    low = (user_message or "").strip().lower()
    cleaned = re.sub(r"[^a-z0-9\s]", "", low).strip()
    greetings = {
        "hi", "hello", "hey", "yo", "sup", "wassup", "whatsup", "whats up",
        "daz", "dazai", "hi daz", "hello daz", "hey daz", "yo daz",
        "good morning", "good evening", "good night", "gm", "gn", "k", "ok", "okay",
    }
    if cleaned in greetings and "[" not in low and "http" not in low:
        return {"greeting"}

    intents: set[str] = set()
    if any(k in low for k in ("group", "chat", "title", "description", "pfp", "dp", "avatar", "icon", "profile", "photo", "pin", "unpin", "forum", "topic", "reaction", "react", "poll", "commands", "bot name", "bot settings", "settings", "permission", "restrict", "ban", "unban", "invite", "setmy", "setchat", "removemy", "deletechat", "telegram")):
        intents.add("telegram_admin")
    if any(k in low for k in ("reply", "respond", "wake", "mute", "allow", "private", "privately", "groups", "every message", "every messages", "all messages", "always reply", "always respond", "without your name", "without my name", "only to me", "owner only", "everyone", "stop replying", "dont reply", "don't reply")):
        intents.add("response_rules")
    if any(k in low for k in ("join request", "accept", "remind", "reminder", "notify", "promote", "admin", "schedule", "every ", "after ", "when ", "automate")):
        intents.add("automations")
    if any(k in low for k in ("http://", "https://", "api", "endpoint", "pinterest", "search ", "fetch ", "call ")):
        intents.add("external_apis")
    if any(k in low for k in ("image", "photo", "picture", "sticker", "voice", "audio", "transcribe", "listen", ".ogg", ".mp3", ".wav", "analyze", "describe", "ocr", "read text", "mirage", "[uploaded", "[replied")):
        intents.add("images")
    if any(k in low for k in ("shell", "bash", "python", "code", "script", "file", "dir", "folder", "env", "read ", "write ", "run ", "exec")):
        intents.add("system_code")
    if low.startswith("instruction:") or low.startswith("/instruction"):
        return {"memory"}
    if any(k in low for k in ("remember", "recall", "forget", "learn", "lesson", "instruction", "never use", "don't use", "dont use", "never say", "don't say", "dont say", "provider", "model", "fact", "why did", "what is this", "activity", "root cause", "happened", "welcome")):
        intents.add("memory")

    if not intents:
        intents.add("general")
    return intents


def select_tools_for_intents(intents: set[str], all_schemas: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if intents == {"greeting"}:
        return []
    allowed_names: set[str] = set()
    for intent in intents:
        allowed_names |= INTENT_TOOL_GROUPS.get(intent, set())
    if not allowed_names:
        allowed_names = INTENT_TOOL_GROUPS["general"]
    return [t for t in all_schemas if t["name"] in allowed_names]


# Simple Telegram setters whose success needs no LLM wording: reply instantly.
FAST_REPLY_TG_METHODS = {
    "setmyname", "setmydescription", "setmyshortdescription", "setmyprofilephoto",
    "removemyprofilephoto", "setmycommands", "deletemycommands",
    "setchattitle", "setchatdescription", "setchatphoto", "deletechatphoto",
    "pinchatmessage", "unpinchatmessage", "unpinallchatmessages",
}


class DazAgent:
    """Autonomous Telegram AI Agent named Daz."""

    def __init__(self, config: Config, memory: MemoryStore) -> None:
        self.config = config
        self.memory = memory
        self.llm = UnifiedLLMClient()
        self.toolbox = AgentToolbox(config, memory)
        self.pending_approvals: dict[str, dict[str, Any]] = {}
        self.last_trace: list[dict[str, Any]] = []
        self._last_action_by_chat: dict[int, tuple[str, str, bool]] = {}
        self._bg_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="daz_async_db")
        self._env_profile = get_environment_profile(self.config.workspace_dir, self.config.base_dir)
        self._seed_default_provider()
        self.memory.seed_prompt_modules(SPECIALIZED_PROMPT_MODULES)

        self._tool_map = {
            "inspect_environment": self.toolbox.inspect_environment,
            "discover_telegram_api": self.toolbox.discover_telegram_api,
            "telegram_api": self.toolbox.telegram_api,
            "fetch_image": self.toolbox.fetch_image,
            "understand_image": self.toolbox.understand_image,
            "understand_audio": self.toolbox.understand_audio,
            "save_api": self.toolbox.save_api,
            "list_apis": self.toolbox.list_apis,
            "call_api": self.toolbox.call_api,
            "delete_api": self.toolbox.delete_api,
            "run_shell": self.toolbox.run_shell,
            "run_python": self.toolbox.run_python,
            "read_file": self.toolbox.read_file,
            "write_file": self.toolbox.write_file,
            "list_directory": self.toolbox.list_directory,
            "web_search": self.toolbox.web_search,
            "web_fetch": self.toolbox.web_fetch,
            "send_file_to_chat": self.toolbox.send_file_to_chat,
            "remember_fact": self.toolbox.remember_fact,
            "recall_facts": self.toolbox.recall_facts,
            "learn_lesson": self.toolbox.learn_lesson,
            "recall_learnings": self.toolbox.recall_learnings,
            "forget_learning": self.toolbox.forget_learning,
            "get_activity_log": self.toolbox.get_activity_log,
            "add_ai_provider": self.toolbox.add_ai_provider,
            "list_ai_providers": self.toolbox.list_ai_providers,
            "switch_ai_provider": self.toolbox.switch_ai_provider,
            "remove_ai_provider": self.toolbox.remove_ai_provider,
            "manage_wake_words": self.toolbox.manage_wake_words,
            "set_response_rule": self.toolbox.set_response_rule,
            "create_automation": self.toolbox.create_automation,
            "list_automations": self.toolbox.list_automations,
            "delete_automation": self.toolbox.delete_automation,
            "schedule_reminder": self.toolbox.schedule_reminder,
            "list_reminders": self.toolbox.list_reminders,
            "cancel_reminder": self.toolbox.cancel_reminder,
        }

    def _seed_default_provider(self) -> None:
        if self.memory.get_active_provider() is not None:
            return
        if self.config.ai_base_url:
            self.memory.upsert_provider(
                name="default-custom",
                provider_type=self.config.ai_provider_type or "openai_compatible",
                base_url=self.config.ai_base_url,
                api_key=self.config.ai_api_key,
                model=self.config.ai_model or "gpt-4o-mini",
                activate=True,
            )
        elif self.config.gemini_api_key:
            self.memory.upsert_provider(
                name="default-gemini",
                provider_type="gemini",
                base_url="",
                api_key=self.config.gemini_api_key,
                model=self.config.gemini_model,
                activate=True,
            )

    def _get_active_provider(self) -> dict[str, Any]:
        active = self.memory.get_active_provider()
        if active:
            return active
        raise RuntimeError(
            "No AI API configured yet. Paste an API URL in chat or use /addapi."
        )

    def _build_system_prompt(
        self,
        chat_ctx: dict[str, Any],
        active_provider: dict[str, Any],
        intents: set[str] | None = None,
        user_query: str = "",
    ) -> str:
        active_intents = intents or {"general"}
        chat_id = chat_ctx.get("chat_id")
        chat_type = chat_ctx.get("chat_type", "private")
        chat_title = chat_ctx.get("chat_title") or "Direct Message"
        sender_name = chat_ctx.get("sender_name") or "Owner"
        sender_username = chat_ctx.get("sender_username") or ""
        sender_id = chat_ctx.get("sender_id")
        sender_tag = f"@{sender_username}" if sender_username else f"id={sender_id}"
        is_owner = bool(chat_ctx.get("is_owner", True))

        if active_intents == {"greeting"}:
            return (
                f"{STATIC_CORE_PROMPT}\n"
                "<context>\n"
                f"Chat: id={chat_id}, type={chat_type}, title={json.dumps(chat_title, ensure_ascii=False)} | Sender: {sender_name}\n"
                "</context>"
            )

        now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        env = self._env_profile
        intent_keys = [k for k in active_intents if k not in {"greeting", "general"}]
        modules = self.memory.search_prompt_modules(user_query, intent_keys=intent_keys, limit=2)
        mod_block = ""
        if modules:
            mod_lines = [f"- {m['title']}: {m['content']}" for m in modules]
            mod_block = "<instructions>\n" + "\n".join(mod_lines) + "\n</instructions>\n"

        ctx_parts = [
            f"Current Time: {now_utc} (epoch={int(time.time())})",
            f"Current Chat: id={chat_id}, type={chat_type}, title={json.dumps(chat_title, ensure_ascii=False)}, message_id={chat_ctx.get('message_id') or 0}, reply_to_message_id={chat_ctx.get('reply_to_message_id') or 0} | Sender: {sender_name} ({sender_tag}, id={sender_id}, is_owner={is_owner})",
        ]
        if chat_ctx.get("latest_media_path"):
            media_name = Path(str(chat_ctx["latest_media_path"])).name
            ctx_parts.append(f"Active Media File (ready for multipart upload): {media_name}")
        if chat_ctx.get("pre_analyzed_image"):
            ctx_parts.append(f"Verified Image Analysis (Mirage): {json.dumps(chat_ctx['pre_analyzed_image'], ensure_ascii=False)}")
        if chat_ctx.get("pre_analyzed_audio"):
            aud = chat_ctx["pre_analyzed_audio"]
            transcript = str(aud.get("transcript") or "").strip() if isinstance(aud, dict) else ""
            if transcript:
                ctx_parts.append(
                    f"Verified Audio Transcript: {json.dumps(transcript, ensure_ascii=False)} "
                    "— IMPORTANT: This transcript IS the user's spoken question/request to you. "
                    "Answer or solve what they asked directly in natural language! "
                    "NEVER just repeat, quote, or describe the transcript unless explicitly asked to transcribe."
                )
            else:
                ctx_parts.append(f"Verified Audio Analysis: {json.dumps(aud, ensure_ascii=False)}")
        if "response_rules" in active_intents or "telegram_admin" in active_intents:
            ctx_parts.append(f"Wake Words: {', '.join(self.memory.get_wake_words())}")
            ctx_parts.append(f"Response Rules: {json.dumps(self.memory.get_access_summary(), ensure_ascii=False)}")
        if "automations" in active_intents:
            automations = self.memory.list_automation_rules(active_only=True)
            if automations:
                ctx_parts.append(f"Active Automations: {json.dumps(automations[:8], ensure_ascii=False)}")
        if "system_code" in active_intents:
            ctx_parts.append(f"Host: {env.get('os')} Python {env.get('python_version')} | Workspace: {env.get('workspace_dir')}")
        if "memory" in active_intents or "general" in active_intents:
            facts = self.memory.recall()
            if facts:
                ctx_parts.append(f"Facts: {json.dumps(facts, ensure_ascii=False)}")
        if "external_apis" in active_intents or "general" in active_intents:
            saved_apis = self.memory.list_custom_apis(limit=10)
            if saved_apis:
                api_items = "; ".join(f"{a['name']} [{a['use_case']}] -> {a['http_method']} {a['base_url']}" for a in saved_apis)
                ctx_parts.append(f"Saved APIs: {api_items}")

        learnings = self.memory.search_learnings_semantic(user_query, limit=3)
        if learnings:
            ctx_parts.append("Learned Lessons: " + "; ".join(f"[{l['category']}] {l['topic']}: {l['lesson']}" for l in learnings))

        is_isolated = bool(chat_ctx.get("is_trainer_bridge")) or bool(chat_ctx.get("latest_media_path"))
        if not is_isolated and isinstance(chat_id, int) and user_query.strip():
            past_mems = self.memory.search_chat_memories(chat_id, user_query, limit=2)
            if past_mems:
                ctx_parts.append("Past Context Summaries: " + " || ".join(past_mems))
        if not is_isolated and chat_type != "private" and isinstance(chat_id, int):
            obs = self.memory.get_recent_group_context(chat_id, limit=6)
            if obs:
                obs_lines = " | ".join(f"{o['sender']}: {o['content']}" for o in obs)
                ctx_parts.append(f"Recent Group Chatter (observed silently): {obs_lines}")

        owner_rules = self.memory.get_learnings_by_category("owner_instruction", limit=30)
        owner_block = ""
        if owner_rules:
            rule_lines = [f"- [{r['topic']}] {r['lesson']}" for r in owner_rules]
            owner_block = "<owner_instructions>\n" + "\n".join(rule_lines) + "\n</owner_instructions>\n"

        return f"{STATIC_CORE_PROMPT}\n{owner_block}{mod_block}<context>\n" + "\n".join(ctx_parts) + "\n</context>"

    def run_turn(
        self,
        chat_id: int,
        user_message: str,
        chat_type: str = "private",
        chat_ctx: dict[str, Any] | None = None,
    ) -> AgentResponse:
        self.toolbox.reset_turn_state()
        ctx = dict(chat_ctx or {})
        if ctx.get("latest_media_path"):
            media_str = str(ctx["latest_media_path"])
            self.toolbox.set_turn_media(media_str)
            media_ext = Path(media_str).suffix.lower()
            low_msg = user_message.lower()
            is_photo_set = any(
                w in low_msg
                for w in (
                    "setchatphoto", "setmyprofilephoto", "profile photo", "profile pic",
                    "group photo", "set photo", "change photo", "update photo",
                    "set this", "use this", "pfp", "dp", "avatar", "icon",
                )
            )
            if media_ext in {".jpg", ".jpeg", ".png", ".webp", ".bmp"} and not is_photo_set:
                try:
                    img_res = self.toolbox.understand_image(media_str)
                    if isinstance(img_res, dict):
                        clean_res = {k: v for k, v in img_res.items() if k != "path"}
                        ctx["pre_analyzed_image"] = clean_res
                except Exception:
                    pass
            elif media_ext in {".ogg", ".oga", ".mp3", ".wav", ".m4a", ".flac", ".aac", ".opus", ".webm"}:
                try:
                    aud_res = self.toolbox.understand_audio(media_str)
                    if isinstance(aud_res, dict):
                        clean_res = {k: v for k, v in aud_res.items() if k != "path"}
                        ctx["pre_analyzed_audio"] = clean_res
                except Exception:
                    pass
        ctx.setdefault("chat_id", chat_id)
        ctx.setdefault("chat_type", chat_type)
        if ctx.get("is_trainer_bridge"):
            history = []
        else:
            history = self.memory.get_history(chat_id, limit=self.config.max_history_turns)
            def _persist_user_and_compact() -> None:
                try:
                    self.memory.add_message(chat_id, "user", user_message)
                    self.memory.compact_chat_history(chat_id, keep_last=self.config.max_history_turns, trigger_at=12)
                except Exception:
                    pass
            self._bg_executor.submit(_persist_user_and_compact)

        messages: list[dict[str, Any]] = [
            {"role": "assistant" if m["role"] == "model" else m["role"], "content": m["content"]}
            for m in history
            if not (m["role"] in {"model", "assistant"} and "<tool_call" in str(m.get("content", "")))
        ]
        messages.append({"role": "user", "content": user_message})

        return self._execute_loop(chat_id=chat_id, messages=messages, chat_ctx=ctx)

    def resume_approved_command(self, token: str, approved: bool) -> AgentResponse:
        pending = self.pending_approvals.pop(token, None)
        if not pending:
            return AgentResponse(text="Approval request expired or not found.", attachments=[])

        self.toolbox.reset_turn_state()
        result = self._tool_map[pending["fn_name"]](**pending["fn_args"]) if approved else {
            "error": "Owner denied execution of this command."
        }
        messages = pending["messages"]
        messages.append(
            {
                "role": "tool",
                "tool_call_id": pending["call_id"],
                "name": pending["fn_name"],
                "content": result,
            }
        )
        return self._execute_loop(
            chat_id=pending["chat_id"],
            messages=messages,
            chat_ctx=pending["chat_ctx"],
        )

    def _sanitize_reply(self, text: str) -> str:
        if not text:
            return text
        cleaned = re.sub(r"<tool_call\b[^>]*>.*?</tool_call>", "", text, flags=re.DOTALL | re.IGNORECASE)
        cleaned = re.sub(r'<tool_call\b(?:"[^"]*"|\'[^\']*\'|[^>"\'])*/?>', "", cleaned, flags=re.DOTALL | re.IGNORECASE)
        cleaned = re.sub(r"<function=[^>]+>.*?(?:</function>|</tool_call>|$)", "", cleaned, flags=re.DOTALL | re.IGNORECASE)
        cleaned = re.sub(r"</?(?:tool_call|function)\b[^>]*>", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r'\{\s*"(?:tool_call|name)"\s*:.*\}', "", cleaned, flags=re.DOTALL)
        cleaned = re.sub(r"\b(?:photo|doc|voice|audio|video)_AQAD[A-Za-z0-9_-]+(?:\.[A-Za-z0-9]+)?\b", "that file", cleaned)
        cleaned = re.sub(r"/(?:opt/render/project/src(?:/workspace)?|app/workspace|tmp)/", "", cleaned)
        return cleaned.strip()

    def _looks_like_fake_tool_claim(self, text: str) -> bool:
        markers = (
            "discover_telegram_api",
            "telegram_api",
            "create_forum_topic",
            "tool_call",
            "setMyDescription",
            "setMyName",
            "setMyProfilePhoto",
            "removeMyProfilePhoto",
            "setChatDescription",
            "setChatTitle",
            "setChatPhoto",
            "set_response_rule",
            "create_automation",
            "save_api",
            "call_api",
            "run_python",
            "run_shell",
        )
        low = text.lower()
        nudge_echoes = (
            "you must call a tool",
            "didn't send any tool call",
            "did not send any tool call",
            "don't see any request to call a tool",
            "provide the tool name",
            "you should call ",
            "you've made a call to",
            "made a call to the",
        )
        return any(m in text for m in markers) or any(ne in low for ne in nudge_echoes)

    def _format_telegram_result(self, method: str, result: dict[str, Any]) -> str:
        if result.get("ok") is True:
            ml = method.lower()
            if ml == "setmyname" and "verified_name" in result:
                return f'Done. Bot name is now "{result["verified_name"]}".'
            friendly = {
                "setmydescription": "Done. Updated my bot description.",
                "setmyshortdescription": "Done. Updated my short description.",
                "setmyprofilephoto": "Done. Updated my profile photo.",
                "setchatdescription": "Done. Updated the group description.",
                "setchattitle": "Done. Updated the group title.",
                "setchatphoto": "Done. Updated the group photo.",
                "deletechatphoto": "Done. Removed the group photo.",
                "pinchatmessage": "Done. Pinned the message.",
                "unpinchatmessage": "Done. Unpinned the message.",
                "unpinallchatmessages": "Done. Unpinned all messages.",
                "removemyprofilephoto": "Done. Removed my profile photo.",
                "setmycommands": "Done. Updated my command list.",
                "deletemycommands": "Done. Cleared my command list.",
            }
            return friendly.get(ml, f"Done ({method}).")
        desc = result.get("description") or "Telegram API error"
        return f"Failed ({method}): {desc}"

    def _record_success_learning(
        self,
        chat_id: int,
        chat_type: str,
        call_name: str,
        call_args: dict[str, Any],
        tg_method: str | None,
        prior_failed: tuple[str, str] | None,
        is_correction_turn: bool,
    ) -> None:
        if prior_failed is not None:
            old_tool, old_detail = prior_failed
            self.memory.save_learning(
                topic=f"fix_{old_detail}_{chat_type}",
                lesson=f"Use {call_name}({tg_method or ''}) with {list(call_args.keys())} instead of {old_tool}({old_detail})",
                category="fix",
            )

        prev_turn = self._last_action_by_chat.get(chat_id)
        if prev_turn and is_correction_turn:
            prev_tool, prev_detail, prev_failed = prev_turn
            new_detail = tg_method or call_name
            if prev_failed or prev_detail != new_detail:
                param_keys = list((call_args.get("params") or {}).keys()) if tg_method else list(call_args.keys())
                self.memory.save_learning(
                    topic=f"corrected_{chat_type}_{new_detail}",
                    lesson=(
                        f"In {chat_type}, use {call_name}({new_detail}, params={param_keys}) "
                        f"instead of {prev_tool}({prev_detail})"
                    ),
                    category="fix",
                )

        if tg_method and tg_method.lower() not in {"getme", "getupdates", "getchat", "getfile"}:
            param_keys = list((call_args.get("params") or {}).keys())
            self.memory.save_learning(
                topic=f"tg_{chat_type}_{tg_method}",
                lesson=f"In {chat_type}, `{tg_method}` works with params keys {param_keys}",
                category="workflow",
            )

    def _execute_loop(
        self,
        chat_id: int,
        messages: list[dict[str, Any]],
        chat_ctx: dict[str, Any],
    ) -> AgentResponse:
        chat_type = str(chat_ctx.get("chat_type", "private"))
        self.toolbox.set_turn_context(
            chat_id=chat_id,
            is_owner=bool(chat_ctx.get("is_owner", True)),
            message_id=int(chat_ctx.get("message_id") or 0),
            reply_to_message_id=int(chat_ctx.get("reply_to_message_id") or 0),
        )
        provider = self._get_active_provider()
        user_query = str(messages[-1].get("content", "")) if messages else ""
        intents = classify_intents(user_query)
        active_tools = select_tools_for_intents(intents, TOOL_SCHEMAS)
        system_prompt = self._build_system_prompt(chat_ctx, provider, intents=intents, user_query=user_query)
        turn_trace: list[dict[str, Any]] = []
        nudge_count = 0
        seen_calls: set[tuple[str, str]] = set()
        prior_failed_call: tuple[str, str] | None = None
        user_msg_low = str(messages[-1].get("content", "")).lower() if messages else ""
        looks_like_action = any(
            w in user_msg_low
            for w in (
                "set ", "setting", "change ", "update ", "run ", "exec", "create ",
                "delete ", "pin ", "check ", "get ", "fetch ", "send ", "add ",
                "switch ", "search", "use ", "try ", "fix ", "make ", "edit ",
                "save ", "remember ", "find ", "show ", "analyze ", "describe ",
                "read ", "call ", "download ", "list ", "remove ", "do it", "try", "reset", "bold",
                "respond", "reply", "don't reply", "dont reply", "only reply", "every message", "without your name", "without my name", "groups", "privately",
                "accept", "remind", "notify", "promote", "admin", "watch", "schedule", "wake", "mute", "allow",
            )
        )
        is_correction_turn = any(
            w in user_msg_low
            for w in ("wrong", "didn't", "didnt", "proper method", "instead", "try again", "not ", "use set", "bruh", "fix")
        )
        is_multi_request = (" and " in user_msg_low) or ("," in user_msg_low)

        poison_markers = (
            "ai writer",
            "prompt-injection",
            "prompt injection",
            "jailbreak",
            "injected instructions",
            'not "daz"',
            "not 'daz'",
            "empty directory listing",
        )
        poison_retried = False

        for _ in range(self.config.max_agent_steps):
            llm_resp = self.llm.generate(
                provider=provider,
                system_prompt=system_prompt,
                messages=messages,
                tool_schemas=active_tools,
            )

            if not llm_resp.tool_calls:
                raw_txt = (llm_resp.text or "").strip()
                if raw_txt.lower() in {"none", "null", "undefined"}:
                    raw_txt = ""
                if raw_txt and any(pm in raw_txt.lower() for pm in poison_markers) and not poison_retried:
                    poison_retried = True
                    # Retry once with only the latest user message (drop any poisoned history)
                    latest_user = next((m for m in reversed(messages) if m.get("role") == "user"), None)
                    if latest_user is not None:
                        messages = [latest_user]
                        continue

                if raw_txt and any(pm in raw_txt.lower() for pm in poison_markers):
                    raw_txt = "Hey! What would you like me to do?"

                final_text = raw_txt or "Done."
                last_result = turn_trace[-1].get("result") if turn_trace else None
                last_failed = isinstance(last_result, dict) and (
                    last_result.get("ok") is not True and (last_result.get("ok") is False or bool(last_result.get("error")))
                )
                claims_success = any(
                    w in final_text.lower()
                    for w in (
                        "success", "done", "updated", "has been set", "was set",
                        "already set", "already updated", "already done", "already saved",
                        "new name", "changed", "i set ", "i've set ", "saved",
                        "i've saved", "i saved", "found a", "i've found", "i found",
                        "sent", "i've sent", "i sent", "pinned", "deleted", "removed",
                        "created", "i created", "you've created", "you created", "added", "executed", "completed", "finished",
                        "got it", "understood", "is now", "now just", "i'll ", "i will ", "let me ", "won't reply", "will only reply", "from now on",
                    )
                )
                last_succeeded = bool(turn_trace) and not last_failed
                no_tool_fake_claim = (not turn_trace) and claims_success and looks_like_action
                if not last_succeeded and nudge_count < 1 and (
                    self._looks_like_fake_tool_claim(final_text) or (last_failed and claims_success) or no_tool_fake_claim
                ):
                    nudge_count += 1
                    if not active_tools:
                        active_tools = select_tools_for_intents({"general", "response_rules"}, TOOL_SCHEMAS)
                    messages.append({"role": "assistant", "content": final_text})
                    if last_failed:
                        err_msg = json.dumps(last_result, ensure_ascii=False)
                        messages.append({
                            "role": "user",
                            "content": (
                                f"The previous action failed with: {err_msg}. "
                                'Please retry with corrected parameters using JSON: {"tool_call":{"name":"...","arguments":{...}}}.'
                            ),
                        })
                    else:
                        messages.append({
                            "role": "system",
                            "content": (
                                "INTERNAL INSTRUCTION: Do NOT reply to this note and do NOT tell the user to call a tool. "
                                "Execute the required tool call right now to fulfill the user's latest request. "
                                'If using JSON, output ONLY: {"tool_call":{"name":"<tool_name>","arguments":{...}}}'
                            ),
                        })
                    continue

                if last_failed and (not final_text or claims_success):
                    if isinstance(last_result, dict) and last_result.get("permission_issue"):
                        final_text = "I don't have the required Telegram admin permission for that action—please grant me the needed right and try again."
                    else:
                        final_text = "I ran into an issue completing that action—please check my permissions or inputs and try again."
                elif no_tool_fake_claim or (not turn_trace and self._looks_like_fake_tool_claim(final_text)):
                    final_text = "I couldn't run that action yet—please reply directly to the photo or message you want me to use and try again."

                final_text = self._sanitize_reply(final_text) or "Done."
                turn_trace.append({"final_text": final_text[:500]})
                self.last_trace = turn_trace
                if not chat_ctx.get("is_trainer_bridge"):
                    self._bg_executor.submit(self.memory.add_message, chat_id, "assistant", final_text)
                return AgentResponse(
                    text=final_text,
                    attachments=list(self.toolbox.pending_files),
                    restart_requested=self.toolbox.restart_requested,
                )

            messages.append(
                {
                    "role": "assistant",
                    "content": llm_resp.text,
                    "tool_calls": llm_resp.tool_calls,
                    "raw_gemini_content": llm_resp.raw_assistant_message,
                }
            )

            nudge_count = 0
            duplicate_detected = False
            step_outcomes: list[tuple[str, str | None, Any, bool]] = []
            for call in llm_resp.tool_calls:
                sig = (call.name, json.dumps(call.arguments, sort_keys=True, ensure_ascii=False))
                if sig in seen_calls:
                    duplicate_detected = True
                    break
                seen_calls.add(sig)
                if (
                    call.name == "run_shell"
                    and self.config.confirm_dangerous
                    and is_dangerous_command(call.arguments.get("command", ""))
                ):
                    token = uuid.uuid4().hex[:12]
                    self.pending_approvals[token] = {
                        "chat_id": chat_id,
                        "chat_ctx": chat_ctx,
                        "messages": messages,
                        "fn_name": call.name,
                        "fn_args": call.arguments,
                        "call_id": call.id,
                    }
                    return AgentResponse(
                        text=f"⚠️ Confirmation required before running:\n`{call.arguments.get('command', '')}`",
                        attachments=list(self.toolbox.pending_files),
                        pending_confirmation={"token": token, "command": call.arguments.get("command", "")},
                    )

                admin_only_tools = {
                    "run_shell", "run_python", "write_file", "add_ai_provider",
                    "switch_ai_provider", "remove_ai_provider", "save_api", "delete_api",
                    "manage_wake_words", "set_response_rule", "create_automation",
                    "delete_automation", "schedule_reminder", "cancel_reminder", "telegram_api",
                }
                fn = self._tool_map.get(call.name)
                tg_method: str | None = None
                if not chat_ctx.get("is_owner", True) and (
                    call.name in admin_only_tools
                    or call.name.startswith(("setMy", "setChat", "pin", "unpin", "ban", "unban", "delete", "promote"))
                ):
                    result = {"error": "Only the bot owner can run administrative or system tools."}
                elif fn:
                    if call.name == "set_response_rule":
                        if str(call.arguments.get("scope", "")).strip().lower() == "chat" and not call.arguments.get("chat_id"):
                            call.arguments["chat_id"] = chat_id
                        if (
                            call.arguments.get("always_reply") is None
                            and any(p in user_msg_low for p in ("every message", "every messages", "all messages", "always reply", "always respond"))
                            and not any(s in user_msg_low for s in ("stop ", "don't ", "dont ", "no longer", "only when"))
                        ):
                            call.arguments["always_reply"] = True
                    try:
                        result: Any = fn(**call.arguments)
                    except TypeError as exc:
                        result = {
                            "error": f"Invalid arguments for {call.name}: {exc}. Check the tool schema. For any Telegram Bot or Group setting, use telegram_api(method, params) instead."
                        }
                    except Exception as exc:
                        result = {"error": str(exc)}
                    if call.name == "telegram_api":
                        tg_method = str(call.arguments.get("method", "")).strip()
                elif (
                    call.name.startswith(("setMy", "getMy", "setChat", "getChat", "send", "pin", "unpin", "ban", "unban", "delete", "editMessage", "createForum", "editForum", "closeForum", "reopenForum"))
                    or self.toolbox.tg_layer2.registry.get(call.name) is not None
                ):
                    tg_method = call.name
                    result = self.toolbox.telegram_api(method=call.name, params=call.arguments)
                else:
                    result = {"error": f"Unknown tool: {call.name}"}

                turn_trace.append({"tool": call.name, "args": call.arguments, "result": result})

                call_failed = isinstance(result, dict) and (
                    result.get("ok") is False or bool(result.get("error"))
                )
                step_outcomes.append((call.name, tg_method, result, call_failed))
                self._last_action_by_chat[chat_id] = (call.name, str(tg_method or call.name), call_failed)
                if call_failed:
                    prior_failed_call = (call.name, str(tg_method or call.name))
                else:
                    self._bg_executor.submit(
                        self._record_success_learning,
                        chat_id=chat_id,
                        chat_type=chat_type,
                        call_name=call.name,
                        call_args=dict(call.arguments),
                        tg_method=tg_method,
                        prior_failed=prior_failed_call,
                        is_correction_turn=is_correction_turn,
                    )
                    prior_failed_call = None



                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.id,
                        "name": call.name,
                        "content": result,
                    }
                )
                if call.name in {"add_ai_provider", "switch_ai_provider", "save_api", "delete_api"}:
                    provider = self._get_active_provider()
                    system_prompt = self._build_system_prompt(chat_ctx, provider, intents=intents, user_query=user_query)

            if duplicate_detected:
                break

            # Fast path: one simple, successful Telegram setting change -> answer instantly
            # instead of paying for another full LLM round-trip just to say "Done".
            if (
                self.config.fast_tg_reply
                and not is_multi_request
                and not chat_ctx.get("is_trainer_bridge")
                and len(step_outcomes) == 1
            ):
                f_name, f_method, f_result, f_failed = step_outcomes[0]
                # Prefer the canonical method name Layer 2 resolved (handles aliases like setBotName).
                f_canon = str((f_result or {}).get("method") or f_method or "").strip() if isinstance(f_result, dict) else ""
                if (
                    f_name == "telegram_api"
                    and f_canon
                    and f_canon.lower() in FAST_REPLY_TG_METHODS
                    and not f_failed
                    and isinstance(f_result, dict)
                    and f_result.get("ok") is True
                    and not f_result.get("deduplicated")
                ):
                    fast_text = self._format_telegram_result(f_canon, f_result)
                    turn_trace.append({"final_text": fast_text, "fast_path": True})
                    self.last_trace = turn_trace
                    self._bg_executor.submit(self.memory.add_message, chat_id, "assistant", fast_text)
                    return AgentResponse(
                        text=fast_text,
                        attachments=list(self.toolbox.pending_files),
                        restart_requested=self.toolbox.restart_requested,
                    )

        # Final tool-less synthesis pass so we never dump "Reached max workflow steps" when we can answer directly
        try:
            synth_messages = list(messages) + [
                {
                    "role": "user",
                    "content": "Do not call any more tools. Give a concise, direct final answer to the user based on what you already know or observed above.",
                }
            ]
            synth_resp = self.llm.generate(
                provider=provider,
                system_prompt=system_prompt,
                messages=synth_messages,
                tool_schemas=[],
            )
            synth_text = self._sanitize_reply((synth_resp.text or "").strip())
            if synth_text:
                turn_trace.append({"final_text": synth_text[:500], "synthesized": True})
                self.last_trace = turn_trace
                self._bg_executor.submit(self.memory.add_message, chat_id, "assistant", synth_text)
                return AgentResponse(
                    text=synth_text,
                    attachments=list(self.toolbox.pending_files),
                    restart_requested=self.toolbox.restart_requested,
                )
        except Exception:
            pass

        fallback = "I couldn't finish all steps for that—could you rephrase or narrow down what you need?"
        self.last_trace = turn_trace
        self._bg_executor.submit(self.memory.add_message, chat_id, "assistant", fallback)
        return AgentResponse(
            text=fallback,
            attachments=list(self.toolbox.pending_files),
            restart_requested=self.toolbox.restart_requested,
        )
