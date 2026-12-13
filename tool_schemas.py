from typing import Any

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
        "name": "save_telegram_method",
        "description": "Save a new Telegram Bot API method or command alias in Layer 2 so it executes instantly without lookup.",
        "parameters": {
            "type": "object",
            "properties": {
                "method": {"type": "string", "description": "Telegram Bot API method name or alias"},
                "required_params": {"type": "array", "items": {"type": "string"}, "description": "Required parameter names"},
                "optional_params": {"type": "array", "items": {"type": "string"}, "description": "Optional parameter names"},
                "description": {"type": "string", "description": "Short method description"},
                "requires_owner": {"type": "boolean", "description": "Whether only the bot owner can run it"},
                "alias_for": {"type": "string", "description": "Optional existing Telegram method name this aliases"},
            },
            "required": ["method"],
        },
    },
    {
        "name": "export_telegram_methods",
        "description": "Create and send a file listing all registered Telegram Bot API methods (hardcoded, discovered, and custom).",
        "parameters": {
            "type": "object",
            "properties": {
                "filename": {"type": "string", "description": "Output filename (default 'telegram_methods_catalog.md')"},
            },
        },
    },
    {
        "name": "telegram_api",
        "description": "Layer 2 deterministic executor for ANY Telegram Bot API method (the full official list is loaded automatically, including brand-new methods). Pass the exact method name and a JSON params object; nested objects/arrays (reply_markup, permissions, reaction, media, stickers...) are sent as real JSON. Local workspace file paths in params are automatically uploaded as multipart files. Identical repeated calls within a few seconds are treated as accidental duplicates: to intentionally repeat an action (e.g. send the same dice twice) give each call a different request_id. If unsure about a method's parameters, call discover_telegram_api(method_name) first: it returns the official documentation.",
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
        "description": "Create an autonomous event-driven rule: auto-accept join requests, welcome new members, send messages on triggers, notify owner, auto-promote to admin, or run any future Telegram Bot API action.",
        "parameters": {
            "type": "object",
            "properties": {
                "trigger_type": {"type": "string", "description": "'join_request', 'message', or 'member_join'"},
                "action_type": {"type": "string", "description": "'approve_join_request', 'notify_owner', 'promote_admin', 'welcome_member', 'send_message', or 'telegram_action'"},
                "chat_id": {"type": "integer", "description": "Target group chat_id (defaults to current chat if 0)"},
                "target_user_id": {"type": "integer", "description": "Specific user ID (0 for anyone)"},
                "target_username": {"type": "string", "description": "Optional target username without @"},
                "target_name": {"type": "string", "description": "Optional target display name"},
                "keyword_filter": {"type": "string", "description": "Optional text/keyword filter for 'message' trigger"},
                "one_shot": {"type": "boolean", "description": "True if rule should fire only once then deactivate"},
                "notify_owner": {"type": "boolean", "description": "Whether to DM the owner when the rule fires (default true)"},
                "full_admin": {"type": "boolean", "description": "For promote_admin: grant all admin rights"},
                "admin_rights": {"type": "object", "description": "For promote_admin: specific Telegram ChatAdministratorRights booleans"},
                "message_text": {"type": "string", "description": "For welcome_member/send_message: text to send (supports {name}, {username}, {chat})"},
                "telegram_method": {"type": "string", "description": "For telegram_action: any Telegram Bot API method name to run when triggered"},
                "telegram_params": {"type": "object", "description": "For telegram_action: parameters dict (supports {chat_id}, {user_id}, {message_id}, {name}, {username})"},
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
        "description": "Schedule a future message, reminder, or any Telegram Bot API action to execute after delay_seconds or at an ISO-8601 timestamp.",
        "parameters": {
            "type": "object",
            "properties": {
                "message": {"type": "string", "description": "Reminder/message text to send (or label when telegram_method is set)"},
                "delay_seconds": {"type": "integer", "description": "Delay in seconds (e.g. 60 for 1 min, 3600 for 1 hr)"},
                "run_at_iso": {"type": "string", "description": "ISO-8601 timestamp (e.g. '2026-12-10T18:30:00+00:00')"},
                "target_chat_id": {"type": "integer", "description": "Target chat ID (defaults to current chat or owner DM if 0)"},
                "repeat_seconds": {"type": "integer", "description": "Optional repeat interval in seconds (0 = one-time)"},
                "telegram_method": {"type": "string", "description": "Optional Telegram Bot API method to execute at that future time"},
                "telegram_params": {"type": "object", "description": "Optional parameters dict for telegram_method"},
            },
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
