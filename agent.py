import json
import uuid
from dataclasses import dataclass
from typing import Any

from config import Config
from llm_client import UnifiedLLMClient, is_query_get_url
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
        "name": "telegram_api",
        "description": "Dynamically call ANY Telegram Bot API method (e.g. setMyDescription, setMyShortDescription, setMyName, setMyCommands, getMe, pinChatMessage). Use web_fetch on https://core.telegram.org/bots/api if you need to discover a method or its parameters.",
        "parameters": {
            "type": "object",
            "properties": {
                "method": {"type": "string", "description": "Telegram Bot API method name (e.g. 'setMyDescription')"},
                "params": {"type": "object", "description": "JSON parameters for the method"},
            },
            "required": ["method"],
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
        "description": "Send a file from the workspace to the user in Telegram.",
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
        "name": "list_own_code",
        "description": "List Daz's own source code files.",
        "parameters": {"type": "object", "properties": {}},
    },
    {
        "name": "read_own_code",
        "description": "Read one of Daz's own source code files before editing.",
        "parameters": {
            "type": "object",
            "properties": {"filename": {"type": "string", "description": "Filename (e.g. 'bot.py', 'tools.py')"}},
            "required": ["filename"],
        },
    },
    {
        "name": "edit_own_code",
        "description": "Safely edit one of Daz's own source files with automatic .bak backup and syntax verification.",
        "parameters": {
            "type": "object",
            "properties": {
                "filename": {"type": "string", "description": "Filename to update"},
                "new_content": {"type": "string", "description": "Complete updated file content"},
            },
            "required": ["filename", "new_content"],
        },
    },
    {
        "name": "rollback_own_code",
        "description": "Restore Daz's source file from its .bak backup.",
        "parameters": {
            "type": "object",
            "properties": {"filename": {"type": "string", "description": "Filename to restore"}},
            "required": ["filename"],
        },
    },
    {
        "name": "restart_self",
        "description": "Restart Daz cleanly after editing his own code so changes take effect immediately.",
        "parameters": {"type": "object", "properties": {}},
    },
]


class DazAgent:
    """Autonomous Telegram AI Agent named Daz."""

    def __init__(self, config: Config, memory: MemoryStore) -> None:
        self.config = config
        self.memory = memory
        self.llm = UnifiedLLMClient()
        self.toolbox = AgentToolbox(config, memory)
        self.pending_approvals: dict[str, dict[str, Any]] = {}
        self.last_trace: list[dict[str, Any]] = []
        self._seed_default_provider()

        self._tool_map = {
            "inspect_environment": self.toolbox.inspect_environment,
            "telegram_api": self.toolbox.telegram_api,
            "run_shell": self.toolbox.run_shell,
            "run_python": self.toolbox.run_python,
            "read_file": self.toolbox.read_file,
            "write_file": self.toolbox.write_file,
            "list_directory": self.toolbox.list_directory,
            "web_fetch": self.toolbox.web_fetch,
            "send_file_to_chat": self.toolbox.send_file_to_chat,
            "remember_fact": self.toolbox.remember_fact,
            "recall_facts": self.toolbox.recall_facts,
            "add_ai_provider": self.toolbox.add_ai_provider,
            "list_ai_providers": self.toolbox.list_ai_providers,
            "switch_ai_provider": self.toolbox.switch_ai_provider,
            "remove_ai_provider": self.toolbox.remove_ai_provider,
            "list_own_code": self.toolbox.list_own_code,
            "read_own_code": self.toolbox.read_own_code,
            "edit_own_code": self.toolbox.edit_own_code,
            "rollback_own_code": self.toolbox.rollback_own_code,
            "restart_self": self.toolbox.restart_self,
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

    def _build_system_prompt(self, chat_type: str, active_provider: dict[str, Any]) -> str:
        env = get_environment_profile(self.config.workspace_dir, self.config.base_dir)
        facts = self.memory.recall()
        providers = self.memory.list_providers()
        facts_block = json.dumps(facts, ensure_ascii=False, indent=2) if facts else "{}"
        providers_block = json.dumps(providers, ensure_ascii=False, indent=2) if providers else "[]"
        return (
            "You are Daz, an intelligent, autonomous personal AI agent running on Telegram.\n"
            "You obey your authorized owner faithfully, adapt to your host environment, execute full natural-language workflows, "
            "manage custom AI APIs (both keyless and key-based), dynamically call any Telegram Bot API method via `telegram_api`, "
            "and can safely inspect, edit, and fix your own source code.\n\n"
            f"Current Chat Type: {chat_type}\n"
            f"Active AI Provider: {active_provider.get('name')} ({active_provider.get('provider_type')}, model={active_provider.get('model')})\n"
            f"All Saved AI Providers:\n{providers_block}\n\n"
            f"Host Environment:\n{json.dumps(env, indent=2)}\n\n"
            f"Remembered Facts:\n{facts_block}\n\n"
            "Operating Rules:\n"
            "1. Plan and execute multi-step workflows in plain English using your tools. Never fake or pretend you ran a tool—only report success after a real tool call returns success.\n"
            "2. For any Telegram bot action (setting description, bio, name, commands, pinning, etc.), call `telegram_api(method=..., params=...)`. If unsure of a method name, use `web_fetch` on https://core.telegram.org/bots/api.\n"
            "3. If the owner sends an AI API URL (with or without a key/model) and asks to add or switch to it, call `add_ai_provider` immediately.\n"
            "4. When asked to add features to yourself or fix a bug in your own code, use `list_own_code` -> `read_own_code` -> `edit_own_code` -> `restart_self`.\n"
            "5. Keep Telegram responses clear, concise, and grounded in actual tool outputs."
        )

    def run_turn(self, chat_id: int, user_message: str, chat_type: str = "private") -> AgentResponse:
        self.toolbox.reset_turn_state()
        self.last_trace = []
        history = self.memory.get_history(chat_id, limit=self.config.max_history_turns)
        self.memory.add_message(chat_id, "user", user_message)

        messages: list[dict[str, Any]] = [
            {"role": "assistant" if m["role"] == "model" else m["role"], "content": m["content"]}
            for m in history
        ]
        messages.append({"role": "user", "content": user_message})

        return self._execute_loop(chat_id=chat_id, messages=messages, chat_type=chat_type)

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
            chat_type=pending["chat_type"],
        )

    def _looks_like_fake_tool_claim(self, text: str) -> bool:
        markers = (
            "telegram_api",
            "setMyDescription",
            "setMyName",
            "edit_own_code",
            "read_own_code",
            "list_own_code",
            "run_python",
            "run_shell",
        )
        return any(m in text for m in markers)

    def _execute_loop(
        self,
        chat_id: int,
        messages: list[dict[str, Any]],
        chat_type: str,
    ) -> AgentResponse:
        provider = self._get_active_provider()
        system_prompt = self._build_system_prompt(chat_type, provider)
        nudge_count = 0

        for _ in range(self.config.max_agent_steps):
            llm_resp = self.llm.generate(
                provider=provider,
                system_prompt=system_prompt,
                messages=messages,
                tool_schemas=TOOL_SCHEMAS,
            )

            if not llm_resp.tool_calls:
                final_text = llm_resp.text or "Done."
                is_qget = provider.get("provider_type") == "query_get" or is_query_get_url(provider.get("base_url", ""))
                last_result = self.last_trace[-1].get("result") if self.last_trace else None
                last_failed = isinstance(last_result, dict) and (
                    last_result.get("ok") is False or bool(last_result.get("error"))
                )
                claims_success = any(w in final_text.lower() for w in ("success", "done", "updated", "has been set", "new name"))
                if is_qget and nudge_count < 2 and (
                    self._looks_like_fake_tool_claim(final_text) or (last_failed and claims_success)
                ):
                    nudge_count += 1
                    messages.append({"role": "assistant", "content": final_text})
                    if last_failed:
                        err_msg = json.dumps(last_result, ensure_ascii=False)
                        messages.append({
                            "role": "user",
                            "content": (
                                f"STOP. Your previous tool call FAILED with: {err_msg}. "
                                "Do NOT say Success! Output ONLY raw JSON to retry with corrected parameters "
                                '(e.g. {"tool_call":{"name":"telegram_api","arguments":{"method":"setMyName","params":{"name":"Daz ai"}}}}) '
                                "or call web_fetch on https://core.telegram.org/bots/api if unsure."
                            ),
                        })
                    else:
                        messages.append({
                            "role": "user",
                            "content": 'STOP. You talked about a tool in plain text instead of calling it. Output ONLY raw JSON like {"tool_call":{"name":"telegram_api","arguments":{"method":"setMyName","params":{"name":"DazAi"}}}} and nothing else.',
                        })
                    continue

                if last_failed and claims_success:
                    final_text = f"⚠️ Tool call failed: {json.dumps(last_result, ensure_ascii=False)}\n\n(The AI model tried to report success without retrying a valid tool call.)"

                self.last_trace.append({"final_text": final_text[:500]})
                self.memory.add_message(chat_id, "assistant", final_text)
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
            for call in llm_resp.tool_calls:
                if (
                    call.name == "run_shell"
                    and self.config.confirm_dangerous
                    and is_dangerous_command(call.arguments.get("command", ""))
                ):
                    token = uuid.uuid4().hex[:12]
                    self.pending_approvals[token] = {
                        "chat_id": chat_id,
                        "chat_type": chat_type,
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

                fn = self._tool_map.get(call.name)
                if fn:
                    try:
                        result: Any = fn(**call.arguments)
                    except Exception as exc:
                        result = {"error": str(exc)}
                elif call.name.startswith(("setMy", "getMy", "send", "getChat", "pin", "unpin", "ban", "unban", "delete", "editMessage")):
                    result = self.toolbox.telegram_api(method=call.name, params=call.arguments)
                else:
                    result = {"error": f"Unknown tool: {call.name}"}

                self.last_trace.append({"tool": call.name, "args": call.arguments, "result": result})

                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.id,
                        "name": call.name,
                        "content": result,
                    }
                )
                if call.name in {"add_ai_provider", "switch_ai_provider"}:
                    provider = self._get_active_provider()
                    system_prompt = self._build_system_prompt(chat_type, provider)

        fallback = "Reached max workflow steps. Tell me to continue if you want me to keep going."
        self.memory.add_message(chat_id, "assistant", fallback)
        return AgentResponse(
            text=fallback,
            attachments=list(self.toolbox.pending_files),
            restart_requested=self.toolbox.restart_requested,
        )
