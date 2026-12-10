import json
import uuid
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
        "name": "telegram_api",
        "description": "Dynamically call ANY Telegram Bot API method (e.g. setMyDescription, setMyName, setMyProfilePhoto, setChatDescription, setChatTitle, sendPhoto, getMe, pinChatMessage). Local workspace file paths in params are automatically uploaded as multipart files.",
        "parameters": {
            "type": "object",
            "properties": {
                "method": {"type": "string", "description": "Telegram Bot API method name"},
                "params": {"type": "object", "description": "JSON parameters for the method"},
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
        "description": "Save a reusable lesson, owner preference, or working API/tool pattern so you gradually improve and apply it in future sessions.",
        "parameters": {
            "type": "object",
            "properties": {
                "topic": {"type": "string", "description": "Short unique topic slug"},
                "lesson": {"type": "string", "description": "What you learned to do or avoid next time"},
                "category": {"type": "string", "description": "Category: 'preference', 'workflow', or 'fix'"},
            },
            "required": ["topic", "lesson"],
        },
    },
    {
        "name": "recall_learnings",
        "description": "Search or list previously learned lessons and owner preferences.",
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string", "description": "Optional search keyword"}},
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
        self._last_action_by_chat: dict[int, tuple[str, str, bool]] = {}
        self._env_profile = get_environment_profile(self.config.workspace_dir, self.config.base_dir)
        self._seed_default_provider()

        self._tool_map = {
            "inspect_environment": self.toolbox.inspect_environment,
            "telegram_api": self.toolbox.telegram_api,
            "fetch_image": self.toolbox.fetch_image,
            "understand_image": self.toolbox.understand_image,
            "run_shell": self.toolbox.run_shell,
            "run_python": self.toolbox.run_python,
            "read_file": self.toolbox.read_file,
            "write_file": self.toolbox.write_file,
            "list_directory": self.toolbox.list_directory,
            "web_fetch": self.toolbox.web_fetch,
            "send_file_to_chat": self.toolbox.send_file_to_chat,
            "remember_fact": self.toolbox.remember_fact,
            "recall_facts": self.toolbox.recall_facts,
            "learn_lesson": self.toolbox.learn_lesson,
            "recall_learnings": self.toolbox.recall_learnings,
            "add_ai_provider": self.toolbox.add_ai_provider,
            "list_ai_providers": self.toolbox.list_ai_providers,
            "switch_ai_provider": self.toolbox.switch_ai_provider,
            "remove_ai_provider": self.toolbox.remove_ai_provider,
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
    ) -> str:
        env = self._env_profile
        facts = self.memory.recall()
        learnings = self.memory.get_learnings(limit=15)
        facts_line = f"Facts: {json.dumps(facts, ensure_ascii=False)}\n" if facts else ""
        learnings_line = ""
        if learnings:
            formatted = "; ".join(f"[{l['category']}] {l['topic']}: {l['lesson']}" for l in learnings)
            learnings_line = f"Learned Lessons (apply these!): {formatted}\n"

        chat_id = chat_ctx.get("chat_id")
        chat_type = chat_ctx.get("chat_type", "private")
        chat_title = chat_ctx.get("chat_title") or "Direct Message"
        sender_name = chat_ctx.get("sender_name") or "Owner"
        sender_username = chat_ctx.get("sender_username") or ""
        sender_id = chat_ctx.get("sender_id")
        sender_tag = f"@{sender_username}" if sender_username else f"id={sender_id}"

        return (
            "You are Daz, an autonomous Telegram AI agent for your authorized owner.\n"
            f"Current Chat: id={chat_id}, type={chat_type}, title={json.dumps(chat_title, ensure_ascii=False)} | "
            f"Sender: {sender_name} ({sender_tag}, id={sender_id})\n"
            f"AI: {active_provider.get('name')} ({active_provider.get('model')}) | "
            f"Host: {env.get('os')} Python {env.get('python_version')} | Workspace: {env.get('workspace_dir')}\n"
            f"{facts_line}"
            f"{learnings_line}"
            "Rules:\n"
            "1. Execute actions with tools immediately—never claim you ran a tool or changed anything unless a tool call returned success.\n"
            f"2. Telegram Bot API: call `telegram_api(method=..., params=...)`. For bot profile actions use `setMyName`/`setMyDescription`/`setMyProfilePhoto`. For actions in THIS chat/group (e.g. `setChatDescription`, `setChatTitle`, `pinChatMessage`, `sendMessage`), ALWAYS use `chat_id={chat_id}`.\n"
            "3. Images: ONLY call `understand_image(path=...)` when the user explicitly asks to describe, analyze, inspect, or read text in an image. NEVER call `understand_image` when the user asks to use/set/send/save an image, and NEVER use `run_python` to inspect image bytes. Use `fetch_image(url=...)` to download direct image URLs.\n"
            "4. Learn gradually: whenever the owner corrects you or you succeed after a wrong attempt, call `learn_lesson(topic=..., lesson=..., category=...)`.\n"
            "5. Keep replies concise and grounded in real tool outputs."
        )

    def run_turn(
        self,
        chat_id: int,
        user_message: str,
        chat_type: str = "private",
        chat_ctx: dict[str, Any] | None = None,
    ) -> AgentResponse:
        self.toolbox.reset_turn_state()
        ctx = dict(chat_ctx or {})
        ctx.setdefault("chat_id", chat_id)
        ctx.setdefault("chat_type", chat_type)
        history = self.memory.get_history(chat_id, limit=self.config.max_history_turns)
        self.memory.add_message(chat_id, "user", user_message)

        messages: list[dict[str, Any]] = [
            {"role": "assistant" if m["role"] == "model" else m["role"], "content": m["content"]}
            for m in history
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

    def _looks_like_fake_tool_claim(self, text: str) -> bool:
        markers = (
            "telegram_api",
            "setMyDescription",
            "setMyName",
            "setChatDescription",
            "run_python",
            "run_shell",
        )
        return any(m in text for m in markers)

    def _format_telegram_result(self, method: str, result: dict[str, Any]) -> str:
        if result.get("ok") is True:
            if method.lower() == "setmyname" and "verified_name" in result:
                return f"Done. Verified via getMe: bot name is now \"{result['verified_name']}\"."
            return f"Done. Telegram `{method}` ok=True: {json.dumps(result.get('telegram_response', result), ensure_ascii=False)}"
        desc = result.get("description") or json.dumps(result, ensure_ascii=False)
        return f"Failed. Telegram `{method}` error: {desc}"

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
        # 1. If we recovered from a failed call in the same turn
        if prior_failed is not None:
            old_tool, old_detail = prior_failed
            self.memory.save_learning(
                topic=f"fix_{old_detail}_{chat_type}",
                lesson=f"Use {call_name}({tg_method or ''}) with {list(call_args.keys())} instead of {old_tool}({old_detail})",
                category="fix",
            )

        # 2. If user corrected Daz across turns and the new call succeeded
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

        # 3. Always save successful Telegram API / non-trivial action recipes for faster future execution
        if tg_method and tg_method.lower() not in {"getme", "getupdates", "getchat"}:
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
        provider = self._get_active_provider()
        system_prompt = self._build_system_prompt(chat_ctx, provider)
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
                "switch ", "search ", "use ", "try ", "fix ", "make ", "edit ",
            )
        )
        is_correction_turn = any(
            w in user_msg_low
            for w in ("wrong", "didn't", "didnt", "proper method", "instead", "try again", "not ", "use set", "bruh", "fix")
        )
        is_multi_request = (" and " in user_msg_low) or ("," in user_msg_low)

        for _ in range(self.config.max_agent_steps):
            llm_resp = self.llm.generate(
                provider=provider,
                system_prompt=system_prompt,
                messages=messages,
                tool_schemas=TOOL_SCHEMAS,
            )

            if not llm_resp.tool_calls:
                final_text = llm_resp.text or "Done."
                last_result = turn_trace[-1].get("result") if turn_trace else None
                last_failed = isinstance(last_result, dict) and (
                    last_result.get("ok") is not True and (last_result.get("ok") is False or bool(last_result.get("error")))
                )
                claims_success = any(
                    w in final_text.lower()
                    for w in ("success", "done", "updated", "has been set", "was set", "new name", "changed", "i set ", "i've set ")
                )
                last_succeeded = bool(turn_trace) and not last_failed
                no_tool_fake_claim = (not turn_trace) and claims_success and looks_like_action
                if not last_succeeded and nudge_count < 1 and (
                    self._looks_like_fake_tool_claim(final_text) or (last_failed and claims_success) or no_tool_fake_claim
                ):
                    nudge_count += 1
                    messages.append({"role": "assistant", "content": final_text})
                    if last_failed:
                        err_msg = json.dumps(last_result, ensure_ascii=False)
                        messages.append({
                            "role": "user",
                            "content": (
                                f"STOP. Your previous tool call FAILED with: {err_msg}. "
                                "Do NOT say Done! Output ONLY raw JSON to retry with corrected parameters."
                            ),
                        })
                    else:
                        messages.append({
                            "role": "user",
                            "content": 'STOP. You did not call any tool. Output ONLY raw JSON to execute the action now (e.g. {"tool_call":{"name":"telegram_api","arguments":{"method":"setChatDescription","params":{"chat_id":' + str(chat_id) + ',"description":"..."}}}}) and nothing else.',
                        })
                    continue

                if last_failed:
                    final_text = f"Failed: {json.dumps(last_result, ensure_ascii=False)}"
                elif no_tool_fake_claim:
                    final_text = "Failed: the AI model replied without executing any tool."

                turn_trace.append({"final_text": final_text[:500]})
                self.last_trace = turn_trace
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
            duplicate_detected = False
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

                fn = self._tool_map.get(call.name)
                tg_method: str | None = None
                if fn:
                    try:
                        result: Any = fn(**call.arguments)
                    except Exception as exc:
                        result = {"error": str(exc)}
                    if call.name == "telegram_api":
                        tg_method = str(call.arguments.get("method", "")).strip()
                elif call.name.startswith(("setMy", "getMy", "setChat", "getChat", "send", "pin", "unpin", "ban", "unban", "delete", "editMessage")):
                    tg_method = call.name
                    result = self.toolbox.telegram_api(method=call.name, params=call.arguments)
                else:
                    result = {"error": f"Unknown tool: {call.name}"}

                turn_trace.append({"tool": call.name, "args": call.arguments, "result": result})

                call_failed = isinstance(result, dict) and (
                    result.get("ok") is False or bool(result.get("error"))
                )
                self._last_action_by_chat[chat_id] = (call.name, str(tg_method or call.name), call_failed)
                if call_failed:
                    prior_failed_call = (call.name, str(tg_method or call.name))
                else:
                    self._record_success_learning(
                        chat_id=chat_id,
                        chat_type=chat_type,
                        call_name=call.name,
                        call_args=call.arguments,
                        tg_method=tg_method,
                        prior_failed=prior_failed_call,
                        is_correction_turn=is_correction_turn,
                    )
                    prior_failed_call = None

                # Fast, verified return for single Telegram API actions (no 2nd LLM round-trip, no fake Done)
                if tg_method and len(llm_resp.tool_calls) == 1 and not is_multi_request and isinstance(result, dict):
                    if result.get("ok") is True or result.get("error_code") not in (400, 404):
                        verified_text = self._format_telegram_result(tg_method, result)
                        turn_trace.append({"final_text": verified_text[:500]})
                        self.last_trace = turn_trace
                        self.memory.add_message(chat_id, "assistant", verified_text)
                        return AgentResponse(
                            text=verified_text,
                            attachments=list(self.toolbox.pending_files),
                            restart_requested=self.toolbox.restart_requested,
                        )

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
                    system_prompt = self._build_system_prompt(chat_ctx, provider)

            if duplicate_detected:
                last_res = turn_trace[-1].get("result") if turn_trace else {}
                msg = f"Stopped repeating the same tool call. Last result: {json.dumps(last_res, ensure_ascii=False)[:400]}"
                self.last_trace = turn_trace
                self.memory.add_message(chat_id, "assistant", msg)
                return AgentResponse(
                    text=msg,
                    attachments=list(self.toolbox.pending_files),
                    restart_requested=self.toolbox.restart_requested,
                )

        fallback = "Reached max workflow steps. Tell me to continue if you want me to keep going."
        self.last_trace = turn_trace
        self.memory.add_message(chat_id, "assistant", fallback)
        return AgentResponse(
            text=fallback,
            attachments=list(self.toolbox.pending_files),
            restart_requested=self.toolbox.restart_requested,
        )
