import json
import re
import uuid
from dataclasses import dataclass
from typing import Any

import requests
from google import genai
from google.genai import types


@dataclass
class ToolCallRequest:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class LLMResponse:
    text: str
    tool_calls: list[ToolCallRequest]
    raw_assistant_message: Any = None


def normalize_chat_completions_url(base_url: str) -> str:
    """Normalize a base URL or full endpoint URL to a chat/completions endpoint."""
    url = base_url.strip().rstrip("/")
    if url.endswith("/chat/completions"):
        return url
    if url.endswith("/v1"):
        return f"{url}/chat/completions"
    return f"{url}/v1/chat/completions"


def normalize_models_url(base_url: str) -> str:
    url = base_url.strip().rstrip("/")
    if url.endswith("/chat/completions"):
        return url[: -len("/chat/completions")] + "/models"
    if url.endswith("/v1"):
        return f"{url}/models"
    return f"{url}/v1/models"


def probe_endpoint(base_url: str, api_key: str = "", model: str = "") -> dict[str, Any]:
    """Test an OpenAI-compatible or custom AI endpoint (keyless or key-based) and auto-discover models."""
    headers = {"Content-Type": "application/json"}
    if api_key.strip():
        headers["Authorization"] = f"Bearer {api_key.strip()}"

    discovered_models: list[str] = []
    models_url = normalize_models_url(base_url)
    try:
        m_resp = requests.get(models_url, headers=headers, timeout=10)
        if m_resp.ok:
            data = m_resp.json()
            if isinstance(data, dict) and isinstance(data.get("data"), list):
                discovered_models = [
                    str(item.get("id", "")) for item in data["data"] if item.get("id")
                ][:20]
    except Exception:
        pass

    chosen_model = model.strip() or (discovered_models[0] if discovered_models else "gpt-4o-mini")
    chat_url = normalize_chat_completions_url(base_url)
    payload = {
        "model": chosen_model,
        "messages": [{"role": "user", "content": "Reply with OK"}],
        "max_tokens": 10,
    }
    try:
        resp = requests.post(chat_url, headers=headers, json=payload, timeout=20)
        if resp.ok:
            return {
                "ok": True,
                "provider_type": "openai_compatible",
                "chat_url": chat_url,
                "chosen_model": chosen_model,
                "discovered_models": discovered_models,
            }
        return {
            "ok": False,
            "status_code": resp.status_code,
            "error": resp.text[:500],
            "chat_url": chat_url,
            "discovered_models": discovered_models,
        }
    except Exception as exc:
        return {
            "ok": False,
            "error": str(exc),
            "chat_url": chat_url,
            "discovered_models": discovered_models,
        }


class UnifiedLLMClient:
    """Supports Gemini, keyed OpenAI-compatible APIs, and keyless custom endpoints."""

    def generate(
        self,
        provider: dict[str, Any],
        system_prompt: str,
        messages: list[dict[str, Any]],
        tool_schemas: list[dict[str, Any]],
    ) -> LLMResponse:
        ptype = provider.get("provider_type", "openai_compatible")
        if ptype == "gemini":
            return self._call_gemini(provider, system_prompt, messages, tool_schemas)
        return self._call_openai_compatible(provider, system_prompt, messages, tool_schemas)

    def _call_gemini(
        self,
        provider: dict[str, Any],
        system_prompt: str,
        messages: list[dict[str, Any]],
        tool_schemas: list[dict[str, Any]],
    ) -> LLMResponse:
        client = genai.Client(api_key=provider["api_key"])
        model = provider.get("model") or "gemini-2.5-flash"

        declarations = []
        for t in tool_schemas:
            props = {
                k: types.Schema(type=v.get("type", "STRING").upper(), description=v.get("description", ""))
                for k, v in t.get("parameters", {}).get("properties", {}).items()
            }
            declarations.append(
                types.FunctionDeclaration(
                    name=t["name"],
                    description=t["description"],
                    parameters=types.Schema(
                        type=types.Type.OBJECT,
                        properties=props,
                        required=t.get("parameters", {}).get("required", []),
                    ),
                )
            )

        contents: list[types.Content] = []
        for msg in messages:
            role = msg["role"]
            if role == "assistant" and msg.get("raw_gemini_content") is not None:
                contents.append(msg["raw_gemini_content"])
            elif role == "tool":
                contents.append(
                    types.Content(
                        role="user",
                        parts=[
                            types.Part.from_function_response(
                                name=msg["name"],
                                response={"result": msg["content"]},
                                id=msg.get("tool_call_id"),
                            )
                        ],
                    )
                )
            else:
                g_role = "model" if role == "assistant" else "user"
                contents.append(types.Content(role=g_role, parts=[types.Part.from_text(text=str(msg["content"]))]))

        resp = client.models.generate_content(
            model=model,
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                tools=[types.Tool(function_declarations=declarations)],
                temperature=0.3,
            ),
        )
        candidate = resp.candidates[0] if resp.candidates else None
        if not candidate or not candidate.content:
            return LLMResponse(text=resp.text or "", tool_calls=[])

        calls: list[ToolCallRequest] = []
        for part in candidate.content.parts or []:
            if part.function_call is not None:
                calls.append(
                    ToolCallRequest(
                        id=part.function_call.id or uuid.uuid4().hex[:10],
                        name=part.function_call.name,
                        arguments=dict(part.function_call.args or {}),
                    )
                )
        return LLMResponse(
            text=resp.text or "" if not calls else "",
            tool_calls=calls,
            raw_assistant_message=candidate.content,
        )

    def _call_openai_compatible(
        self,
        provider: dict[str, Any],
        system_prompt: str,
        messages: list[dict[str, Any]],
        tool_schemas: list[dict[str, Any]],
    ) -> LLMResponse:
        chat_url = normalize_chat_completions_url(provider["base_url"])
        headers = {"Content-Type": "application/json"}
        api_key = provider.get("api_key", "").strip()
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        oai_messages: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]
        for msg in messages:
            if msg["role"] == "assistant" and msg.get("tool_calls"):
                oai_messages.append(
                    {
                        "role": "assistant",
                        "content": msg.get("content") or None,
                        "tool_calls": [
                            {
                                "id": tc.id,
                                "type": "function",
                                "function": {"name": tc.name, "arguments": json.dumps(tc.arguments)},
                            }
                            for tc in msg["tool_calls"]
                        ],
                    }
                )
            elif msg["role"] == "tool":
                oai_messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": msg["tool_call_id"],
                        "content": json.dumps(msg["content"], ensure_ascii=False),
                    }
                )
            else:
                oai_messages.append({"role": msg["role"], "content": str(msg["content"])})

        oai_tools = [
            {
                "type": "function",
                "function": {
                    "name": t["name"],
                    "description": t["description"],
                    "parameters": t["parameters"],
                },
            }
            for t in tool_schemas
        ]

        payload: dict[str, Any] = {
            "model": provider.get("model") or "gpt-4o-mini",
            "messages": oai_messages,
            "tools": oai_tools,
            "temperature": 0.3,
        }

        resp = requests.post(chat_url, headers=headers, json=payload, timeout=60)

        if resp.status_code in (400, 422) and "tool" in resp.text.lower():
            return self._call_prompt_tool_fallback(chat_url, headers, payload["model"], oai_messages, tool_schemas)

        resp.raise_for_status()
        data = resp.json()
        choice = data["choices"][0]["message"]
        raw_calls = choice.get("tool_calls") or []
        parsed_calls: list[ToolCallRequest] = []
        for rc in raw_calls:
            fn = rc.get("function", {})
            raw_args = fn.get("arguments", "{}")
            args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args or {})
            parsed_calls.append(
                ToolCallRequest(
                    id=rc.get("id") or uuid.uuid4().hex[:10],
                    name=fn.get("name", ""),
                    arguments=args,
                )
            )
        return LLMResponse(
            text=choice.get("content") or "",
            tool_calls=parsed_calls,
        )

    def _call_prompt_tool_fallback(
        self,
        chat_url: str,
        headers: dict[str, str],
        model: str,
        oai_messages: list[dict[str, Any]],
        tool_schemas: list[dict[str, Any]],
    ) -> LLMResponse:
        tool_guide = json.dumps(
            [{"name": t["name"], "description": t["description"], "parameters": t["parameters"]} for t in tool_schemas],
            indent=2,
        )
        augmented = list(oai_messages)
        augmented[0] = {
            "role": "system",
            "content": augmented[0]["content"]
            + "\n\nTo call a tool, respond ONLY with JSON in this exact format:\n"
            + '{"tool_call": {"name": "<tool_name>", "arguments": {...}}}\n'
            + f"Available tools:\n{tool_guide}",
        }
        clean_msgs = []
        for m in augmented:
            if m["role"] == "tool":
                clean_msgs.append({"role": "user", "content": f"Tool result: {m['content']}"})
            elif m["role"] == "assistant" and not m.get("content"):
                clean_msgs.append({"role": "assistant", "content": json.dumps(m.get("tool_calls", []))})
            else:
                clean_msgs.append({"role": m["role"], "content": m["content"] or ""})

        resp = requests.post(
            chat_url,
            headers=headers,
            json={"model": model, "messages": clean_msgs, "temperature": 0.3},
            timeout=60,
        )
        resp.raise_for_status()
        text = resp.json()["choices"][0]["message"].get("content", "")
        match = re.search(r'\{\s*"tool_call"\s*:\s*\{.*\}\s*\}', text, re.DOTALL)
        if match:
            try:
                parsed = json.loads(match.group(0))["tool_call"]
                return LLMResponse(
                    text="",
                    tool_calls=[
                        ToolCallRequest(
                            id=uuid.uuid4().hex[:10],
                            name=parsed["name"],
                            arguments=parsed.get("arguments", {}),
                        )
                    ],
                )
            except Exception:
                pass
        return LLMResponse(text=text, tool_calls=[])
