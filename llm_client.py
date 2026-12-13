import ast
import json
import re
import threading
import uuid
from dataclasses import dataclass
from typing import Any
from urllib.parse import parse_qs, urlparse, urlunparse

import requests
from requests.adapters import HTTPAdapter

_THREAD_LOCAL = threading.local()


def _get_http() -> requests.Session:
    sess = getattr(_THREAD_LOCAL, "http", None)
    if sess is None:
        sess = requests.Session()
        adapter = HTTPAdapter(pool_connections=8, pool_maxsize=8)
        sess.mount("https://", adapter)
        sess.mount("http://", adapter)
        _THREAD_LOCAL.http = sess
    return sess


def _reset_http() -> None:
    sess = getattr(_THREAD_LOCAL, "http", None)
    if sess is not None:
        try:
            sess.close()
        except Exception:
            pass
        _THREAD_LOCAL.http = None


def _http_post_retry(url: str, **kwargs: Any) -> requests.Response:
    for attempt in range(2):
        try:
            return _get_http().post(url, **kwargs)
        except requests.ConnectionError:
            _reset_http()
            if attempt == 0:
                continue
            raise
    raise RuntimeError("HTTP POST failed")


def _http_get_retry(url: str, **kwargs: Any) -> requests.Response:
    for attempt in range(2):
        try:
            return _get_http().get(url, **kwargs)
        except requests.ConnectionError:
            _reset_http()
            if attempt == 0:
                continue
            raise
    raise RuntimeError("HTTP GET failed")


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


def is_query_get_url(url: str) -> bool:
    """Return True if the URL uses a query parameter (e.g. ?prompt= or ?q=) instead of OpenAI REST."""
    parsed = urlparse(url.strip())
    return bool(parsed.query) or url.strip().endswith("?")


def build_query_get_request(url: str, prompt_text: str) -> tuple[str, dict[str, str]]:
    """Build (clean_url, params) for a GET ?prompt=... style API."""
    parsed = urlparse(url.strip())
    qs = parse_qs(parsed.query, keep_blank_values=True)
    params: dict[str, str] = {}
    target_key = None

    for k, vals in qs.items():
        val = vals[0] if vals else ""
        if val == "" and target_key is None:
            target_key = k
        else:
            params[k] = val

    if target_key is None:
        for candidate in ("prompt", "q", "query", "message", "text", "ask", "input"):
            if candidate in qs:
                target_key = candidate
                break
        if target_key is None:
            target_key = "prompt"

    params[target_key] = prompt_text
    clean_url = urlunparse((parsed.scheme, parsed.netloc, parsed.path, "", "", ""))
    return clean_url, params


def _send_custom_prompt_request(
    base_url: str,
    prompt_text: str,
    headers: dict[str, str],
    timeout: int = 45,
) -> requests.Response:
    """Send prompt via POST JSON first (avoids GET URL truncation), falling back to POST form or GET."""
    clean_url, payload = build_query_get_request(base_url, prompt_text)
    resp = _http_post_retry(clean_url, json=payload, headers=headers, timeout=timeout)
    if resp.status_code in (400, 404, 405, 415, 422):
        resp_form = _http_post_retry(clean_url, data=payload, headers=headers, timeout=timeout)
        if resp_form.ok:
            return resp_form
        return _http_get_retry(clean_url, params=payload, headers=headers, timeout=timeout)
    return resp


def _unwrap_text_value(val: Any) -> str | None:
    if isinstance(val, str) and val.strip():
        return val.strip()
    if isinstance(val, list) and val:
        parts = [str(item).strip() for item in val if item is not None and str(item).strip()]
        if parts:
            return "\n".join(parts)
    return None


def extract_text_from_response(resp: requests.Response) -> str:
    """Extract reply text from OpenAI-style or arbitrary custom JSON/text API responses."""
    try:
        data = resp.json()
    except ValueError:
        return resp.text.strip()

    if isinstance(data, str):
        return data.strip()

    if isinstance(data, dict):
        if isinstance(data.get("choices"), list) and data["choices"]:
            first = data["choices"][0]
            if isinstance(first, dict):
                msg = first.get("message")
                if isinstance(msg, dict) and msg.get("content"):
                    return str(msg["content"]).strip()
                if first.get("text"):
                    return str(first["text"]).strip()

        for key in ("result", "response", "answer", "reply", "message", "text", "content", "output", "data"):
            val = data.get(key)
            unwrapped = _unwrap_text_value(val)
            if unwrapped:
                return unwrapped
            if isinstance(val, dict):
                for subkey in ("text", "result", "response", "answer", "reply", "message", "content", "output"):
                    sub_unwrapped = _unwrap_text_value(val.get(subkey))
                    if sub_unwrapped:
                        return sub_unwrapped

        if data.get("error"):
            raise RuntimeError(f"API returned error: {data['error']}")

    return json.dumps(data, ensure_ascii=False)


def _clean_llm_text(text: Any) -> str:
    s = ("" if text is None else str(text)).strip()
    if s.lower() in {"none", "null", "undefined"}:
        return ""
    return s


def normalize_chat_completions_url(base_url: str) -> str:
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
    """Test either a GET ?prompt= API or an OpenAI-compatible endpoint (keyless or key-based)."""
    headers = {"User-Agent": "DazAIAgent/1.0"}
    if api_key.strip():
        headers["Authorization"] = f"Bearer {api_key.strip()}"

    if is_query_get_url(base_url):
        clean_url, _ = build_query_get_request(base_url, "Reply with OK")
        try:
            resp = _send_custom_prompt_request(base_url, "Reply with OK", headers=headers, timeout=20)
            resp.raise_for_status()
            extracted = _clean_llm_text(extract_text_from_response(resp))
            if not extracted:
                return {"ok": False, "error": "Endpoint returned an empty response.", "chat_url": clean_url}
            return {
                "ok": True,
                "provider_type": "query_get",
                "chat_url": base_url.strip(),
                "chosen_model": model.strip() or "custom-get",
                "discovered_models": [],
                "sample_reply": extracted[:120],
            }
        except Exception as exc:
            return {"ok": False, "error": str(exc), "chat_url": clean_url}

    headers["Content-Type"] = "application/json"
    discovered_models: list[str] = []
    models_url = normalize_models_url(base_url)
    try:
        m_resp = _http_get_retry(models_url, headers=headers, timeout=10)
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
        resp = _http_post_retry(chat_url, headers=headers, json=payload, timeout=20)
        resp.raise_for_status()
        extracted = _clean_llm_text(extract_text_from_response(resp))
        if not extracted:
            return {
                "ok": False,
                "error": "Endpoint returned HTTP 200 but no readable reply text.",
                "chat_url": chat_url,
                "discovered_models": discovered_models,
            }
        return {
            "ok": True,
            "provider_type": "openai_compatible",
            "chat_url": chat_url,
            "chosen_model": chosen_model,
            "discovered_models": discovered_models,
        }
    except Exception as exc:
        return {
            "ok": False,
            "error": str(exc),
            "chat_url": chat_url,
            "discovered_models": discovered_models,
        }


def _extract_balanced_braces(text: str, start: int) -> str | None:
    depth = 0
    in_str: str | None = None
    escaped = False
    for idx in range(start, len(text)):
        ch = text[idx]
        if escaped:
            escaped = False
            continue
        if ch == "\\" and in_str is not None:
            escaped = True
            continue
        if ch in ('"', "'"):
            if in_str is None:
                in_str = ch
            elif in_str == ch:
                in_str = None
        elif in_str is None:
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return text[start : idx + 1]
    return None


def _extract_balanced_parens(text: str, open_idx: int) -> str | None:
    depth = 0
    in_str: str | None = None
    escaped = False
    for idx in range(open_idx, len(text)):
        ch = text[idx]
        if escaped:
            escaped = False
            continue
        if ch == "\\" and in_str is not None:
            escaped = True
            continue
        if ch in ('"', "'"):
            if in_str is None:
                in_str = ch
            elif in_str == ch:
                in_str = None
        elif in_str is None:
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    return text[open_idx : idx + 1]
    return None


def _parse_prompt_tool_call(text: str, tool_schemas: list[dict[str, Any]] | None = None) -> ToolCallRequest | None:
    """Extract a tool call from JSON, XML <function=...> blocks, single-quoted dict, or Python-style call."""
    # 0. XML-style tool calls: <tool_call><function=name><parameter=k>v</parameter></function></tool_call>
    xml_fn = re.search(r"<function=([A-Za-z_][A-Za-z0-9_]*)>(.*?)(?:</function>|</tool_call>|$)", text, re.DOTALL)
    if xml_fn:
        fn_name = xml_fn.group(1).strip()
        body = xml_fn.group(2)
        parsed_args: dict[str, Any] = {}
        for pm in re.finditer(r"<parameter=([A-Za-z_][A-Za-z0-9_]*)>(.*?)</parameter>", body, re.DOTALL):
            p_key = pm.group(1).strip()
            p_val = pm.group(2).strip()
            if not p_val:
                parsed_args[p_key] = ""
                continue
            try:
                parsed_args[p_key] = json.loads(p_val)
            except Exception:
                if p_val[0] in "{[('\"" or p_val in ("True", "False", "None"):
                    try:
                        parsed_args[p_key] = ast.literal_eval(p_val)
                        continue
                    except Exception:
                        pass
                parsed_args[p_key] = p_val
        return ToolCallRequest(
            id=uuid.uuid4().hex[:10],
            name=fn_name,
            arguments=parsed_args,
        )


    # 0a. <tool_call>{...}</tool_call> JSON/dict wrapper
    xml_tc_body = re.search(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", text, re.DOTALL)
    if xml_tc_body:
        raw_obj = xml_tc_body.group(1).strip()
        obj_tc = None
        try:
            obj_tc = json.loads(raw_obj)
        except Exception:
            try:
                obj_tc = ast.literal_eval(raw_obj)
            except Exception:
                obj_tc = None
        if isinstance(obj_tc, dict) and obj_tc.get("name"):
            args_tc = obj_tc.get("arguments") if "arguments" in obj_tc else obj_tc.get("params")
            if isinstance(args_tc, str):
                try:
                    args_tc = json.loads(args_tc)
                except Exception:
                    try:
                        args_tc = ast.literal_eval(args_tc)
                    except Exception:
                        args_tc = {}
            return ToolCallRequest(
                id=uuid.uuid4().hex[:10],
                name=str(obj_tc["name"]),
                arguments=dict(args_tc) if isinstance(args_tc, dict) else {},
            )

    # 0b. XML-attribute style: <telegram_api method="sendPhoto" params={...}> or <tool_call name="..." arguments="..." />
    schema_names = {t["name"] for t in (tool_schemas or [])} | {
        "tool_call",
        "discover_telegram_api", "telegram_api", "send_file_to_chat", "fetch_image", "understand_image", "understand_audio",
        "save_api", "list_apis", "call_api", "delete_api", "run_shell", "run_python",
        "read_file", "write_file", "list_directory", "web_search", "web_fetch", "remember_fact",
        "recall_facts", "learn_lesson", "recall_learnings", "forget_learning", "get_activity_log",
        "add_ai_provider", "list_ai_providers", "switch_ai_provider", "remove_ai_provider",
        "manage_wake_words", "set_response_rule", "create_automation",
        "list_automations", "delete_automation", "schedule_reminder",
        "list_reminders", "cancel_reminder", "inspect_environment",
    }
    attr_tag = re.search(r'<([A-Za-z_][A-Za-z0-9_]*)\s+((?:"[^"]*"|\'[^\']*\'|[^<>"\'])+?)\s*/?>', text, re.DOTALL)
    if attr_tag and attr_tag.group(1) in schema_names:
        fn_name = attr_tag.group(1)
        attr_str = attr_tag.group(2).strip()
        parsed_args: dict[str, Any] = {}
        idx = 0
        n = len(attr_str)
        while idx < n:
            while idx < n and attr_str[idx].isspace():
                idx += 1
            if idx >= n:
                break
            km = re.match(r"([A-Za-z_][A-Za-z0-9_]*)\s*=\s*", attr_str[idx:])
            if not km:
                break
            k = km.group(1)
            idx += km.end()
            if idx >= n:
                break
            ch = attr_str[idx]
            if ch in ('"', "'"):
                q = ch
                idx += 1
                start = idx
                while idx < n and attr_str[idx] != q:
                    if attr_str[idx] == "\\" and idx + 1 < n:
                        idx += 2
                    else:
                        idx += 1
                raw_v = attr_str[start:idx]
                idx += 1
                try:
                    parsed_args[k] = json.loads(raw_v)
                except Exception:
                    if raw_v.startswith(("{", "[")):
                        try:
                            parsed_args[k] = ast.literal_eval(raw_v)
                            continue
                        except Exception:
                            pass
                    parsed_args[k] = raw_v
            elif ch == "{":
                bal = _extract_balanced_braces(attr_str, idx)
                if bal:
                    idx += len(bal)
                    try:
                        parsed_args[k] = json.loads(bal)
                    except Exception:
                        try:
                            parsed_args[k] = ast.literal_eval(bal)
                        except Exception:
                            parsed_args[k] = bal
                else:
                    break
            else:
                vm = re.match(r"([^\s]+)", attr_str[idx:])
                if not vm:
                    break
                raw_v = vm.group(1)
                idx += len(raw_v)
                try:
                    parsed_args[k] = json.loads(raw_v)
                except Exception:
                    parsed_args[k] = raw_v
        if parsed_args:
            if fn_name == "tool_call" and parsed_args.get("name"):
                tc_name = str(parsed_args["name"]).strip()
                tc_args = parsed_args.get("arguments") if "arguments" in parsed_args else parsed_args.get("params")
                if isinstance(tc_args, str):
                    try:
                        tc_args = json.loads(tc_args)
                    except Exception:
                        try:
                            tc_args = ast.literal_eval(tc_args)
                        except Exception:
                            tc_args = {}
                return ToolCallRequest(
                    id=uuid.uuid4().hex[:10],
                    name=tc_name,
                    arguments=dict(tc_args) if isinstance(tc_args, dict) else {},
                )
            return ToolCallRequest(
                id=uuid.uuid4().hex[:10],
                name=fn_name,
                arguments=parsed_args,
            )

    decoder = json.JSONDecoder()
    for match in re.finditer(r"""\{\s*['"](?:tool_call|name)['"]\s*:""", text):
        snippet = text[match.start():]
        obj: Any = None
        try:
            obj, _ = decoder.raw_decode(snippet)
        except Exception:
            balanced = _extract_balanced_braces(text, match.start())
            if balanced:
                sanitized_bal = re.sub(r":\s*<[A-Za-z_][A-Za-z0-9_]*>", ": null", balanced)
                try:
                    obj = json.loads(sanitized_bal)
                except Exception:
                    try:
                        obj = ast.literal_eval(sanitized_bal)
                    except Exception:
                        obj = None

        if isinstance(obj, dict):
            if isinstance(obj.get("tool_call"), dict):
                tc = obj["tool_call"]
            elif "name" in obj and ("arguments" in obj or "params" in obj):
                tc = obj
            else:
                tc = None
            if isinstance(tc, dict) and tc.get("name"):
                args = tc.get("arguments") if "arguments" in tc else tc.get("params")
                return ToolCallRequest(
                    id=uuid.uuid4().hex[:10],
                    name=str(tc["name"]),
                    arguments=dict(args) if isinstance(args, dict) else {},
                )

    schema_map: dict[str, list[str]] = {}
    if tool_schemas:
        for t in tool_schemas:
            schema_map[t["name"]] = list(t.get("parameters", {}).get("properties", {}).keys())

    known_names = set(schema_map.keys()) | {
        "inspect_environment", "discover_telegram_api", "telegram_api", "fetch_image", "understand_image", "understand_audio",
        "save_api", "list_apis", "call_api", "delete_api",
        "run_shell", "run_python", "read_file", "write_file", "list_directory",
        "web_search", "web_fetch", "send_file_to_chat", "remember_fact", "recall_facts",
        "learn_lesson", "recall_learnings", "forget_learning", "get_activity_log", "add_ai_provider", "list_ai_providers",
        "switch_ai_provider", "remove_ai_provider",
        "manage_wake_words", "set_response_rule", "create_automation", "list_automations",
        "delete_automation", "schedule_reminder", "list_reminders", "cancel_reminder",
    }
    for match in re.finditer(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(", text):
        fn_name = match.group(1)
        if fn_name not in known_names and not fn_name.startswith(("setMy", "getMy", "getChat", "pin", "unpin", "send")):
            continue
        paren_start = text.find("(", match.start())
        paren_str = _extract_balanced_parens(text, paren_start)
        if not paren_str:
            continue
        call_src = f"{fn_name}{paren_str}"
        try:
            tree = ast.parse(call_src, mode="eval")
        except SyntaxError:
            continue
        if not isinstance(tree.body, ast.Call):
            continue
        parsed_args: dict[str, Any] = {}
        param_names = schema_map.get(fn_name, [])
        ok = True
        for idx, arg_node in enumerate(tree.body.args):
            try:
                val = ast.literal_eval(arg_node)
            except Exception:
                ok = False
                break
            key = param_names[idx] if idx < len(param_names) else f"arg{idx}"
            parsed_args[key] = val
        if not ok:
            continue
        for kw in tree.body.keywords:
            if kw.arg is None:
                continue
            try:
                parsed_args[kw.arg] = ast.literal_eval(kw.value)
            except Exception:
                ok = False
                break
        if ok:
            return ToolCallRequest(
                id=uuid.uuid4().hex[:10],
                name=fn_name,
                arguments=parsed_args,
            )

    return None


class UnifiedLLMClient:
    """Supports Gemini, keyed/keyless OpenAI-compatible APIs, and GET ?prompt= APIs."""

    def generate(
        self,
        provider: dict[str, Any],
        system_prompt: str,
        messages: list[dict[str, Any]],
        tool_schemas: list[dict[str, Any]],
    ) -> LLMResponse:
        ptype = provider.get("provider_type", "openai_compatible")
        base_url = provider.get("base_url", "")

        if ptype == "gemini":
            return self._call_gemini(provider, system_prompt, messages, tool_schemas)
        if ptype == "query_get" or is_query_get_url(base_url):
            return self._call_query_get(provider, system_prompt, messages, tool_schemas)
        return self._call_openai_compatible(provider, system_prompt, messages, tool_schemas)

    def _call_query_get(
        self,
        provider: dict[str, Any],
        system_prompt: str,
        messages: list[dict[str, Any]],
        tool_schemas: list[dict[str, Any]],
    ) -> LLMResponse:
        poison_markers = (
            "ai writer",
            "prompt-injection",
            "prompt injection",
            "jailbreak",
            "injected instructions",
            'not "daz"',
            "not 'daz'",
            "empty directory listing",
            "don't see an actual request",
        )
        tool_guide = ", ".join(
            f"{t['name']}({','.join(t['parameters'].get('properties', {}).keys())})"
            for t in tool_schemas
        )
        recent = messages[-6:]
        convo_lines = []
        for m in recent:
            if m["role"] == "tool":
                if m["name"] == "understand_image" and isinstance(m["content"], dict) and m["content"].get("summary"):
                    ms = m["content"].get("runtime_ms", "?")
                    convo_lines.append(f"Action result (understand_image, {ms}ms):\n{m['content']['summary'][:2000]}")
                else:
                    convo_lines.append(f"Action result ({m['name']}): {json.dumps(m['content'], ensure_ascii=False)[:2500]}")
            elif m["role"] == "assistant" and m.get("tool_calls"):
                convo_lines.append(f"Assistant ran: {m['tool_calls'][0].name}")
            else:
                content_str = str(m.get("content", ""))
                if m["role"] == "assistant" and ("<tool_call" in content_str or any(pm in content_str.lower() for pm in poison_markers)):
                    continue
                label = "System" if m["role"] == "system" else ("User" if m["role"] == "user" else "Assistant")
                convo_lines.append(f"{label}: {content_str}")

        static_prefix = (
            "<identity>You are Daz, an autonomous Telegram AI agent.</identity>\n"
            "<rules>\n"
            "- Reply naturally in 1-2 short, clear sentences.\n"
            "- For greetings, reply casually in 1 short sentence. Never list capabilities unless asked.\n"
            "- Never output raw JSON in a final text reply.\n"
            "- Never claim an action succeeded unless an Action result confirms it.\n"
            "</rules>\n"
        )
        tool_block = ""
        if tool_schemas:
            tool_block = (
                'If an action is required, respond with ONLY one JSON object: {"tool_call":{"name":"<action_name>","arguments":{...}}}\n'
                f"Available actions: {tool_guide}\n"
            )
        compact_prompt = (
            f"{static_prefix}"
            f"{system_prompt}\n"
            f"{tool_block}\n"
            "Conversation:\n"
            + "\n".join(convo_lines)
        )
        headers = {"User-Agent": "DazAIAgent/1.0"}
        api_key = provider.get("api_key", "").strip()
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        resp = _send_custom_prompt_request(provider["base_url"], compact_prompt, headers=headers, timeout=45)
        resp.raise_for_status()
        text = _clean_llm_text(extract_text_from_response(resp))
        tc = _parse_prompt_tool_call(text, tool_schemas)
        if tc:
            return LLMResponse(text="", tool_calls=[tc])
        return LLMResponse(text=text, tool_calls=[])

    def _call_gemini(
        self,
        provider: dict[str, Any],
        system_prompt: str,
        messages: list[dict[str, Any]],
        tool_schemas: list[dict[str, Any]],
    ) -> LLMResponse:
        from google import genai
        from google.genai import types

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

        gem_cfg_kwargs: dict[str, Any] = {
            "system_instruction": system_prompt,
            "temperature": 0.3,
        }
        if declarations:
            gem_cfg_kwargs["tools"] = [types.Tool(function_declarations=declarations)]
        resp = client.models.generate_content(
            model=model,
            contents=contents,
            config=types.GenerateContentConfig(**gem_cfg_kwargs),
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
            "temperature": 0.3,
        }
        if oai_tools:
            payload["tools"] = oai_tools

        resp = _http_post_retry(chat_url, headers=headers, json=payload, timeout=45)

        if resp.status_code in (400, 422) and "tool" in resp.text.lower():
            return self._call_prompt_tool_fallback(chat_url, headers, payload["model"], oai_messages, tool_schemas)

        resp.raise_for_status()
        try:
            data = resp.json()
        except ValueError:
            return LLMResponse(text=resp.text.strip(), tool_calls=[])

        if isinstance(data, dict) and isinstance(data.get("choices"), list) and data["choices"]:
            choice = data["choices"][0].get("message", {})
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
            content = _clean_llm_text(choice.get("content"))
            if not parsed_calls and content:
                tc = _parse_prompt_tool_call(content, tool_schemas)
                if tc:
                    return LLMResponse(text="", tool_calls=[tc])
            return LLMResponse(text=content, tool_calls=parsed_calls)

        extracted = _clean_llm_text(extract_text_from_response(resp))
        tc = _parse_prompt_tool_call(extracted, tool_schemas)
        if tc:
            return LLMResponse(text="", tool_calls=[tc])
        return LLMResponse(text=extracted, tool_calls=[])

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

        resp = _http_post_retry(
            chat_url,
            headers=headers,
            json={"model": model, "messages": clean_msgs, "temperature": 0.3},
            timeout=45,
        )
        resp.raise_for_status()
        text = _clean_llm_text(extract_text_from_response(resp))
        tc = _parse_prompt_tool_call(text, tool_schemas)
        if tc:
            return LLMResponse(text="", tool_calls=[tc])
        return LLMResponse(text=text, tool_calls=[])
