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
            extracted = extract_text_from_response(resp)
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
        extracted = extract_text_from_response(resp)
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
    """Extract a tool call from JSON, single-quoted dict, or Python-style call like telegram_api(...)."""
    decoder = json.JSONDecoder()
    for match in re.finditer(r"""\{\s*['"](?:tool_call|name)['"]\s*:""", text):
        snippet = text[match.start():]
        obj: Any = None
        try:
            obj, _ = decoder.raw_decode(snippet)
        except Exception:
            balanced = _extract_balanced_braces(text, match.start())
            if balanced:
                try:
                    obj = ast.literal_eval(balanced)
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
                    id=}]ZYќ]ZY

Kљ^ОЊLK€[YO\ЭЉЦИ›[YH—JK€\™Э[Y[ќПYXЭ
\™ЬКHY€\Ъ[њЭ[ЩJ\™ЬЛXЭ
H[ЩHЯK€
B‚€ШЪ[XWЫX\€XЭЬЭ‹\ЭЬЭ—WHHЯB€Y€ЫЫЬШЪ[X\О‚€›Ь€[€ЫЫЬШЪ[X\О‚€ШЪ[XWЫX\ЭИ›[YH—WHH\Э
™Щ]
њ\[Y]\њИ‹ЯJK™Щ]
њ›Ь\ќY\И‹ЯJKљЩ^\К
JB‚€Ы›ЭЫ—Ы[Y\ИHЩ]
ШЪ[XWЫX\љЩ^\К
JHВ€љ[њЬXЭЩ[ќљ\›Ы›Y[ќ‹ќ[YЬ[WШ\H‹™™]ЪЪ[XYЩH‹ќ[™\њЭ[™Ъ[XYЩH‹€њШ]™WШ\H‹›\ЭШ\\И‹Ш[Ш\H‹™[]WШ\H‹€њќ[—ЬЪ[‹њќ[—Ь]Ы€‹њ™XYЩљ[H‹ќЬљ]WЩљ[H‹›\ЭЩ\™XЭЬћH‹€ќЩX—Щ™]Ъ‹њЩ[™Щљ[WЭЧШЪ]‹њ™[Y[X™\—ЩXЭ‹њ™XШ[ЩXЭИ‹€›X\›—Ы\ЬЫЫ€‹њ™XШ[ЫX\›љ[™ЬИ‹YШZWЬ›ЭљY\€‹›\ЭШZWЬ›ЭљY\њИ‹€њЭЪ]ЪШZWЬ›ЭљY\€‹њ™[[Э™WШZWЬ›ЭљY\€‹€›X[YЩWЭШZЩWЭЫЬ™И‹њЩ]Ь™\ЬЫњЩWЬќ[H‹Ь™X]WШ]]ЫX][Ы€‹›\ЭШ]]ЫX][ЫњИ‹€™[]WШ]]ЫX][Ы€‹њШЪY[WЬ™[Z[™\€‹›\ЭЬ™[Z[™\њИ‹Ш[Щ[Ь™[Z[™\€‹€B€›Ь€X]Ъ[€™K™љ[™]\Љ€—ЉРKVK^ЊNWЧJЉJ€—К—
‹^
N‚€›—Ы[YHHX]Ъ™Ь›Э\
JB€Y€›—Ы[YH›Э[€Ы›ЭЫ—Ы[Y\И[™›Э›—Ы[YKњЭ\ќЭЪ]

њЩ]^H‹™Щ]^H‹™Щ]Ъ]‹њ[€‹ќ[њ[€‹њЩ[™ЉJN‚€ЫЫќ[ќYB€\™[—ЬЭ\ќH^™љ[™
Љ‹X]ЪњЭ\ќ

JB€\™[—ЬЭ€HЩ^XЭШ[[ЩYЬ\™[њК^\™[—ЬЭ\ќ
B€Y€›Э\™[—ЬЭЋ‚€ЫЫќ[ќYB€Ш[ЬЬИH€ћЩ›—Ы[Y_^Ь\™[—ЬЭџH‚€ћN‚€™YHH\Эњ\њЩJШ[ЬЬЛ[ЩOH™][ЉB€^Щ\Ю[ќ^\њ›ЬЋ‚€ЫЫќ[ќYB€Y€›Э\Ъ[њЭ[ЩJ™YK›ЩK\ЭђШ[
N‚€ЫЫќ[ќYB€\њЩYШ\™ЬО€XЭЬЭ‹[ћWHHЯB€\[WЫ[Y\ИHШЪ[XWЫX\™Щ]
›—Ы[YKЧJB€ЪИHќYB€›Ь€Y\™ЧЫ›ЩH[€[ќ[Y\]J™YK›ЩK\™ЬКN‚€ћN‚€[H\Э›]\[Щ][
\™ЧЫ›ЩJB€^Щ\^Щ\[ЫЋ‚€ЪИH[ЩB€њ™XZВ€Щ^HH\[WЫ[Y\ЦЪYHY€Y[Љ\[WЫ[Y\КH[ЩH€\™ЮЪYH‚€\њЩYШ\™ЬЦЪЩ^WHH[€Y€›ЭЪО‚€ЫЫќ[ќYB€›Ь€ЭИ[€™YK›ЩKљЩ^]ЫЬ™О‚€Y€ЭЛ\™И\И›Ы™N‚€ЫЫќ[ќYB€ћN‚€\њЩYШ\™ЬЦЪЭЛ\™ЧHH\Э›]\[Щ][
ЭЛќ[YJB€^Щ\^Щ\[ЫЋ‚€ЪИH[ЩB€њ™XZВ€Y€ЪО‚€™]\›€ЫЫШ[™\]Y\Э
€Y]]ZYќ]ZY

Kљ^ОЊLK€[YOY›—Ы[YK€\™Э[Y[ќП\\њЩYШ\™ЬЛ€
B‚€™]\›€›Ы™B‚‚Ы\ЬИ[љYљYYPЫY[ќ‚€€€”Э\ЬќИЩ[Z[љKЩ^YYЪЩ^[\ЬИЬ[ђRKXЫЫ\]X›HT\Л[™СUЬ›Ы\HT\Л€€€‚‚€Y€Щ[™\]J€Щ[‹€›ЭљY\Ћ€XЭЬЭ‹[ћWK€Ю\Э[WЬ›Ы\€Э‹€Y\ЬШYЩ\О€\ЭЩXЭЬЭ‹[ћWWK€ЫЫЬШЪ[X\О€\ЭЩXЭЬЭ‹[ћWWK€
HO€T™\ЬЫњЩN‚€\HH›ЭљY\‹™Щ]
њ›ЭљY\—Э\H‹›Ь[ZWШЫЫ\]X›HЉB€\ЩWЭ\›H›ЭљY\‹™Щ]
\ЩWЭ\›‹€ЉB‚€Y€\HOH™Щ[Z[љHЋ‚€™]\›€Щ[‹—ШШ[ЩЩ[Z[љJ›ЭљY\‹Ю\Э[WЬ›Ы\Y\ЬШYЩ\ЛЫЫЬШЪ[X\КB€Y€\HOHњ]Y\ћWЩЩ]€Ь€\ЧЬ]Y\ћWЩЩ]Э\›
\ЩWЭ\›
N‚€™]\›€Щ[‹—ШШ[Ь]Y\ћWЩЩ]
›ЭљY\‹Ю\Э[WЬ›Ы\Y\ЬШYЩ\ЛЫЫЬШЪ[X\КB€™]\›€Щ[‹—ШШ[ЫЬ[ZWШЫЫ\]X›J›ЭљY\‹Ю\Э[WЬ›Ы\Y\ЬШYЩ\ЛЫЫЬШЪ[X\КB‚€Y€ШШ[Ь]Y\ћWЩЩ]
€Щ[‹€›ЭљY\Ћ€XЭЬЭ‹[ћWK€Ю\Э[WЬ›Ы\€Э‹€Y\ЬШYЩ\О€\ЭЩXЭЬЭ‹[ћWWK€ЫЫЬШЪ[X\О€\ЭЩXЭЬЭ‹[ћWWK€
HO€T™\ЬЫњЩN‚€Ъ\ЫЫ—ЫX\љЩ\њИH
€ZHЬљ]\€‹€њ›Ы\Z[љ™XЭ[Ы€‹€њ›Ы\[љ™XЭ[Ы€‹€љZ[њ™XZИ‹€љ[љ™XЭY[њЭќXЭ[ЫњИ‹€	Ы›Э™^€‰Л€››Э	Щ^‰И‹€™[\H\™XЭЬћH\Э[™И‹€™Ы‰ЭЩYH[€XЭX[™\]Y\Э‹€
B€ЫЫЩЭZYHH‹‹љ›Ъ[Љ€€ћЭЙЫ[YIЧ_JЙЛ	Лљ›Ъ[ЉЙЬ\[Y]\њЙЧK™Щ]
	Ь›Ь\ќY\ЙЛЯJKљЩ^\К
J_JH‚€›Ь€[€ЫЫЬШЪ[X\В€
B€™XЩ[ќHY\ЬШYЩ\ЦЛMЋ—B€ЫЫќ›ЧЫ[™\ИHЧB€›Ь€H[€™XЩ[ќ‚€Y€VИњ›ЫH—HOHќЫЫЋ‚€Y€VИ›[YH—HOHќ[™\њЭ[™Ъ[XYЩH€[™\Ъ[њЭ[ЩJVИЫЫќ[ќ—KXЭ
H[™VИЫЫќ[ќ—K™Щ]
њЭ[[X\ћHЉN‚€\ИHVИЫЫќ[ќ—K™Щ]
њќ[ќ[YWЫ\И‹ЏИЉB€ЫЫќ›ЧЫ[™\Л\[™
€ђXЭ[Ы€™\Э[
[™\њЭ[™Ъ[XYЩKЫ\Я[\КN—ћЫVЙШЫЫќ[ќ	ЧVЙЬЭ[[X\ћIЧVОЊЊ_HЉB€[ЩN‚€ЫЫќ›ЧЫ[™\Л\[™
€ђXЭ[Ы€™\Э[
ЫVЙЫ[YIЧ_JN€ЪњЫЫ‹™[\КVЙШЫЫќ[ќ	ЧK[њЭ\™WШ\ШЪZOQ[ЩJVОЊLЊ_HЉB€[Y€VИњ›ЫH—HOH\ЬЪ\Э[ќ€[™K™Щ]
ќЫЫШШ[ИЉN‚€ЫЫќ›ЧЫ[™\Л\[™
€ђ\ЬЪ\Э[ќ[Ћ€ЫVЙЭЫЫШШ[ЙЧVМK›[Y_HЉB€[ЩN‚€ЫЫќ[ќЬЭ€HЭЉK™Щ]
ЫЫќ[ќ‹€ЉJB€Y€VИњ›ЫH—HOH\ЬЪ\Э[ќ€[™[ћJH[€ЫЫќ[ќЬЭ‹›ЭЩ\Љ
H›Ь€H[€Ъ\ЫЫ—ЫX\љЩ\њКN‚€ЫЫќ[ќYB€X™[H•\Щ\€€Y€VИњ›ЫH—HOHќ\Щ\€€[ЩHђ\ЬЪ\Э[ќ‚€ЫЫќ›ЧЫ[™\Л\[™
€ћЫX™[N€ШЫЫќ[ќЬЭџHЉB‚€ЭЫ[™\ИHВ€[™H›Ь€[™H[€Ю\Э[WЬ›Ы\њЬ][™\К
B€Y€[™KњЭ\ќЭЪ]

ђЪ]€‹ђЭ\њ™[ќЪ]€‹ђЭ\њ™[ќ[YN€‹•ШZЩHЫЬ™О€‹”™\ЬЫњЩHќ[\О€‹ђXЭ]™H]]ЫX][ЫњО€‹‘XЭО€‹”Ш]™YT\И‹“X\›™Y\ЬЫЫњИЉJB€B€ЭШ›ШЪИH
—€‹љ›Ъ[ЉЭЫ[™\КH
И—€ЉHY€ЭЫ[™\И[ЩH€‚‚€ЫЫ\XЭЬ›Ы\H
€’[H\Щ\€Ъ]Z\€™\]Y\Э™[ЭЛ€[Э\€\ЬЪ\Э[ќ[YH[€\ИЪ]\И^‹—€‚€”Э[N€™\H[€KL€ЪЬќЫX\€Щ[ќ[Щ\И\™XЭH™[][ќИH™\]Y\Э€™]™\€\ЭШ\Xљ[]Y\ИЬ€^[\HЫЫ[X[™И[›\ЬИ\ЪЩY€™]™\€Э]]]И”УУ€[€Hљ[[^™\K—€‚€€ђЫЫќ^—ћШЭШ›ШЪЯH‚€’Y€[€XЭ[Ы€\И™\]Z\™Y™\ЬЫ™Ъ]У“HЫ™H”УУ€Шљ™XЭ€‚€	ЮИќЫЫШШ[ЋћИ›[YHЋ€ЏXЭ[Ы—Ы[YO€‹\™Э[Y[ќИЋћЛ‹‹џ__W‰В€ђXЭ[Ы€›Э\О—€‚€‹H›Э›Щљ[N€[YЬ[WШ\JЩ]^S[YKЬЩ]^Q\ШЬљ\[Ы‹ЬЩ]^T›Щљ[TЭКK€Э\њ™[ќЪ]ЩЬ›Э\€[YЬ[WШ\JЩ]Ъ]\ШЬљ\[Ы‹ЬЩ]Ъ]]KЬЩ]Ъ]ЭЛЬ[ђЪ]Y\ЬШYЩJHЪ]H^XЭЪ]ЪYњ›ЫHЫЫќ^—€‚€‹HИ“ХШ[[YЬ[WШ\JЩ[™Y\ЬШYЩJHќ\ЭИ™\x %[Э\€^™\H\И[™XYHЩ[ќ—€‚€‹H^\›[T\О€Ш]™HЪ]Ш]™WШ\J[YK\ЩWШШ\ЩK\ЩWЭ\›ЫY]Щ\[\ЧЭ[\]K™\ЬЫњЩWЪ[ќ
KШ[Ъ]Ш[Ш\J[YK\[\КK™]Ъ[XYЩHT“ИЪ]™]ЪЪ[XYЩJ\›
K—€‚€‹HЫ›HШ[[™\њЭ[™Ъ[XYЩHЪ[€\ЪЩYИ\ШЬљX™KШ[[^™KЬ™XY[€[XYЩK—€‚€‹H™]™\€ЫZ[H[€XЭ[Ы€ЭXШЩYYY[›\ЬИ[€XЭ[Ы€™\Э[X›Э™HЫЫ™љ\›\И]—€‚€€ђ]Z[X›HXЭ[ЫњО€ЭЫЫЩЭZY_W—€‚€ђЫЫќ™\њШ][ЫЋ—€‚€
И—€‹љ›Ъ[ЉЫЫќ›ЧЫ[™\КB€
B€XY\њИHИ•\Щ\‹PYЩ[ќЋ€‘^ђRPYЩ[ќМKЊџB€\WЪЩ^HH›ЭљY\‹™Щ]
\WЪЩ^H‹€ЉKњЭљ\

B€Y€\WЪЩ^N‚€XY\њЦИђ]]Ьљ^][Ы€—HH€ђ™X\™\€Ш\WЪЩ^_H‚‚€™\ЬHЬЩ[™ШЭ\ЭЫWЬ›Ы\Ь™\]Y\Э
›ЭљY\–И\ЩWЭ\›—KЫЫ\XЭЬ›Ы\XY\њПZXY\њЛ[Y[Э]MJB€™\ЬњZ\ЩWЩ›Ь—ЬЭ]\К
B€^H^XЭЭ^Щњ›ЫWЬ™\ЬЫњЩJ™\Ь
B€ИHЬ\њЩWЬ›Ы\ЭЫЫШШ[
^ЫЫЬШЪ[X\КB€Y€О‚€™]\›€T™\ЬЫњЩJ^H€‹ЫЫШШ[ПVЭЧJB€™]\›€T™\ЬЫњЩJ^]^ЫЫШШ[ПVЧJB‚€Y€ШШ[ЩЩ[Z[љJ€Щ[‹€›ЭљY\Ћ€XЭЬЭ‹[ћWK€Ю\Э[WЬ›Ы\€Э‹€Y\ЬШYЩ\О€\ЭЩXЭЬЭ‹[ћWWK€ЫЫЬШЪ[X\О€\ЭЩXЭЬЭ‹[ћWWK€
HO€T™\ЬЫњЩN‚€њ›ЫHЫЫЩЫH[\ЬќЩ[ZB€њ›ЫHЫЫЩЫK™Щ[ZH[\Ьќ\\В‚€ЫY[ќHЩ[ZKђЫY[ќ
\WЪЩ^O\›ЭљY\–И\WЪЩ^H—JB€[Щ[H›ЭљY\‹™Щ]
›[Щ[ЉHЬ€™Щ[Z[љKL‹ЌKY›\Ъ‚‚€XЫ\][ЫњИHЧB€›Ь€[€ЫЫЬШЪ[X\О‚€›ЬИHВ€О€\\Л”ШЪ[XJ\O]‹™Щ]
ќ\H‹”Х’S‘ИЉKќ\\Љ
K\ШЬљ\[ЫЏ]‹™Щ]
™\ШЬљ\[Ы€‹€ЉJB€›Ь€Л€[€™Щ]
њ\[Y]\њИ‹ЯJK™Щ]
њ›Ь\ќY\И‹ЯJKљ][\К
B€B€XЫ\][ЫњЛ\[™
€\\Л‘ќ[Э[Ы‘XЫ\][ЫЉ€[YO]И›[YH—K€\ШЬљ\[ЫЏ]И™\ШЬљ\[Ы€—K€\[Y]\њП]\\Л”ШЪ[XJ€\O]\\Л•\K“Р’‘PХ€›Ь\ќY\П\›ЬЛ€™\]Z\™Y]™Щ]
њ\[Y]\њИ‹ЯJK™Щ]
њ™\]Z\™Y‹ЧJK€
K€
B€
B‚€ЫЫќ[ќО€\ЭЭ\\ЛђЫЫќ[ќHHЧB€›Ь€\ЩИ[€Y\ЬШYЩ\О‚€›ЫHH\ЩЦИњ›ЫH—B€Y€›ЫHOH\ЬЪ\Э[ќ€[™\ЩЛ™Щ]
њ]ЧЩЩ[Z[љWШЫЫќ[ќЉH\И›Э›Ы™N‚€ЫЫќ[ќЛ\[™
\ЩЦИњ]ЧЩЩ[Z[љWШЫЫќ[ќ—JB€[Y€›ЫHOHќЫЫЋ‚€ЫЫќ[ќЛ\[™
€\\ЛђЫЫќ[ќ
€›ЫOHќ\Щ\€‹€\ќПVВ€\\Л”\ќ™њ›ЫWЩќ[Э[Ы—Ь™\ЬЫњЩJ€[YO[\ЩЦИ›[YH—K€™\ЬЫњЩO^Ињ™\Э[Ћ€\ЩЦИЫЫќ[ќ—_K€Y[\ЩЛ™Щ]
ќЫЫШШ[ЪYЉK€
B€K€
B€
B€[ЩN‚€ЧЬ›ЫHH›[Щ[€Y€›ЫHOH\ЬЪ\Э[ќ€[ЩHќ\Щ\€‚€ЫЫќ[ќЛ\[™
\\ЛђЫЫќ[ќ
›ЫOYЧЬ›ЫK\ќПVЭ\\Л”\ќ™њ›ЫWЭ^
^\ЭЉ\ЩЦИЫЫќ[ќ—JJWJJB‚€™\ЬHЫY[ќ›[Щ[Л™Щ[™\]WШЫЫќ[ќ
€[Щ[[[Щ[€ЫЫќ[ќПXЫЫќ[ќЛ€ЫЫ™љYП]\\Л‘Щ[™\]PЫЫќ[ќЫЫ™љYК€Ю\Э[WЪ[њЭќXЭ[ЫЏ\Ю\Э[WЬ›Ы\€ЫЫПVЭ\\Л•ЫЫ
ќ[Э[Ы—ЩXЫ\][ЫњПYXЫ\][ЫњКWK€[\\]\™OLЊЛ€
K€
B€Ш[™Y]HH™\ЬШ[™Y]\ЦМHY€™\ЬШ[™Y]\И[ЩH›Ы™B€Y€›ЭШ[™Y]HЬ€›ЭШ[™Y]KЫЫќ[ќ‚€™]\›€T™\ЬЫњЩJ^\™\Ьќ^Ь€€‹ЫЫШШ[ПVЧJB‚€Ш[О€\ЭХЫЫШ[™\]Y\ЭHHЧB€›Ь€\ќ[€Ш[™Y]KЫЫќ[ќњ\ќИЬ€ЧN‚€Y€\ќ™ќ[Э[Ы—ШШ[\И›Э›Ы™N‚€Ш[Л\[™
€ЫЫШ[™\]Y\Э
€Y\\ќ™ќ[Э[Ы—ШШ[љYЬ€]ZYќ]ZY

Kљ^ОЊLK€[YO\\ќ™ќ[Э[Ы—ШШ[›[YK€\™Э[Y[ќПYXЭ
\ќ™ќ[Э[Ы—ШШ[\™ЬИЬ€ЯJK€
B€
B€™]\›€T™\ЬЫњЩJ€^\™\Ьќ^Ь€€€Y€›ЭШ[И[ЩH€‹€ЫЫШШ[ПXШ[Л€]ЧШ\ЬЪ\Э[ќЫY\ЬШYЩOXШ[™Y]KЫЫќ[ќ€
B‚€Y€ШШ[ЫЬ[ZWШЫЫ\]X›J€Щ[‹€›ЭљY\Ћ€XЭЬЭ‹[ћWK€Ю\Э[WЬ›Ы\€Э‹€Y\ЬШYЩ\О€\ЭЩXЭЬЭ‹[ћWWK€ЫЫЬШЪ[X\О€\ЭЩXЭЬЭ‹[ћWWK€
HO€T™\ЬЫњЩN‚€Ъ]Э\›H›Ь›X[^™WШЪ]ШЫЫ\][ЫњЧЭ\›
›ЭљY\–И\ЩWЭ\›—JB€XY\њИHИђЫЫќ[ќU\HЋ€\XШ][Ы‹ЪњЫЫ€џB€\WЪЩ^HH›ЭљY\‹™Щ]
\WЪЩ^H‹€ЉKњЭљ\

B€Y€\WЪЩ^N‚€XY\њЦИђ]]Ьљ^][Ы€—HH€ђ™X\™\€Ш\WЪЩ^_H‚‚€ШZWЫY\ЬШYЩ\О€\ЭЩXЭЬЭ‹[ћWWHHЮИњ›ЫHЋ€њЮ\Э[H‹ЫЫќ[ќЋ€Ю\Э[WЬ›Ы\WB€›Ь€\ЩИ[€Y\ЬШYЩ\О‚€Y€\ЩЦИњ›ЫH—HOH\ЬЪ\Э[ќ€[™\ЩЛ™Щ]
ќЫЫШШ[ИЉN‚€ШZWЫY\ЬШYЩ\Л\[™
€В€њ›ЫHЋ€\ЬЪ\Э[ќ‹€ЫЫќ[ќЋ€\ЩЛ™Щ]
ЫЫќ[ќЉHЬ€›Ы™K€ќЫЫШШ[ИЋ€В€В€љYЋ€ЛљY€ќ\HЋ€™ќ[Э[Ы€‹€™ќ[Э[Ы€Ћ€И›[YHЋ€Л›[YK\™Э[Y[ќИЋ€њЫЫ‹™[\КЛ\™Э[Y[ќК_K€B€›Ь€И[€\ЩЦИќЫЫШШ[И—B€K€B€
B€[Y€\ЩЦИњ›ЫH—HOHќЫЫЋ‚€ШZWЫY\ЬШYЩ\Л\[™
€В€њ›ЫHЋ€ќЫЫ‹€ќЫЫШШ[ЪYЋ€\ЩЦИќЫЫШШ[ЪY—K€ЫЫќ[ќЋ€њЫЫ‹™[\К\ЩЦИЫЫќ[ќ—K[њЭ\™WШ\ШЪZOQ[ЩJK€B€
B€[ЩN‚€ШZWЫY\ЬШYЩ\Л\[™
Ињ›ЫHЋ€\ЩЦИњ›ЫH—KЫЫќ[ќЋ€ЭЉ\ЩЦИЫЫќ[ќ—J_JB‚€ШZWЭЫЫИHВ€В€ќ\HЋ€™ќ[Э[Ы€‹€™ќ[Э[Ы€Ћ€В€›[YHЋ€И›[YH—K€™\ШЬљ\[Ы€Ћ€И™\ШЬљ\[Ы€—K€њ\[Y]\њИЋ€Ињ\[Y]\њИ—K€K€B€›Ь€[€ЫЫЬШЪ[X\В€B‚€^[ШY€XЭЬЭ‹[ћWHHВ€›[Щ[Ћ€›ЭљY\‹™Щ]
›[Щ[ЉHЬ€™ЬMЛ[Z[љH‹€›Y\ЬШYЩ\ИЋ€ШZWЫY\ЬШYЩ\Л€ќЫЫИЋ€ШZWЭЫЫЛ€ќ[\\]\™HЋ€ЊЛ€B‚€™\ЬHЪЬЬЭЬ™]ћJЪ]Э\›XY\њПZXY\њЛњЫЫЏ\^[ШY[Y[Э]MJB‚€Y€™\ЬњЭ]\ЧШЫЩH[€
ЊЉH[™ќЫЫ€[€™\Ьќ^›ЭЩ\Љ
N‚€™]\›€Щ[‹—ШШ[Ь›Ы\ЭЫЫЩ[XЪКЪ]Э\›XY\њЛ^[ШYИ›[Щ[—KШZWЫY\ЬШYЩ\ЛЫЫЬШЪ[X\КB‚€™\ЬњZ\ЩWЩ›Ь—ЬЭ]\К
B€ћN‚€]HH™\ЬљњЫЫЉ
B€^Щ\[YQ\њ›ЬЋ‚€™]\›€T™\ЬЫњЩJ^\™\Ьќ^њЭљ\

KЫЫШШ[ПVЧJB‚€Y€\Ъ[њЭ[ЩJ]KXЭ
H[™\Ъ[њЭ[ЩJ]K™Щ]
ЪЪXЩ\ИЉK\Э
H[™]VИЪЪXЩ\И—N‚€ЪЪXЩHH]VИЪЪXЩ\И—VМK™Щ]
›Y\ЬШYЩH‹ЯJB€]ЧШШ[ИHЪЪXЩK™Щ]
ќЫЫШШ[ИЉHЬ€ЧB€\њЩYШШ[О€\ЭХЫЫШ[™\]Y\ЭHHЧB€›Ь€И[€]ЧШШ[О‚€›€HЛ™Щ]
™ќ[Э[Ы€‹ЯJB€]ЧШ\™ЬИH›‹™Щ]
\™Э[Y[ќИ‹ћЯHЉB€\™ЬИHњЫЫ‹›ШYК]ЧШ\™ЬКHY€\Ъ[њЭ[ЩJ]ЧШ\™ЬЛЭЉH[ЩHXЭ
]ЧШ\™ЬИЬ€ЯJB€\њЩYШШ[Л\[™
€ЫЫШ[™\]Y\Э
€Y\Л™Щ]
љYЉHЬ€]ZYќ]ZY

Kљ^ОЊLK€[YOY›‹™Щ]
›[YH‹€ЉK€\™Э[Y[ќПX\™ЬЛ€
B€
B€ЫЫќ[ќHЪЪXЩK™Щ]
ЫЫќ[ќЉHЬ€€‚€Y€›Э\њЩYШШ[И[™ЫЫќ[ќ‚€ИHЬ\њЩWЬ›Ы\ЭЫЫШШ[
ЫЫќ[ќЫЫЬШЪ[X\КB€Y€О‚€™]\›€T™\ЬЫњЩJ^H€‹ЫЫШШ[ПVЭЧJB€™]\›€T™\ЬЫњЩJ^XЫЫќ[ќЫЫШШ[П\\њЩYШШ[КB‚€^XЭYH^XЭЭ^Щњ›ЫWЬ™\ЬЫњЩJ™\Ь
B€ИHЬ\њЩWЬ›Ы\ЭЫЫШШ[
^XЭYЫЫЬШЪ[X\КB€Y€О‚€™]\›€T™\ЬЫњЩJ^H€‹ЫЫШШ[ПVЭЧJB€™]\›€T™\ЬЫњЩJ^Y^XЭYЫЫШШ[ПVЧJB‚€Y€ШШ[Ь›Ы\ЭЫЫЩ[XЪК€Щ[‹€Ъ]Э\›€Э‹€XY\њО€XЭЬЭ‹Э—K€[Щ[€Э‹€ШZWЫY\ЬШYЩ\О€\ЭЩXЭЬЭ‹[ћWWK€ЫЫЬШЪ[X\О€\ЭЩXЭЬЭ‹[ћWWK€
HO€T™\ЬЫњЩN‚€ЫЫЩЭZYHHњЫЫ‹™[\К€ЮИ›[YHЋ€И›[YH—K™\ШЬљ\[Ы€Ћ€И™\ШЬљ\[Ы€—Kњ\[Y]\њИЋ€Ињ\[Y]\њИ—_H›Ь€[€ЫЫЬШЪ[X\ЧK€[™[ќL‹€
B€]YЫY[ќYH\Э
ШZWЫY\ЬШYЩ\КB€]YЫY[ќYМHHВ€њ›ЫHЋ€њЮ\Э[H‹€ЫЫќ[ќЋ€]YЫY[ќYМVИЫЫќ[ќ—B€
И——•ИШ[HЫЫ™\ЬЫ™У“HЪ]”УУ€[€\И^XЭ›Ь›X]—€‚€
И	ЮИќЫЫШШ[Ћ€И›[YHЋ€ЏЫЫЫ[YO€‹\™Э[Y[ќИЋ€Л‹‹џ__W‰В€
И€ђ]Z[X›HЫЫО—ћЭЫЫЩЭZY_H‹€B€ЫX[—Ы\ЩЬИHЧB€›Ь€H[€]YЫY[ќY‚€Y€VИњ›ЫH—HOHќЫЫЋ‚€ЫX[—Ы\ЩЬЛ\[™
Ињ›ЫHЋ€ќ\Щ\€‹ЫЫќ[ќЋ€€•ЫЫ™\Э[€ЫVЙШЫЫќ[ќ	Ч_HџJB€[Y€VИњ›ЫH—HOH\ЬЪ\Э[ќ€[™›ЭK™Щ]
ЫЫќ[ќЉN‚€ЫX[—Ы\ЩЬЛ\[™
Ињ›ЫHЋ€\ЬЪ\Э[ќ‹ЫЫќ[ќЋ€њЫЫ‹™[\КK™Щ]
ќЫЫШШ[И‹ЧJJ_JB€[ЩN‚€ЫX[—Ы\ЩЬЛ\[™
Ињ›ЫHЋ€VИњ›ЫH—KЫЫќ[ќЋ€VИЫЫќ[ќ—HЬ€€џJB‚€™\ЬHЪЬЬЭЬ™]ћJ€Ъ]Э\›€XY\њПZXY\њЛ€њЫЫЏ^И›[Щ[Ћ€[Щ[›Y\ЬШYЩ\ИЋ€ЫX[—Ы\ЩЬЛќ[\\]\™HЋ€ЊЯK€[Y[Э]MK€
B€™\ЬњZ\ЩWЩ›Ь—ЬЭ]\К
B€^H^XЭЭ^Щњ›ЫWЬ™\ЬЫњЩJ™\Ь
B€ИHЬ\њЩWЬ›Ы\ЭЫЫШШ[
^ЫЫЬШЪ[X\КB€Y€О‚€™]\›€T™\ЬЫњЩJ^H€‹ЫЫШШ[ПVЭЧJB€™]\›€T™\ЬЫњЩJ^]^ЫЫШШ[ПVЧJB