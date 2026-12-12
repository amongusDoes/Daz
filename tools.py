import difflib
import json
import logging
import mimetypes
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any
from urllib.parse import quote, unquote, urlparse

import requests
from bs4 import BeautifulSoup
from requests.adapters import HTTPAdapter

from config import Config
from llm_client import probe_endpoint
from memory import MemoryStore

_THREAD_LOCAL = threading.local()
logger = logging.getLogger("Daz.tools")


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


DANGEROUS_PATTERNS = [
    r"\brm\s+(-[a-zA-Z]*r[a-zA-Z]*f|-[a-zA-Z]*f[a-zA-Z]*r|--recursive)\b",
    r"\bmkfs\b",
    r"\bdd\s+if=",
    r"\bshutdown\b",
    r"\breboot\b",
    r"\bpoweroff\b",
    r"\bsudo\b",
    r":\(\)\s*\{\s*:\|:\s*&\s*\}\s*;:",
    r"\bchmod\s+-R\s+777\s+/",
    r"\bchown\s+-R\b",
]


def is_dangerous_command(command: str) -> str | None:
    for pattern in DANGEROUS_PATTERNS:
        if re.search(pattern, command):
            return pattern
    return None


def get_environment_profile(workspace_dir: Path, base_dir: Path) -> dict[str, Any]:
    tools_to_check = [
        "python3",
        "pip",
        "git",
        "node",
        "npm",
        "docker",
        "curl",
        "wget",
        "ffmpeg",
        "sqlite3",
        "rg",
        "jq",
    ]
    available_tools = [t for t in tools_to_check if shutil.which(t)]
    disk = shutil.disk_usage(workspace_dir)
    return {
        "os": platform.system(),
        "os_release": platform.release(),
        "machine": platform.machine(),
        "python_version": sys.version.split()[0],
        "bot_code_dir": str(base_dir),
        "workspace_dir": str(workspace_dir),
        "cpu_count": os.cpu_count(),
        "disk_free_gb": round(disk.free / (1024**3), 2),
        "available_cli_tools": available_tools,
    }


def _to_unicode_bold(text: str) -> str:
    out = []
    for ch in text:
        o = ord(ch)
        if 65 <= o <= 90:
            out.append(chr(0x1D400 + (o - 65)))
        elif 97 <= o <= 122:
            out.append(chr(0x1D41A + (o - 97)))
        elif 48 <= o <= 57:
            out.append(chr(0x1D7CE + (o - 48)))
        else:
            out.append(ch)
    return "".join(out)


class AgentToolbox:
    """Tools for Daz: code execution, dynamic Telegram Bot API, images, Cactus Mirage, saved APIs, learning, and AI APIs."""

    def __init__(self, config: Config, memory: MemoryStore) -> None:
        self.config = config
        self.memory = memory
        self._turn_state = threading.local()
        self._tg_api_html_cache: str | None = None
        self._tg_api_methods_cache: list[str] | None = None
        self._mirage: Any = None
        self._mirage_lock = threading.Lock()
        self._whistle: Any = None
        self._whistle_lock = threading.Lock()
        self._sherpa: Any = None
        self._sherpa_lock = threading.Lock()
        self._sherpa_model_dir = self.config.workspace_dir / ".models" / "sherpa-onnx-moonshine-tiny-en-int8"

    @property
    def pending_files(self) -> list[dict[str, str]]:
        files = getattr(self._turn_state, "pending_files", None)
        if files is None:
            files = []
            self._turn_state.pending_files = files
        return files

    @property
    def restart_requested(self) -> bool:
        return bool(getattr(self._turn_state, "restart_requested", False))

    @restart_requested.setter
    def restart_requested(self, value: bool) -> None:
        self._turn_state.restart_requested = value

    @property
    def turn_media_path(self) -> str:
        return str(getattr(self._turn_state, "turn_media_path", "") or "")

    def set_turn_media(self, path: str) -> None:
        self._turn_state.turn_media_path = (path or "").strip()

    def reset_turn_state(self) -> None:
        self._turn_state.pending_files = []
        self._turn_state.restart_requested = False
        self._turn_state.turn_media_path = ""

    def _resolve_path(self, raw_path: str) -> Path:
        p = Path(raw_path).expanduser()
        if not p.is_absolute():
            p = self.config.workspace_dir / p
        return p.resolve()

    def _find_existing_file(self, value: str) -> Path | None:
        if not value or len(value) > 512 or value.startswith(("http://", "https://", "attach://")):
            return None
        candidate = Path(value).expanduser()
        if candidate.is_file():
            return candidate.resolve()
        ws_candidate = (self.config.workspace_dir / value).resolve()
        if ws_candidate.is_file():
            return ws_candidate
        return None

    def _ensure_jpg_if_needed(self, fpath: Path) -> Path:
        """Convert non-JPG image to JPG for Telegram APIs like setMyProfilePhoto that require .jpg."""
        if fpath.suffix.lower() in {".jpg", ".jpeg"}:
            return fpath
        try:
            from PIL import Image

            out_path = fpath.with_suffix(".jpg")
            with Image.open(fpath) as img:
                img.convert("RGB").save(out_path, format="JPEG", quality=92)
            return out_path
        except Exception:
            return fpath

    def _prepare_telegram_multipart(
        self,
        params: dict[str, Any],
        require_jpg_images: bool = False,
    ) -> tuple[dict[str, Any], dict[str, Any], list[Any]]:
        """Detect local file paths anywhere in params and convert to Telegram multipart upload."""
        opened_handles: list[Any] = []
        files: dict[str, Any] = {}
        counter = 0

        def _transform(val: Any, top_key: str | None = None) -> Any:
            nonlocal counter
            if isinstance(val, str):
                fpath = self._find_existing_file(val)
                if fpath is not None:
                    if require_jpg_images:
                        fpath = self._ensure_jpg_if_needed(fpath)
                    fh = fpath.open("rb")
                    opened_handles.append(fh)
                    if top_key is not None:
                        files[top_key] = (fpath.name, fh)
                        return None
                    attach_key = f"file_{counter}"
                    counter += 1
                    files[attach_key] = (fpath.name, fh)
                    return f"attach://{attach_key}"
                return val
            if isinstance(val, dict):
                return {k: _transform(v) for k, v in val.items()}
            if isinstance(val, list):
                return [_transform(item) for item in val]
            return val

        data: dict[str, Any] = {}
        for k, v in params.items():
            transformed = _transform(v, top_key=k if isinstance(v, str) else None)
            if transformed is None:
                continue
            if isinstance(transformed, (dict, list)):
                data[k] = json.dumps(transformed, ensure_ascii=False)
            elif isinstance(transformed, bool):
                data[k] = "true" if transformed else "false"
            else:
                data[k] = str(transformed)
        return data, files, opened_handles

    def inspect_environment(self) -> dict[str, Any]:
        return get_environment_profile(self.config.workspace_dir, self.config.base_dir)

    def _fetch_tg_api_docs(self) -> tuple[str, list[str]]:
        if self._tg_api_html_cache is not None and self._tg_api_methods_cache is not None:
            return self._tg_api_html_cache, self._tg_api_methods_cache
        resp = _get_http().get(
            "https://core.telegram.org/bots/api",
            timeout=6,
            headers={"User-Agent": "DazAIAgent/1.0"},
        )
        resp.raise_for_status()
        html = resp.text
        soup = BeautifulSoup(html, "html.parser")
        methods: list[str] = []
        for h4 in soup.find_all("h4"):
            txt = h4.get_text(strip=True)
            if re.fullmatch(r"[a-z][A-Za-z0-9]+", txt):
                methods.append(txt)
        self._tg_api_html_cache = html
        self._tg_api_methods_cache = methods
        return html, methods

    def _suggest_tg_api_help(self, attempted_method: str, error_code: int | None) -> dict[str, Any]:
        try:
            html, methods = self._fetch_tg_api_docs()
        except Exception:
            return {}
        if error_code == 404:
            norm = re.sub(r"[\s_-]+", "", attempted_method).lower()
            tokens = [t for t in re.split(r"[\s_-]+|(?=[A-Z])", attempted_method) if len(t) >= 2]
            scored: list[str] = []
            for m in methods:
                ml = m.lower()
                if all(t.lower() in ml for t in tokens):
                    scored.append(m)
            close = difflib.get_close_matches(norm, [m.lower() for m in methods], n=8, cutoff=0.45)
            for c in close:
                for m in methods:
                    if m.lower() == c and m not in scored:
                        scored.append(m)
            return {"suggested_methods": scored[:10], "docs_url": "https://core.telegram.org/bots/api"}
        if error_code == 400:
            soup = BeautifulSoup(html, "html.parser")
            for h4 in soup.find_all("h4"):
                if h4.get_text(strip=True).lower() == attempted_method.lower():
                    table = h4.find_next_sibling("table")
                    if table:
                        rows = []
                        for tr in table.find_all("tr")[1:12]:
                            cols = [td.get_text(" ", strip=True) for td in tr.find_all("td")]
                            if cols:
                                rows.append(" | ".join(cols[:3]))
                        if rows:
                            return {"expected_params": rows}
                    break
        return {}

    def _tg_post_with_retry(
        self,
        url: str,
        raw_params: dict[str, Any],
        require_jpg_images: bool = False,
    ) -> dict[str, Any]:
        last_exc: Exception | None = None
        for attempt in range(2):
            opened_handles: list[Any] = []
            try:
                data, files, opened_handles = self._prepare_telegram_multipart(
                    raw_params,
                    require_jpg_images=require_jpg_images,
                )
                sess = _get_http()
                if files:
                    resp = sess.post(url, data=data, files=files, timeout=30).json()
                else:
                    resp = sess.post(url, json=raw_params, timeout=20).json()
                return resp
            except requests.ConnectionError as exc:
                last_exc = exc
                _reset_http()
                if attempt == 0:
                    continue
                raise
            finally:
                for fh in opened_handles:
                    try:
                        fh.close()
                    except Exception:
                        pass
        if last_exc:
            raise last_exc
        raise RuntimeError("Telegram request failed")

    def telegram_api(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        """Call ANY Telegram Bot API method (JSON or multipart file upload), verify resp['ok'] == True."""
        clean_method = method.strip().lstrip("/")
        if not clean_method:
            return {"ok": False, "description": "Telegram API method name is required."}
        if clean_method.lower() == "deletemyprofilephoto":
            clean_method = "removeMyProfilePhoto"
        url = f"https://api.telegram.org/bot{self.config.telegram_bot_token}/{clean_method}"
        raw_params = dict(params or {})
        ml = clean_method.lower()
        require_jpg = ml == "setmyprofilephoto"
        if ml in {"setchattitle", "setmyname"}:
            tkey = "title" if ml == "setchattitle" else "name"
            if isinstance(raw_params.get(tkey), str) and "**" in raw_params[tkey]:
                raw_params[tkey] = re.sub(r"\*\*(.+?)\*\*", lambda m: _to_unicode_bold(m.group(1)), raw_params[tkey])

        media_key_map = {
            "sendphoto": "photo",
            "setchatphoto": "photo",
            "setmyprofilephoto": "photo",
            "senddocument": "document",
            "sendvideo": "video",
            "sendanimation": "animation",
        }
        if ml in media_key_map:
            mkey = media_key_map[ml]
            if not raw_params.get(mkey):
                for alias in ("path", "file", "image", "photo_path", "local_path", "file_path", "image_path", "filepath", "filename", "file_name", "input_file", "url", "file_id", "media"):
                    if raw_params.get(alias):
                        raw_params[mkey] = raw_params.pop(alias)
                        break
            val = raw_params.get(mkey)
            if isinstance(val, dict) and mkey == "photo":
                if ml == "setmyprofilephoto" and val.get("photo"):
                    val = val.get("photo")
                else:
                    fid = val.get("big_file_id") or val.get("small_file_id") or val.get("file_id")
                    if isinstance(fid, str) and fid:
                        raw_params[mkey] = fid
                        val = fid
            if ml in {"setchatphoto", "setmyprofilephoto"} and isinstance(val, str) and val.startswith(("http://", "https://")):
                fetched = self.fetch_image(val)
                if fetched.get("path"):
                    raw_params[mkey] = fetched["path"]
                    val = fetched["path"]
            if ml in {"setchatphoto", "setmyprofilephoto", "sendphoto"}:
                if (not isinstance(val, str) or not val.strip() or (ml in {"setchatphoto", "setmyprofilephoto"} and self._find_existing_file(val) is None)) and self.turn_media_path:
                    if self._find_existing_file(self.turn_media_path) is not None:
                        val = self.turn_media_path
                        raw_params[mkey] = val
                elif ml in {"setchatphoto", "setmyprofilephoto"} and isinstance(val, str) and val.strip() and self._find_existing_file(val) is None and not val.startswith(("http://", "https://")):
                    dl = self.telegram_api("getFile", {"file_id": val.strip()})
                    if dl.get("ok") and dl.get("local_path"):
                        val = dl["local_path"]
                        raw_params[mkey] = val
            if ml == "setmyprofilephoto" and isinstance(val, str) and val:
                raw_params[mkey] = {"type": "static", "photo": val}

        try:
            resp = self._tg_post_with_retry(url, raw_params, require_jpg_images=require_jpg)
            logger.info("Telegram API %s response: %s", clean_method, json.dumps(resp, ensure_ascii=False))
        except Exception as exc:
            logger.exception("Telegram API %s request error", clean_method)
            return {"ok": False, "description": str(exc)}

        if not isinstance(resp, dict) or resp.get("ok") is not True:
            desc = str(resp.get("description") or "") if isinstance(resp, dict) else ""
            if (
                "inputfile" in desc.lower()
                and clean_method.lower() in {"sendphoto", "senddocument", "sendvideo", "sendanimation"}
            ):
                media_key = {"sendphoto": "photo", "senddocument": "document", "sendvideo": "video", "sendanimation": "animation"}[clean_method.lower()]
                fid = raw_params.get(media_key)
                if isinstance(fid, str) and fid and not fid.startswith(("http://", "https://")) and not self._find_existing_file(fid):
                    dl = self.telegram_api("getFile", {"file_id": fid})
                    if dl.get("ok") and dl.get("local_path"):
                        retry_params = dict(raw_params)
                        retry_params[media_key] = dl["local_path"]
                        return self.telegram_api(clean_method, retry_params)

            err = dict(resp) if isinstance(resp, dict) else {"ok": False, "description": str(resp)}
            err.setdefault("ok", False)
            desc_low = str(err.get("description") or "").lower()
            if err.get("error_code") == 403 or any(
                k in desc_low for k in ("not enough rights", "administrator", "admin", "permission", "forbidden", "chat_admin_required")
            ):
                err["permission_issue"] = True
                err["hint"] = "Missing Telegram permission or admin right. Tell the user clearly which permission is needed."
            extra = self._suggest_tg_api_help(clean_method, err.get("error_code"))
            if extra:
                err.update(extra)
            cid_log = int(raw_params.get("chat_id") or 0) if str(raw_params.get("chat_id") or "").lstrip("-").isdigit() else 0
            self.memory.log_activity(
                chat_id=cid_log,
                action_type="telegram_api_error",
                summary=f"Telegram {clean_method} failed: {err.get('description', 'error')}",
                details={"method": clean_method, "error_code": err.get("error_code"), "permission_issue": bool(err.get("permission_issue"))},
                source="telegram_api",
            )
            return err

        out: dict[str, Any] = {"ok": True, "method": clean_method}
        if clean_method.lower() == "setmyname":
            me_url = f"https://api.telegram.org/bot{self.config.telegram_bot_token}/getMe"
            try:
                me_resp = self._tg_post_with_retry(me_url, {})
                logger.info("Telegram API getMe (verify setMyName) response: %s", json.dumps(me_resp, ensure_ascii=False))
                out["getMe_response"] = me_resp
                if isinstance(me_resp, dict) and me_resp.get("ok") is True:
                    out["verified_name"] = me_resp.get("result", {}).get("first_name", "")
            except Exception as exc:
                logger.exception("Telegram API getMe verification error")
                out["getMe_error"] = str(exc)
        elif clean_method.lower() == "getchat":
            photo_obj = (resp.get("result") or {}).get("photo")
            if isinstance(photo_obj, dict):
                fid = photo_obj.get("big_file_id") or photo_obj.get("small_file_id")
                if isinstance(fid, str) and fid:
                    dl = self.telegram_api("getFile", {"file_id": fid})
                    if dl.get("ok") and dl.get("local_path"):
                        out["photo_local_path"] = dl["local_path"]
                        out["photo_filename"] = dl.get("filename", "")
        elif clean_method.lower() == "getfile":
            file_path = (resp.get("result") or {}).get("file_path")
            if file_path:
                try:
                    dl_url = f"https://api.telegram.org/file/bot{self.config.telegram_bot_token}/{file_path}"
                    dl_resp = _get_http().get(dl_url, timeout=20)
                    dl_resp.raise_for_status()
                    local_name = Path(file_path).name or "telegram_file"
                    target = self._resolve_path(local_name)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(dl_resp.content)
                    out["local_path"] = str(target)
                    out["filename"] = target.name
                except Exception as exc:
                    out["download_error"] = str(exc)
        if not clean_method.lower().startswith(("get", "send")):
            cid_log = int(raw_params.get("chat_id") or 0) if str(raw_params.get("chat_id") or "").lstrip("-").isdigit() else 0
            self.memory.log_activity(
                chat_id=cid_log,
                action_type="telegram_api_success",
                summary=f"Executed Telegram {clean_method}",
                details={"method": clean_method, "chat_id": cid_log},
                source="telegram_api",
            )
        out["telegram_response"] = resp
        return out

    def fetch_image(self, url: str, filename: str = "") -> dict[str, Any]:
        """Download an image from any URL in any format and save it to the workspace."""
        try:
            resp = _get_http().get(url, timeout=20, headers={"User-Agent": "DazAIAgent/1.0"}, stream=True)
            resp.raise_for_status()
            content = resp.content
            content_type = resp.headers.get("content-type", "").split(";")[0].strip().lower()

            chosen_name = filename.strip()
            if not chosen_name:
                cd = resp.headers.get("content-disposition", "")
                cd_match = re.search(r'filename="?([^";]+)"?', cd)
                if cd_match:
                    chosen_name = cd_match.group(1).strip()
                else:
                    url_path = Path(unquote(urlparse(resp.url).path))
                    chosen_name = url_path.name or "fetched_image"

            if "." not in Path(chosen_name).name:
                ext = mimetypes.guess_extension(content_type) if content_type else None
                if ext == ".jpe":
                    ext = ".jpg"
                if not ext:
                    try:
                        import io
                        from PIL import Image
                        with Image.open(io.BytesIO(content)) as img:
                            if img.format:
                                ext = f".{img.format.lower()}"
                    except Exception:
                        ext = ".png"
                chosen_name = f"{chosen_name}{ext or '.png'}"

            target = self._resolve_path(Path(chosen_name).name)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content)
            return {
                "status": "saved",
                "filename": target.name,
                "path": str(target),
                "content_type": content_type or "unknown",
                "bytes": len(content),
            }
        except Exception as exc:
            return {"error": str(exc)}

    def warmup_mirage(self) -> None:
        """Pre-load sherpa-onnx, Cactus Mirage, and Whistle weights in the background so first media calls are fast."""
        try:
            t0 = time.perf_counter()
            self._ensure_sherpa_recognizer()
            logger.info("sherpa-onnx Moonshine warmed up in %.1f ms", (time.perf_counter() - t0) * 1000)
        except Exception as exc:
            logger.warning("sherpa-onnx background warmup skipped: %s", exc)
        with self._mirage_lock:
            if self._mirage is None:
                try:
                    t0 = time.perf_counter()
                    import cactus

                    self._mirage = cactus.Mirage()
                    logger.info("Cactus Mirage warmed up in %.1f ms", (time.perf_counter() - t0) * 1000)
                except Exception as exc:
                    logger.warning("Mirage background warmup skipped: %s", exc)
        with self._whistle_lock:
            if self._whistle is None:
                try:
                    t0 = time.perf_counter()
                    import cactus

                    if hasattr(cactus, "Whistle"):
                        self._whistle = cactus.Whistle()
                        logger.info("Cactus Whistle warmed up in %.1f ms", (time.perf_counter() - t0) * 1000)
                except Exception as exc:
                    logger.warning("Whistle background warmup skipped: %s", exc)

    def _format_mirage_output(self, raw: Any, runtime_ms: float) -> dict[str, Any]:
        """Distill Mirage's structured JSON into a compact, AI-ready record without heavy masks/bboxes."""
        if not isinstance(raw, dict):
            text = str(raw).strip()
            return {
                "status": "ok",
                "runtime_ms": runtime_ms,
                "summary": text,
                "scene": text,
                "objects": [],
                "text_ocr": [],
                "relations": [],
                "events": [],
            }

        scene = str(
            raw.get("description")
            or raw.get("scene")
            or raw.get("caption")
            or ""
        ).strip()

        id_to_name: dict[Any, str] = {}
        clean_objects: list[str] = []
        raw_objects = raw.get("objects") or []
        if isinstance(raw_objects, list):
            for obj in raw_objects[:25]:
                if isinstance(obj, str):
                    clean_objects.append(obj.strip())
                elif isinstance(obj, dict):
                    name = str(obj.get("name") or obj.get("label") or obj.get("class") or "object").strip()
                    oid = obj.get("id")
                    if oid is not None and oid not in id_to_name:
                        id_to_name[oid] = name
                    attrs = obj.get("attributes") or obj.get("properties") or []
                    if isinstance(attrs, list):
                        attr_str = ", ".join(str(a).strip() for a in attrs if str(a).strip())
                    elif isinstance(attrs, str):
                        attr_str = attrs.strip()
                    else:
                        attr_str = ""
                    entry = f"{name} ({attr_str})" if attr_str else name
                    if entry not in clean_objects:
                        clean_objects.append(entry)

        text_lines: list[str] = []
        raw_text = raw.get("text") or raw.get("ocr") or []
        if isinstance(raw_text, str) and raw_text.strip():
            text_lines.append(raw_text.strip())
        elif isinstance(raw_text, list):
            dict_items = [t for t in raw_text if isinstance(t, dict)]
            if dict_items and all(isinstance(t.get("bbox"), (list, tuple)) and len(t["bbox"]) >= 2 for t in dict_items):
                dict_items.sort(key=lambda t: (round(float(t["bbox"][1]) / 40.0), float(t["bbox"][0])))
                for t in dict_items:
                    s = str(t.get("string") or t.get("text") or "").strip()
                    if s and s not in text_lines:
                        text_lines.append(s)
            else:
                for t in raw_text:
                    s = str(t.get("string") or t.get("text") or "").strip() if isinstance(t, dict) else str(t).strip()
                    if s and s not in text_lines:
                        text_lines.append(s)

        def _clean_rel_list(items: Any) -> list[str]:
            out: list[str] = []
            if not isinstance(items, list):
                return out
            for it in items[:15]:
                if isinstance(it, str) and it.strip():
                    out.append(it.strip())
                elif isinstance(it, dict):
                    parts = []
                    for k in ("subject", "relation", "predicate", "object", "description", "text", "event"):
                        v = it.get(k)
                        if v is not None:
                            if v in id_to_name:
                                v = id_to_name[v]
                            parts.append(str(v).strip())
                    joined = " ".join(p for p in parts if p)
                    if joined:
                        out.append(joined)
            return out

        clean_relations = _clean_rel_list(raw.get("relations"))
        clean_events = _clean_rel_list(raw.get("events"))
        reasoning = str(raw.get("reasoning") or "").strip()

        summary_parts: list[str] = []
        if scene:
            summary_parts.append(f"Scene: {scene}")
        if clean_objects:
            summary_parts.append("Objects: " + ", ".join(clean_objects))
        if text_lines:
            summary_parts.append("Text (OCR): " + " | ".join(text_lines))
        if clean_relations:
            summary_parts.append("Relations: " + "; ".join(clean_relations))
        if clean_events:
            summary_parts.append("Events: " + "; ".join(clean_events))
        if reasoning and not scene:
            summary_parts.append(f"Notes: {reasoning}")
        if not summary_parts:
            summary_parts.append(json.dumps(raw, ensure_ascii=False)[:1200])

        return {
            "status": "ok",
            "runtime_ms": runtime_ms,
            "summary": "\n".join(summary_parts),
            "scene": scene,
            "objects": clean_objects,
            "text_ocr": text_lines,
            "relations": clean_relations,
            "events": clean_events,
        }

    @staticmethod
    def _rgb_to_color_name(r: float, g: float, b: float) -> str:
        """Map an RGB triplet to a concise human-readable color name."""
        mx = max(r, g, b)
        mn = min(r, g, b)
        diff = mx - mn
        if mx < 40:
            return "black"
        if mn > 215 and diff < 25:
            return "white"
        if diff < 25:
            return "dark gray" if mx < 120 else "gray"
        # Hue-based classification
        if r >= g and r >= b:
            if g > 170 and b < 90:
                return "yellow"
            if g > 95 and b < 80:
                return "orange"
            if b > 140 and g < 110:
                return "pink" if mx > 190 else "purple"
            if mx < 140 and g > 40 and b < 50:
                return "brown"
            return "red"
        if g >= r and g >= b:
            if r > 170 and b < 90:
                return "yellow"
            if b > 150 and r < 90:
                return "cyan"
            return "green"
        # b is max
        if r > 110 and g < 110:
            return "purple"
        if g > 165 and r < 90:
            return "cyan"
        return "blue"

    def _analyze_image_layout(self, rgb_img: Any) -> dict[str, Any]:
        """Fast (<5ms) deterministic color & layout analysis via Pillow."""
        from PIL import ImageStat

        w, h = rgb_img.size
        top = rgb_img.crop((0, 0, w, max(1, h // 2)))
        bot = rgb_img.crop((0, max(0, h // 2), w, h))
        st_all = ImageStat.Stat(rgb_img)
        st_top = ImageStat.Stat(top)
        st_bot = ImageStat.Stat(bot)

        overall_color = self._rgb_to_color_name(*st_all.mean[:3])
        top_color = self._rgb_to_color_name(*st_top.mean[:3])
        bot_color = self._rgb_to_color_name(*st_bot.mean[:3])

        top_solid = max(st_top.stddev[:3]) < 22.0
        bot_solid = max(st_bot.stddev[:3]) < 22.0
        is_solid_split = top_solid and bot_solid

        if is_solid_split and top_color == bot_color:
            desc = f"Solid {overall_color} image ({w}x{h})."
        elif is_solid_split:
            desc = f"Split-color graphic ({w}x{h}): top half is {top_color}, bottom half is {bot_color}."
        else:
            desc = f"Image size {w}x{h}; top region mostly {top_color}, bottom region mostly {bot_color}."

        return {
            "width": w,
            "height": h,
            "overall_color": overall_color,
            "top_color": top_color,
            "bot_color": bot_color,
            "is_solid_split": is_solid_split,
            "color_layout": desc,
        }

    def understand_image(
        self,
        path: str,
        sections: list[str] | str | None = None,
        schema: dict[str, Any] | None = None,
        language: str = "en",
    ) -> dict[str, Any]:
        """Analyze an image locally using Cactus Mirage (scene, objects, OCR text, relations, or structured extract)."""
        target = self._resolve_path(path)
        if not target.exists() or not target.is_file():
            return {"error": f"Image not found: {target}"}
        try:
            import cactus
        except Exception as exc:
            return {"error": f"cactus-compute is not available: {exc}"}

        img_input: Any = str(target)
        layout_info: dict[str, Any] = {}
        try:
            from PIL import Image

            with Image.open(target) as pil_img:
                rgb = pil_img.convert("RGB")
                if max(rgb.size) > 640:
                    rgb.thumbnail((640, 640))
                layout_info = self._analyze_image_layout(rgb)
                img_input = rgb
        except Exception:
            pass

        valid_sections = {"description", "objects", "text", "relations", "events"}

        with self._mirage_lock:
            try:
                if self._mirage is None:
                    self._mirage = cactus.Mirage()

                t0 = time.perf_counter()
                valid_schema = (
                    isinstance(schema, dict)
                    and bool(schema)
                    and all(isinstance(v, dict) for v in schema.values())
                )
                if valid_schema:
                    try:
                        result = self._mirage.extract(img_input, schema)
                        runtime_ms = round((time.perf_counter() - t0) * 1000, 1)
                        logger.info("Mirage extract on %s took %.1f ms", target.name, runtime_ms)
                        return {"status": "ok", "path": str(target), "runtime_ms": runtime_ms, "extracted": result}
                    except Exception as extract_exc:
                        logger.warning("Mirage extract failed (%s), falling back to describe()", extract_exc)

                kwargs: dict[str, Any] = {}
                if isinstance(sections, str):
                    sections = [s.strip() for s in sections.split(",") if s.strip()]
                if isinstance(sections, list):
                    filtered = [str(s).strip().lower() for s in sections if str(s).strip().lower() in valid_sections]
                    if filtered:
                        kwargs["sections"] = filtered
                if language and language != "en":
                    kwargs["language"] = language

                try:
                    result = self._mirage.describe(img_input, **kwargs)
                except Exception as opt_exc:
                    if kwargs:
                        logger.warning("Mirage describe(%s) failed (%s), retrying with default options", kwargs, opt_exc)
                        result = self._mirage.describe(img_input)
                    else:
                        raise

                runtime_ms = round((time.perf_counter() - t0) * 1000, 1)
                logger.info("Mirage describe on %s took %.1f ms", target.name, runtime_ms)
                formatted = self._format_mirage_output(result, runtime_ms)
                formatted["path"] = str(target)
                if layout_info:
                    formatted["color_layout"] = layout_info["color_layout"]
                    if layout_info.get("is_solid_split") and not formatted.get("text_ocr"):
                        formatted["scene"] = layout_info["color_layout"]
                        formatted["summary"] = layout_info["color_layout"]
                    else:
                        formatted["summary"] = f"{layout_info['color_layout']}\n{formatted.get('summary', '')}".strip()
                return formatted
            except Exception as exc:
                logger.exception("Mirage image understanding error")
                return {"error": f"Mirage failed on {target.name}: {exc}"}

    @staticmethod
    def _audio_to_16k_wav(target: Path) -> tuple[Path, bool]:
        """Ensure audio is 16 kHz mono 16-bit PCM WAV for Cactus Whistle."""
        import tempfile
        import wave

        if target.suffix.lower() == ".wav":
            try:
                with wave.open(str(target), "rb") as wf:
                    if wf.getnchannels() == 1 and wf.getsampwidth() == 2 and wf.getframerate() == 16000:
                        return target, False
            except Exception:
                pass

        fd, tmp_name = tempfile.mkstemp(prefix="whistle_", suffix=".wav")
        os.close(fd)
        tmp_path = Path(tmp_name)

        try:
            import av  # type: ignore

            resampler = av.AudioResampler(format="s16", layout="mono", rate=16000)
            with wave.open(str(tmp_path), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(16000)
                with av.open(str(target)) as container:
                    audio_stream = next((s for s in container.streams if s.type == "audio"), None)
                    if audio_stream is None:
                        raise RuntimeError("No audio stream found in file")
                    for frame in container.decode(audio_stream):
                        for resampled in resampler.resample(frame):
                            wf.writeframes(resampled.to_ndarray().tobytes())
                    for resampled in resampler.resample(None):
                        wf.writeframes(resampled.to_ndarray().tobytes())
                    # Append 0.15s trailing silence so Whistle doesn't clip final syllables
                    wf.writeframes(b"\x00\x00" * 2400)
            return tmp_path, True
        except ImportError:
            pass
        except Exception as av_exc:
            logger.warning("PyAV audio conversion failed (%s), trying ffmpeg fallback", av_exc)

        proc = subprocess.run(
            ["ffmpeg", "-y", "-i", str(target), "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", str(tmp_path)],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if proc.returncode != 0:
            tmp_path.unlink(missing_ok=True)
            raise RuntimeError(f"Audio conversion to 16kHz WAV failed: {proc.stderr[-300:]}")
        return tmp_path, True

    def _ensure_sherpa_recognizer(self) -> Any:
        """Download (if needed) and load sherpa-onnx Moonshine Tiny EN INT8 recognizer."""
        with self._sherpa_lock:
            if self._sherpa is not None:
                return self._sherpa

            import sherpa_onnx  # type: ignore

            model_dir = self._sherpa_model_dir
            required = [
                "preprocess.onnx",
                "encode.int8.onnx",
                "uncached_decode.int8.onnx",
                "cached_decode.int8.onnx",
                "tokens.txt",
            ]
            if not all((model_dir / fname).is_file() for fname in required):
                import tarfile
                import tempfile
                import urllib.request

                url = "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-moonshine-tiny-en-int8.tar.bz2"
                model_dir.parent.mkdir(parents=True, exist_ok=True)
                fd, tmp_tar = tempfile.mkstemp(prefix="sherpa_moonshine_", suffix=".tar.bz2")
                os.close(fd)
                try:
                    logger.info("Downloading sherpa-onnx Moonshine model from %s", url)
                    with urllib.request.urlopen(url, timeout=90) as resp, open(tmp_tar, "wb") as out_f:
                        out_f.write(resp.read())
                    with tarfile.open(tmp_tar, "r:bz2") as tf:
                        tf.extractall(path=model_dir.parent)
                finally:
                    Path(tmp_tar).unlink(missing_ok=True)

            if not all((model_dir / fname).is_file() for fname in required):
                raise RuntimeError(f"sherpa-onnx model files missing in {model_dir}")

            self._sherpa = sherpa_onnx.OfflineRecognizer.from_moonshine(
                preprocessor=str(model_dir / "preprocess.onnx"),
                encoder=str(model_dir / "encode.int8.onnx"),
                uncached_decoder=str(model_dir / "uncached_decode.int8.onnx"),
                cached_decoder=str(model_dir / "cached_decode.int8.onnx"),
                tokens=str(model_dir / "tokens.txt"),
                num_threads=min(4, os.cpu_count() or 2),
                decoding_method="greedy_search",
                provider="cpu",
            )
            return self._sherpa

    def _audio_to_16k_float32(self, target: Path) -> Any:
        """Decode audio directly to 16 kHz mono float32 numpy array in memory."""
        import numpy as np  # type: ignore

        try:
            import av  # type: ignore

            resampler = av.AudioResampler(format="s16", layout="mono", rate=16000)
            chunks = []
            with av.open(str(target)) as container:
                audio_stream = next((s for s in container.streams if s.type == "audio"), None)
                if audio_stream is None:
                    raise RuntimeError("No audio stream found in file")
                for frame in container.decode(audio_stream):
                    for resampled in resampler.resample(frame):
                        chunks.append(resampled.to_ndarray().reshape(-1))
                for resampled in resampler.resample(None):
                    chunks.append(resampled.to_ndarray().reshape(-1))
            if not chunks:
                return np.zeros(0, dtype=np.float32)
            pcm = np.concatenate(chunks).astype(np.float32) / 32768.0
            pad = np.zeros(2400, dtype=np.float32)  # 0.15s trailing silence
            return np.concatenate([pcm, pad])
        except Exception as av_exc:
            logger.warning("In-memory PyAV decode failed (%s), falling back to WAV conversion", av_exc)

        import wave

        wav_path, should_cleanup = self._audio_to_16k_wav(target)
        try:
            with wave.open(str(wav_path), "rb") as wf:
                raw = wf.readframes(wf.getnframes())
            pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
            return pcm
        finally:
            if should_cleanup:
                wav_path.unlink(missing_ok=True)

    def understand_audio(
        self,
        path: str = "",
        prompt: str = "Transcribe this audio accurately and summarize what is being asked or said.",
    ) -> dict[str, Any]:
        """Transcribe a voice note or audio file locally on CPU using sherpa-onnx (primary) with Cactus Whistle fallback."""
        raw_path = (path or "").strip() or self._turn_media_path
        if not raw_path:
            return {"error": "No audio file path provided."}
        target = self._resolve_path(raw_path)
        if not target.exists() or not target.is_file():
            return {"error": f"Audio file not found: {target}"}

        sherpa_err = ""
        try:
            t0 = time.perf_counter()
            samples = self._audio_to_16k_float32(target)
            if len(samples) > 0:
                recognizer = self._ensure_sherpa_recognizer()
                with self._sherpa_lock:
                    stream = recognizer.create_stream()
                    stream.accept_waveform(16000, samples)
                    recognizer.decode_stream(stream)
                    transcript = str(getattr(stream.result, "text", "") or "").strip()
                runtime_ms = round((time.perf_counter() - t0) * 1000, 1)
                if transcript:
                    logger.info("sherpa-onnx Moonshine on %s took %.1f ms", target.name, runtime_ms)
                    return {
                        "status": "ok",
                        "engine": "sherpa-onnx-moonshine",
                        "path": str(target),
                        "transcript": transcript,
                        "language": "en",
                        "runtime_ms": runtime_ms,
                    }
                sherpa_err = "empty transcript"
        except Exception as exc:
            sherpa_err = str(exc)
            logger.warning("sherpa-onnx transcription failed (%s), falling back to Cactus Whistle", exc)

        # Fallback #2: Cactus Whistle
        try:
            import cactus
        except Exception as exc:
            return {"error": f"sherpa-onnx failed ({sherpa_err}) and cactus-compute is unavailable: {exc}"}

        wav_path: Path | None = None
        should_cleanup = False
        try:
            wav_path, should_cleanup = self._audio_to_16k_wav(target)
            with self._whistle_lock:
                t0 = time.perf_counter()
                if self._whistle is None and hasattr(cactus, "Whistle"):
                    self._whistle = cactus.Whistle()
                if self._whistle is not None and hasattr(self._whistle, "transcribe"):
                    res = self._whistle.transcribe(str(wav_path))
                else:
                    res = cactus.transcribe(str(wav_path))
                runtime_ms = round((time.perf_counter() - t0) * 1000, 1)

            if isinstance(res, dict):
                transcript = str(res.get("text") or res.get("transcript") or "").strip()
                if not transcript and isinstance(res.get("segments"), list):
                    transcript = " ".join(
                        str(seg.get("text") or "").strip()
                        for seg in res["segments"]
                        if isinstance(seg, dict)
                    ).strip()
                language = str(res.get("language") or "").strip()
            else:
                transcript = str(res or "").strip()
                language = ""

            logger.info("Cactus Whistle fallback on %s took %.1f ms (lang=%s)", target.name, runtime_ms, language or "auto")
            out: dict[str, Any] = {
                "status": "ok",
                "engine": "cactus-whistle",
                "path": str(target),
                "transcript": transcript,
                "language": language or "auto",
                "runtime_ms": runtime_ms,
            }
            if sherpa_err:
                out["fallback_from"] = f"sherpa-onnx ({sherpa_err})"
            if not transcript:
                out["note"] = "Audio was silent or contained no detectable speech."
            return out
        except Exception as exc:
            logger.exception("Cactus Whistle audio transcription failed")
            return {"error": f"Audio transcription failed on {target.name} (sherpa: {sherpa_err}; whistle: {exc})"}
        finally:
            if should_cleanup and wav_path is not None:
                try:
                    wav_path.unlink(missing_ok=True)
                except Exception:
                    pass

    def save_api(
        self,
        name: str,
        use_case: str,
        base_url: str,
        http_method: str = "GET",
        params_template: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
        response_hint: str = "",
    ) -> dict[str, Any]:
        """Save any external API endpoint (for images, search, weather, etc.) for a specific use case."""
        clean_name = re.sub(r"[^a-zA-Z0-9_-]+", "_", name.strip()).strip("_").lower() or "custom_api"
        self.memory.upsert_custom_api(
            name=clean_name,
            use_case=use_case,
            base_url=base_url,
            http_method=http_method,
            params_template=params_template,
            headers=headers,
            response_hint=response_hint,
        )
        return {
            "status": "saved",
            "name": clean_name,
            "use_case": use_case.strip(),
            "base_url": base_url.strip(),
            "http_method": http_method.strip().upper() or "GET",
        }

    def list_apis(self, query: str = "") -> dict[str, Any]:
        """List all saved external APIs and their use cases."""
        return {"apis": self.memory.list_custom_apis(query=query)}

    def call_api(
        self,
        name: str,
        params: dict[str, Any] | None = None,
        url_override: str = "",
    ) -> dict[str, Any]:
        """Execute a previously saved external API by name or use case."""
        api = self.memory.get_custom_api(name)
        if not api:
            return {"error": f"Saved API '{name}' not found.", "available": self.memory.list_custom_apis()}

        target_url = (url_override or api["base_url"]).strip()
        try:
            tmpl_params = json.loads(api.get("params_template") or "{}")
        except Exception:
            tmpl_params = {}
        try:
            headers = json.loads(api.get("headers_json") or "{}")
        except Exception:
            headers = {}
        headers.setdefault("User-Agent", "DazAIAgent/1.0")

        merged_params: dict[str, Any] = dict(tmpl_params) if isinstance(tmpl_params, dict) else {}
        if isinstance(params, dict):
            merged_params.update(params)

        used_keys: set[str] = set()
        for k, v in list(merged_params.items()):
            placeholder = f"{{{k}}}"
            if placeholder in target_url:
                target_url = target_url.replace(placeholder, quote(str(v), safe=""))
                used_keys.add(k)
        final_params: dict[str, Any] = {}
        for k, v in merged_params.items():
            if k in used_keys:
                continue
            if isinstance(v, str) and v.startswith("{") and v.endswith("}"):
                ref_key = v[1:-1]
                if params and ref_key in params:
                    final_params[k] = params[ref_key]
                    used_keys.add(ref_key)
                    continue
            final_params[k] = v
        for rk in used_keys:
            final_params.pop(rk, None)

        method = (api.get("http_method") or "GET").upper()
        try:
            sess = _get_http()
            if method == "GET":
                resp = sess.get(target_url, params=final_params or None, headers=headers, timeout=20)
            else:
                resp = sess.request(method, target_url, json=final_params or None, headers=headers, timeout=20)
            resp.raise_for_status()
            self.memory.increment_custom_api_use(api["name"])
            try:
                data: Any = resp.json()
            except ValueError:
                data = resp.text[:10000]
            return {
                "status": "ok",
                "api": api["name"],
                "url": resp.url,
                "status_code": resp.status_code,
                "data": data,
            }
        except Exception as exc:
            return {"error": f"API '{api['name']}' call failed: {exc}", "url": target_url}

    def delete_api(self, name: str) -> dict[str, Any]:
        """Delete a saved external API by name."""
        ok = self.memory.delete_custom_api(name)
        return {"status": "deleted" if ok else "not_found", "name": name}

    def run_shell(self, command: str, timeout: int | None = None) -> dict[str, Any]:
        effective_timeout = min(timeout or self.config.command_timeout, 300)
        try:
            proc = subprocess.run(
                command,
                shell=True,
                cwd=self.config.workspace_dir,
                capture_output=True,
                text=True,
                timeout=effective_timeout,
            )
            return {
                "exit_code": proc.returncode,
                "stdout": proc.stdout[-8000:],
                "stderr": proc.stderr[-4000:],
            }
        except subprocess.TimeoutExpired:
            return {"error": f"Command timed out after {effective_timeout}s"}
        except Exception as exc:
            return {"error": str(exc)}

    def run_python(self, code: str, timeout: int | None = None) -> dict[str, Any]:
        effective_timeout = min(timeout or self.config.command_timeout, 300)
        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                suffix=".py",
                dir=self.config.workspace_dir,
                delete=False,
                encoding="utf-8",
            ) as f:
                f.write(code)
                tmp_path = Path(f.name)

            proc = subprocess.run(
                [sys.executable, str(tmp_path)],
                cwd=self.config.workspace_dir,
                capture_output=True,
                text=True,
                timeout=effective_timeout,
            )
            return {
                "exit_code": proc.returncode,
                "stdout": proc.stdout[-8000:],
                "stderr": proc.stderr[-4000:],
            }
        except subprocess.TimeoutExpired:
            return {"error": f"Python execution timed out after {effective_timeout}s"}
        except Exception as exc:
            return {"error": str(exc)}
        finally:
            if tmp_path and tmp_path.exists():
                tmp_path.unlink(missing_ok=True)

    def read_file(self, path: str, max_chars: int = 12000) -> dict[str, Any]:
        target = self._resolve_path(path)
        if not target.exists():
            return {"error": f"File not found: {target}"}
        if target.is_dir():
            return {"error": f"Path is a directory: {target}"}
        content = target.read_text(encoding="utf-8", errors="replace")
        return {
            "path": str(target),
            "content": content[:max_chars],
            "truncated": len(content) > max_chars,
            "total_chars": len(content),
        }

    def write_file(self, path: str, content: str) -> dict[str, Any]:
        target = self._resolve_path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return {"status": "ok", "path": str(target), "bytes": len(content.encode("utf-8"))}

    def list_directory(self, path: str = ".") -> dict[str, Any]:
        target = self._resolve_path(path)
        if not target.exists() or not target.is_dir():
            return {"error": f"Directory not found: {target}"}
        entries = [
            {
                "name": item.name,
                "type": "dir" if item.is_dir() else "file",
                "size": item.stat().st_size if item.is_file() else None,
            }
            for item in sorted(target.iterdir())
        ]
        return {"path": str(target), "entries": entries[:200]}

    def web_search(self, query: str, max_results: int = 5) -> dict[str, Any]:
        """Search the web via DuckDuckGo HTML/Lite without requiring an API key."""
        q = (query or "").strip()
        if not q:
            return {"error": "Search query is required."}
        headers = {
            "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
        }
        results: list[dict[str, str]] = []
        try:
            resp = _get_http().post(
                "https://html.duckduckgo.com/html/",
                data={"q": q},
                headers=headers,
                timeout=15,
            )
            resp.raise_for_status()
            soup = BeautifulSoup(resp.text, "html.parser")
            for item in soup.select(".result")[: max(1, min(max_results, 10))]:
                a = item.select_one(".result__a")
                snip = item.select_one(".result__snippet")
                if a:
                    results.append({
                        "title": a.get_text(" ", strip=True),
                        "url": a.get("href", ""),
                        "snippet": snip.get_text(" ", strip=True) if snip else "",
                    })
        except Exception as exc:
            return {"error": f"Web search failed: {exc}"}
        if not results:
            return {"query": q, "results": [], "note": "No search results parsed."}
        return {"query": q, "results": results}

    def web_fetch(self, url: str, max_chars: int = 10000) -> dict[str, Any]:
        try:
            resp = _get_http().get(url, timeout=12, headers={"User-Agent": "DazAIAgent/1.0"})
            resp.raise_for_status()
            if "html" in resp.headers.get("content-type", "").lower():
                soup = BeautifulSoup(resp.text, "html.parser")
                for tag in soup(["script", "style", "noscript"]):
                    tag.decompose()
                text = "\n".join(line.strip() for line in soup.get_text().splitlines() if line.strip())
            else:
                text = resp.text
            return {"url": resp.url, "status_code": resp.status_code, "content": text[:max_chars]}
        except Exception as exc:
            return {"error": str(exc)}

    def send_file_to_chat(self, path: str, caption: str = "") -> dict[str, str]:
        target = self._resolve_path(path)
        if not target.exists() or not target.is_file():
            return {
                "error": (
                    f"File not found: {target}. Never guess filenames—if sending a Telegram chat/group photo, "
                    "call telegram_api('getChat', {'chat_id': ...}) first and use its returned photo_local_path."
                )
            }
        self.pending_files.append({"path": str(target), "caption": caption})
        return {"status": "queued", "path": str(target)}

    def remember_fact(self, key: str, value: str) -> dict[str, str]:
        self.memory.remember(key, value)
        return {"status": "saved", "key": key, "value": value}

    def recall_facts(self, key: str | None = None) -> dict[str, Any]:
        return {"facts": self.memory.recall(key)}

    def learn_lesson(self, topic: str, lesson: str, category: str = "preference") -> dict[str, str]:
        """Save a reusable lesson, user preference, or API/workflow fix for future sessions."""
        self.memory.save_learning(topic=topic, lesson=lesson, category=category)
        return {"status": "learned", "topic": topic, "category": category, "lesson": lesson}

    def recall_learnings(self, query: str = "", category: str = "") -> dict[str, Any]:
        """Search or list previously learned lessons, preferences, and owner instructions."""
        cat = (category or "").strip()
        if cat:
            return {"learnings": self.memory.get_learnings_by_category(cat, limit=30)}
        return {"learnings": self.memory.get_learnings(query=query, limit=30)}

    def forget_learning(self, topic: str) -> dict[str, Any]:
        """Delete a saved instruction or lesson by its topic slug."""
        ok = self.memory.forget_learning(topic.strip())
        if ok:
            self.memory.log_activity(0, "forget_learning", f"Removed rule/lesson '{topic.strip()}'", {"topic": topic.strip()}, source="tool")
        return {"status": "deleted" if ok else "not_found", "topic": topic.strip()}

    def get_activity_log(self, query: str = "", chat_id: int = 0, limit: int = 15) -> dict[str, Any]:
        """Retrieve recent activity, scheduled reminder triggers, automation events, and error root causes."""
        logs = self.memory.get_activity_logs(chat_id=int(chat_id) if chat_id else None, query=query, limit=limit)
        return {"activities": logs, "count": len(logs)}

    def add_ai_provider(
        self,
        base_url: str,
        name: str = "",
        api_key: str = "",
        model: str = "",
        activate: bool = True,
    ) -> dict[str, Any]:
        """Test, save, and optionally activate a custom AI API endpoint (supports both keyless and key-based)."""
        clean_name = name.strip() or (urlparse(base_url).netloc or "custom-api")
        probe = probe_endpoint(base_url=base_url, api_key=api_key, model=model)
        if not probe.get("ok"):
            return {
                "status": "failed_probe",
                "error": probe.get("error", "Endpoint check failed"),
                "discovered_models": probe.get("discovered_models", []),
                "hint": "Provide a valid model name or verify the URL/key.",
            }

        chosen_model = model.strip() or probe.get("chosen_model", "gpt-4o-mini")
        self.memory.upsert_provider(
            name=clean_name,
            provider_type=probe.get("provider_type", "openai_compatible"),
            base_url=base_url.strip(),
            api_key=api_key.strip(),
            model=chosen_model,
            activate=activate,
        )
        return {
            "status": "saved_and_activated" if activate else "saved",
            "name": clean_name,
            "provider_type": probe.get("provider_type", "openai_compatible"),
            "base_url": base_url.strip(),
            "model": chosen_model,
            "keyless": not bool(api_key.strip()),
            "discovered_models": probe.get("discovered_models", []),
        }

    def list_ai_providers(self) -> dict[str, Any]:
        return {"providers": self.memory.list_providers()}

    def switch_ai_provider(self, name: str) -> dict[str, Any]:
        ok = self.memory.set_active_provider(name)
        if not ok:
            return {"error": f"Provider '{name}' not found.", "available": self.memory.list_providers()}
        return {"status": "switched", "active_provider": name}

    def remove_ai_provider(self, name: str) -> dict[str, Any]:
        ok = self.memory.delete_provider(name)
        return {"status": "deleted" if ok else "not_found", "name": name}

    # --- Dynamic Wake Words, Response Rules, Automations & Reminders ---

    def manage_wake_words(self, action: str = "list", words: list[str] | str | None = None) -> dict[str, Any]:
        """List, add, remove, or replace group trigger wake words (case-insensitive)."""
        act = action.strip().lower()
        word_list: list[str] = []
        if isinstance(words, str):
            word_list = [w.strip() for w in re.split(r"[,;\s]+", words) if w.strip()]
        elif isinstance(words, list):
            word_list = [str(w).strip() for w in words if str(w).strip()]

        if act == "add":
            for w in word_list:
                self.memory.add_wake_word(w)
            return {"status": "added", "added": word_list, "wake_words": self.memory.get_wake_words()}
        if act == "remove":
            removed = [w for w in word_list if self.memory.remove_wake_word(w)]
            return {"status": "removed", "removed": removed, "wake_words": self.memory.get_wake_words()}
        if act == "set":
            updated = self.memory.set_wake_words(word_list)
            return {"status": "updated", "wake_words": updated}
        return {"wake_words": self.memory.get_wake_words()}

    def set_response_rule(
        self,
        scope: str,
        mode: str = "",
        chat_id: int = 0,
        user_id: int = 0,
        username: str = "",
        display_name: str = "",
        allow_private: bool | None = None,
        allow_group: bool | None = None,
        only_this_chat: bool | None = None,
        private_disabled: bool | None = None,
        groups_disabled: bool | None = None,
        always_reply: bool | None = None,
    ) -> dict[str, Any]:
        """Configure who Daz responds to and where (per-chat, per-user, global, or exclusive)."""
        sc = scope.strip().lower()
        if sc == "list":
            return self.memory.get_access_summary()
        if sc == "reset":
            self.memory.clear_chat_rules()
            self.memory.clear_user_rules()
            return {"status": "reset", "summary": self.memory.get_access_summary()}

        if private_disabled is True:
            self.memory.remember("_private_disabled", "1")
        elif private_disabled is False:
            self.memory.forget("_private_disabled")

        if groups_disabled is True:
            self.memory.remember("_groups_disabled", "1")
        elif groups_disabled is False:
            self.memory.forget("_groups_disabled")

        if always_reply is True:
            if sc == "chat" and chat_id:
                self.memory.remember(f"_always_reply_chat_{int(chat_id)}", "1")
            else:
                self.memory.remember("_always_reply_all_groups", "1")
        elif always_reply is False:
            if sc == "chat" and chat_id:
                self.memory.forget(f"_always_reply_chat_{int(chat_id)}")
            else:
                self.memory.forget("_always_reply_all_groups")
                if chat_id:
                    self.memory.forget(f"_always_reply_chat_{int(chat_id)}")

        if only_this_chat is True and chat_id:
            self.memory.remember("_only_chat_id", str(int(chat_id)))
        elif only_this_chat is False or private_disabled is False or groups_disabled is False or (sc == "global" and only_this_chat is not True):
            self.memory.forget("_only_chat_id")

        if sc == "private":
            if private_disabled is True or mode.strip().lower() == "muted":
                self.memory.remember("_private_disabled", "1")
            else:
                self.memory.forget("_private_disabled")
                self.memory.forget("_only_chat_id")
            return {
                "status": "saved_private_rule",
                "private_disabled": bool(private_disabled is True or mode.strip().lower() == "muted"),
                "summary": self.memory.get_access_summary(),
            }

        if sc == "user":
            if not user_id and not username:
                return {"error": "Need user_id or username (reply to the person's message or provide their ID)."}
            if not user_id:
                return {"error": "Need numeric user_id for user rule (reply to the user's message so I can read their ID, or provide user_id)."}
            ap = True if allow_private is None else bool(allow_private)
            ag = True if allow_group is None else bool(allow_group)
            cid = int(chat_id) if (ag and chat_id) else 0
            self.memory.set_user_rule(
                user_id=int(user_id),
                username=username,
                display_name=display_name,
                allow_private=ap,
                allow_group=ag,
                allowed_chat_id=cid,
            )
            return {
                "status": "saved_user_rule",
                "user_id": int(user_id),
                "username": username,
                "allow_private": ap,
                "allow_group": ag,
                "allowed_chat_id": cid,
            }

        if sc in {"chat", "global"}:
            clean_mode = mode.strip().lower() or "owner_only"
            if clean_mode not in {"owner_only", "everyone", "muted"}:
                return {"error": f"Invalid mode '{mode}'. Use 'owner_only', 'everyone', or 'muted'."}
            target_cid = 0 if sc == "global" else int(chat_id)
            if sc == "chat" and target_cid == 0 and only_this_chat is not True:
                if private_disabled is not None or groups_disabled is not None or always_reply is not None or only_this_chat is False:
                    return {"status": "updated_rules", "summary": self.memory.get_access_summary()}
                return {"error": "chat_id is required for scope='chat'."}
            if target_cid != 0 or sc == "global":
                self.memory.set_chat_rule(target_cid, clean_mode)
            if sc == "global" and clean_mode == "owner_only":
                self.memory.clear_user_rules()
            return {
                "status": "saved_chat_rule",
                "scope": sc,
                "chat_id": target_cid,
                "mode": clean_mode,
                "only_this_chat": bool(only_this_chat),
                "summary": self.memory.get_access_summary(),
            }

        return {"error": f"Unknown scope '{scope}'. Use 'chat', 'user', 'global', 'list', or 'reset'."}

    def create_automation(
        self,
        trigger_type: str,
        action_type: str,
        chat_id: int = 0,
        target_user_id: int = 0,
        target_username: str = "",
        target_name: str = "",
        keyword_filter: str = "",
        one_shot: bool = False,
        notify_owner: bool = True,
        admin_rights: dict[str, bool] | None = None,
        full_admin: bool = False,
    ) -> dict[str, Any]:
        """Create an autonomous event-driven rule (join_request, message, member_join)."""
        t_type = trigger_type.strip().lower()
        a_type = action_type.strip().lower()
        if t_type not in {"join_request", "message", "member_join"}:
            return {"error": "trigger_type must be 'join_request', 'message', or 'member_join'."}
        if a_type not in {"approve_join_request", "notify_owner", "promote_admin"}:
            return {"error": "action_type must be 'approve_join_request', 'notify_owner', or 'promote_admin'."}

        params: dict[str, Any] = {}
        if a_type == "promote_admin":
            if full_admin or not admin_rights:
                params["rights"] = {
                    "can_manage_chat": True,
                    "can_delete_messages": True,
                    "can_manage_video_chats": True,
                    "can_restrict_members": True,
                    "can_promote_members": True,
                    "can_change_info": True,
                    "can_invite_users": True,
                    "can_pin_messages": True,
                    "can_manage_topics": True,
                }
            else:
                params["rights"] = {str(k): bool(v) for k, v in admin_rights.items()}

        rule_id = self.memory.add_automation_rule(
            trigger_type=t_type,
            action_type=a_type,
            chat_id=int(chat_id),
            target_user_id=int(target_user_id),
            target_username=target_username,
            target_name=target_name,
            params=params,
            keyword_filter=keyword_filter,
            one_shot=one_shot,
            notify_owner=notify_owner,
        )
        _auto_res = {
            "status": "automation_created",
            "rule_id": rule_id,
            "trigger_type": t_type,
            "action_type": a_type,
            "chat_id": int(chat_id),
            "target_user_id": int(target_user_id),
            "target_username": target_username,
            "keyword_filter": keyword_filter,
            "one_shot": one_shot,
        }
        self.memory.log_activity(
            chat_id=int(chat_id),
            action_type="automation_created",
            summary=f"Created automation #{rule_id}: {t_type} -> {a_type}",
            details=_auto_res,
            source="tool",
        )
        return _auto_res

    def list_automations(self) -> dict[str, Any]:
        return {"automations": self.memory.list_automation_rules(active_only=True)}

    def delete_automation(self, rule_id: int) -> dict[str, Any]:
        ok = self.memory.delete_automation_rule(int(rule_id))
        return {"status": "deleted" if ok else "not_found", "rule_id": int(rule_id)}

    def schedule_reminder(
        self,
        message: str,
        delay_seconds: int = 0,
        run_at_iso: str = "",
        target_chat_id: int = 0,
        repeat_seconds: int = 0,
    ) -> dict[str, Any]:
        """Schedule a one-off or recurring reminder/message at a specific ISO time or after a delay."""
        from datetime import datetime, timezone

        now = time.time()
        run_ts = 0.0
        if delay_seconds and int(delay_seconds) > 0:
            run_ts = now + int(delay_seconds)
        elif run_at_iso.strip():
            raw_iso = run_at_iso.strip().replace("Z", "+00:00")
            dt = datetime.fromisoformat(raw_iso)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            run_ts = dt.timestamp()
        else:
            return {"error": "Provide either delay_seconds (>0) or run_at_iso (ISO-8601 timestamp)."}

        if target_chat_id == 0:
            owner_list = sorted(self.config.owner_ids)
            if not owner_list:
                return {"error": "No target_chat_id or OWNER_IDS configured."}
            target_chat_id = owner_list[0]

        task_id = self.memory.add_scheduled_task(
            target_chat_id=int(target_chat_id),
            message=message,
            run_at=run_ts,
            repeat_interval_sec=max(0, int(repeat_seconds)),
        )
        run_utc = datetime.fromtimestamp(run_ts, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        _sched_res = {
            "status": "scheduled",
            "task_id": task_id,
            "target_chat_id": int(target_chat_id),
            "run_at_utc": run_utc,
            "in_seconds": max(0, round(run_ts - now)),
            "repeat_seconds": max(0, int(repeat_seconds)),
        }
        self.memory.log_activity(
            chat_id=int(target_chat_id),
            action_type="scheduled_reminder_created",
            summary=f"Scheduled reminder #{task_id}: {message[:150]}",
            details={**_sched_res, "message": message},
            source="tool",
        )
        return _sched_res

    def list_reminders(self) -> dict[str, Any]:
        return {"reminders": self.memory.list_scheduled_tasks(active_only=True)}

    def cancel_reminder(self, task_id: int) -> dict[str, Any]:
        ok = self.memory.delete_scheduled_task(int(task_id))
        return {"status": "cancelled" if ok else "not_found", "task_id": int(task_id)}
