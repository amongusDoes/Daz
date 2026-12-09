import difflib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import threading
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import requests
from requests.adapters import HTTPAdapter

_HTTP = requests.Session()
_ADAPTER = HTTPAdapter(pool_connections=16, pool_maxsize=16)
_HTTP.mount('https://', _ADAPTER)
_HTTP.mount('http://', _ADAPTER)
from bs4 import BeautifulSoup

from config import Config
from llm_client import probe_endpoint
from memory import MemoryStore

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



_WORKBENCH_WORKER = r"""
import contextlib, io, json, os, sys, traceback
env = {"__name__": "__main__", "WORKBENCH_DIR": os.getcwd()}
for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    req = json.loads(line)
    code = req.get("code", "")
    out, err = io.StringIO(), io.StringIO()
    ok = True
    exc_text = ""
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            exec(compile(code, "<workbench>", "exec"), env)
        except Exception:
            ok = False
            exc_text = traceback.format_exc()
    sys.stdout.write(json.dumps({
        "ok": ok,
        "stdout": out.getvalue()[-8000:],
        "stderr": (err.getvalue() + exc_text)[-4000:],
        "workbench_dir": os.getcwd(),
    }) + "\n")
    sys.stdout.flush()
"""

class AgentToolbox:
    """Tools for Daz: code execution, dynamic Telegram Bot API, AI APIs, and self-editing."""

    def __init__(self, config: Config, memory: MemoryStore) -> None:
        self.config = config
        self.memory = memory
        self.pending_files: list[dict[str, str]] = []
        self.restart_requested: bool = False
        self._tg_api_html_cache: str | None = None
        self._tg_api_methods_cache: list[str] | None = None
        self.workbench_dir: Path = self.config.workspace_dir / "workbench"
        self.workbench_dir.mkdir(parents=True, exist_ok=True)
        self._wb_proc: subprocess.Popen[str] | None = None
        self._wb_lock = threading.Lock()

    def reset_turn_state(self) -> None:
        self.pending_files.clear()
        self.restart_requested = False

    def _resolve_path(self, raw_path: str) -> Path:
        p = Path(raw_path).expanduser()
        if not p.is_absolute():
            p = self.config.workspace_dir / p
        return p.resolve()

    def inspect_environment(self) -> dict[str, Any]:
        return get_environment_profile(self.config.workspace_dir, self.config.base_dir)

    def _fetch_tg_api_docs(self) -> tuple[str, list[str]]:
        if self._tg_api_html_cache is not None and self._tg_api_methods_cache is not None:
            return self._tg_api_html_cache, self._tg_api_methods_cache
        resp = _HTTP.get("https://core.telegram.org/bots/api", timeout=15, headers={"User-Agent": "DazAIAgent/1.0"})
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

    def telegram_api(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        """Dynamically call any Telegram Bot API method (e.g. setMyDescription, getMe, setMyCommands)."""
        clean_method = method.strip().lstrip("/")
        if not clean_method:
            return {"error": "Telegram API method name is required."}
        url = f"https://api.telegram.org/bot{self.config.telegram_bot_token}/{clean_method}"
        try:
            resp = _HTTP.post(url, json=params or {}, timeout=20)
            data = resp.json()
            if isinstance(data, dict) and data.get("ok") is False:
                extra = self._suggest_tg_api_help(clean_method, data.get("error_code"))
                if extra:
                    data.update(extra)
            return data
        except Exception as exc:
            return {"error": str(exc)}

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

    def workbench_exec(self, code: str, timeout: int = 120, reset: bool = False) -> dict[str, Any]:
        """Run Python in a persistent stateful remote workbench where variables and files persist."""
        effective_timeout = min(max(int(timeout or 120), 5), 300)
        with self._wb_lock:
            if reset and self._wb_proc is not None:
                self._wb_proc.kill()
                self._wb_proc = None

            if self._wb_proc is None or self._wb_proc.poll() is not None:
                self._wb_proc = subprocess.Popen(
                    [sys.executable, "-u", "-c", _WORKBENCH_WORKER],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    cwd=self.workbench_dir,
                )

            assert self._wb_proc.stdin is not None and self._wb_proc.stdout is not None
            try:
                self._wb_proc.stdin.write(json.dumps({"code": code}) + "\n")
                self._wb_proc.stdin.flush()

                result_holder: list[str] = []
                err_holder: list[Exception] = []

                def _read_line() -> None:
                    try:
                        assert self._wb_proc is not None and self._wb_proc.stdout is not None
                        result_holder.append(self._wb_proc.stdout.readline())
                    except Exception as exc:
                        err_holder.append(exc)

                t = threading.Thread(target=_read_line, daemon=True)
                t.start()
                t.join(effective_timeout)
                if t.is_alive():
                    self._wb_proc.kill()
                    self._wb_proc = None
                    return {"error": f"Workbench execution timed out after {effective_timeout}s (session reset)."}
                if err_holder:
                    raise err_holder[0]
                raw_line = result_holder[0].strip() if result_holder else ""
                if not raw_line:
                    self._wb_proc.kill()
                    self._wb_proc = None
                    return {"error": "Workbench worker exited unexpectedly."}
                return json.loads(raw_line)
            except Exception as exc:
                if self._wb_proc is not None:
                    self._wb_proc.kill()
                    self._wb_proc = None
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

    def web_fetch(self, url: str, max_chars: int = 10000) -> dict[str, Any]:
        try:
            resp = _HTTP.get(url, timeout=15, headers={"User-Agent": "DazAIAgent/1.0"})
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
            return {"error": f"File not found: {target}"}
        self.pending_files.append({"path": str(target), "caption": caption})
        return {"status": "queued", "path": str(target)}

    def remember_fact(self, key: str, value: str) -> dict[str, str]:
        self.memory.remember(key, value)
        return {"status": "saved", "key": key, "value": value}

    def recall_facts(self, key: str | None = None) -> dict[str, Any]:
        return {"facts": self.memory.recall(key)}

    def add_ai_provider(
        self,
        base_url: str,
        name: str = "",
        api_key: str = "",
        model: str = "",
        activate: bool = True,
    ) -> dict[str, Any]:
        """Test, save, and optionally activate a custom AI API endpoint (keyless or key-based)."""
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
