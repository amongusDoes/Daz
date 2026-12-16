import logging
import re
from typing import Any

import requests
from bs4 import BeautifulSoup
from requests.adapters import HTTPAdapter

_HTTP = requests.Session()
_HTTP.mount("https://", HTTPAdapter(pool_connections=5, pool_maxsize=10))

logger = logging.getLogger("Daz.PublicChat")

_TME_S_RE = re.compile(r"(?:https?://)?t\.me/s/([a-zA-Z0-9_]{3,64})(?:/\d+)?(?:\?[^\s]*)?", re.IGNORECASE)


def extract_tme_s_urls(text: str) -> list[str]:
    """Extract and normalize all t.me/s/<username> URLs from text."""
    seen: set[str] = set()
    urls: list[str] = []
    for m in _TME_S_RE.finditer(text or ""):
        uname = m.group(1)
        norm = f"https://t.me/s/{uname}"
        if norm.lower() not in seen:
            seen.add(norm.lower())
            urls.append(norm)
    return urls


def normalize_tme_s_url(url_or_username: str) -> tuple[str, str] | tuple[None, None]:
    raw = (url_or_username or "").strip()
    m = _TME_S_RE.search(raw)
    if m:
        uname = m.group(1)
        return f"https://t.me/s/{uname}", uname
    clean = raw.lstrip("@").strip("/")
    if re.fullmatch(r"[a-zA-Z0-9_]{3,64}", clean):
        return f"https://t.me/s/{clean}", clean
    return None, None


def fetch_public_telegram_preview(url_or_username: str, max_messages: int = 40, timeout: int = 15) -> dict[str, Any]:
    """Fetch and parse a public Telegram web preview (https://t.me/s/<username>) without joining."""
    url, uname = normalize_tme_s_url(url_or_username)
    if not url or not uname:
        return {"ok": False, "error": "Invalid public Telegram preview URL. Expected format: https://t.me/s/<username>"}

    try:
        resp = _HTTP.get(
            url,
            timeout=timeout,
            headers={
                "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
                "Accept-Language": "en-US,en;q=0.9",
            },
        )
        resp.raise_for_status()
    except Exception as exc:
        logger.warning("Failed to fetch %s: %s", url, exc)
        return {"ok": False, "url": url, "username": uname, "error": f"Could not fetch {url}: {exc}"}

    soup = BeautifulSoup(resp.text, "html.parser")
    title_el = soup.select_one(".tgme_channel_info_header_title")
    title = title_el.get_text(" ", strip=True) if title_el else f"@{uname}"

    wraps = soup.select(".tgme_widget_message_wrap")
    if not wraps:
        return {
            "ok": False,
            "url": url,
            "username": uname,
            "title": title,
            "error": (
                f"No public web-preview messages found at {url}. "
                "The chat may be private or have Telegram web preview disabled."
            ),
        }

    messages: list[dict[str, Any]] = []
    for wrap in wraps[-max_messages:]:
        msg_el = wrap.select_one(".tgme_widget_message")
        post_ref = msg_el.get("data-post", "") if msg_el else ""
        author_el = wrap.select_one(".tgme_widget_message_from_author") or wrap.select_one(".tgme_widget_message_owner_name")
        author = author_el.get_text(" ", strip=True) if author_el else title

        text_el = wrap.select_one(".tgme_widget_message_text")
        text = text_el.get_text("\n", strip=True) if text_el else ""
        if not text:
            if wrap.select_one(".tgme_widget_message_sticker"):
                text = "[Sticker]"
            elif wrap.select_one(".tgme_widget_message_photo_wrap"):
                text = "[Photo]"
            elif wrap.select_one(".tgme_widget_message_video_wrap"):
                text = "[Video]"

        reply_el = wrap.select_one(".tgme_widget_message_reply")
        reply_to = ""
        if reply_el:
            r_auth = reply_el.select_one(".tgme_widget_message_author")
            r_txt = reply_el.select_one(".tgme_widget_message_text")
            r_a = r_auth.get_text(" ", strip=True) if r_auth else ""
            r_t = r_txt.get_text(" ", strip=True)[:100] if r_txt else ""
            reply_to = f"{r_a}: {r_t}".strip(": ")

        time_el = wrap.select_one("time[datetime]")
        ts = time_el.get("datetime", "") if time_el else ""

        if text or reply_to:
            messages.append({
                "post": post_ref,
                "author": author,
                "reply_to": reply_to,
                "text": text[:500],
                "time": ts,
            })

    if not messages:
        return {
            "ok": False,
            "url": url,
            "username": uname,
            "title": title,
            "error": f"No readable text messages found at {url}.",
        }

    return {
        "ok": True,
        "url": url,
        "username": uname,
        "title": title,
        "message_count": len(messages),
        "messages": messages,
    }
