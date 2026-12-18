"""OpenAI-compatible vision helper for image analysis and custom emoji tagging."""

import base64
import io
import json
import logging
import os
import re
from typing import Any

import requests

logger = logging.getLogger("Daz.Vision")

_STOP_WORDS = {
    "the", "a", "an", "this", "that", "it", "its", "is", "are", "was", "am", "im",
    "in", "on", "of", "to", "for", "with", "and", "or", "at", "by", "from", "but",
    "image", "picture", "photo", "photograph", "icon", "sticker", "emoji", "symbol",
    "graphic", "logo", "illustration", "drawing", "shows", "show", "depicts",
    "depict", "contains", "contain", "there", "here", "looks", "like", "shown",
    "simple", "single", "small", "big", "black", "white", "color", "colored",
    "sorry", "not", "sure", "cannot", "cant", "human", "ai", "model", "text",
}


def get_vision_config(
    base_url: str = "",
    api_key: str = "",
    model: str = "",
) -> tuple[str, str, str]:
    """Resolve OpenAI-compatible vision endpoint settings from args or env."""
    b = (base_url or os.getenv("VISION_BASE_URL") or os.getenv("AI_BASE_URL") or "").strip().rstrip("/")
    k = (api_key or os.getenv("VISION_API_KEY") or os.getenv("AI_API_KEY") or "").strip()
    m = (model or os.getenv("VISION_MODEL") or os.getenv("AI_MODEL") or "gpt-4o-mini").strip()
    return b, k, m


def is_vision_configured(
    base_url: str = "",
    api_key: str = "",
    model: str = "",
) -> bool:
    b, _k, m = get_vision_config(base_url, api_key, model)
    return bool(b and m)


def _prepare_emoji_image_bytes(image_bytes: bytes, target_size: int = 384) -> tuple[bytes, str]:
    """Pass animated/video emoji bytes untouched; composite static transparent icons onto solid bg and upscale."""
    detected = _detect_mime(image_bytes)
    if detected in {"video/webm", "video/mp4", "image/gif"}:
        return image_bytes, detected
    try:
        from PIL import Image
    except ImportError:
        return image_bytes, detected

    with Image.open(io.BytesIO(image_bytes)) as raw_img:
        rgba = raw_img.convert("RGBA")
        sample = rgba.copy()
        sample.thumbnail((64, 64))
        lum_vals = [
            (r + g + b) / 3.0
            for r, g, b, a in sample.getdata()
            if a > 32
        ]
        avg_lum = (sum(lum_vals) / len(lum_vals)) if lum_vals else 128.0
        bg_color = (24, 24, 28, 255) if avg_lum >= 128 else (255, 255, 255, 255)

        composited = Image.new("RGBA", rgba.size, bg_color)
        composited.alpha_composite(rgba)
        rgb = composited.convert("RGB")

        inner = int(target_size * 0.8)
        if max(rgb.size) > 0:
            scale = inner / max(rgb.size)
            new_w = max(1, int(round(rgb.width * scale)))
            new_h = max(1, int(round(rgb.height * scale)))
            rgb = rgb.resize((new_w, new_h), Image.Resampling.LANCZOS)

        padded = Image.new("RGB", (target_size, target_size), bg_color[:3])
        padded.paste(rgb, ((target_size - rgb.width) // 2, (target_size - rgb.height) // 2))

        buf = io.BytesIO()
        padded.save(buf, format="PNG")
        return buf.getvalue(), "image/png"


def _detect_mime(image_bytes: bytes) -> str:
    if image_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if image_bytes.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if image_bytes.startswith(b"RIFF") and image_bytes[8:12] == b"WEBP":
        return "image/webp"
    if image_bytes[:6] in {b"GIF87a", b"GIF89a"}:
        return "image/gif"
    if len(image_bytes) >= 12 and image_bytes[4:8] == b"ftyp":
        return "video/mp4"
    if image_bytes.startswith(b"\x1a\x45\xdf\xa3"):
        return "video/webm"
    return "image/png"


def _call_openai_vision(
    image_bytes: bytes,
    prompt: str,
    mime_type: str = "image/png",
    base_url: str = "",
    api_key: str = "",
    model: str = "",
    max_tokens: int = 200,
    timeout: int = 60,
) -> tuple[str, str]:
    b, k, m = get_vision_config(base_url, api_key, model)
    if not b:
        raise RuntimeError(
            "Vision endpoint is not configured. Set VISION_BASE_URL, VISION_API_KEY, and VISION_MODEL."
        )

    endpoint = b if b.endswith("/chat/completions") else f"{b}/chat/completions"
    b64 = base64.b64encode(image_bytes).decode("ascii")
    data_url = f"data:{mime_type};base64,{b64}"

    headers = {"Content-Type": "application/json"}
    if k:
        headers["Authorization"] = f"Bearer {k}"

    base_messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": data_url}},
            ],
        }
    ]
    payload: dict[str, Any] = {
        "model": m,
        "messages": base_messages,
        "max_tokens": max(16, min(int(max_tokens or 200), 1024)),
        "temperature": 0.2,
    }
    resp = requests.post(endpoint, headers=headers, json=payload, timeout=timeout)
    if resp.status_code in {400, 422}:
        # Fallback to minimal OpenAI-compatible payload for strict wrappers
        minimal_payload: dict[str, Any] = {
            "model": m,
            "messages": base_messages,
            "stream": False,
        }
        resp = requests.post(endpoint, headers=headers, json=minimal_payload, timeout=timeout)
    if not resp.ok:
        detail = (resp.text or "").strip()[:300]
        raise RuntimeError(f"Vision API HTTP {resp.status_code} (model={m}): {detail or resp.reason}")
    body = resp.json() if resp.text.strip() else {}
    choices = body.get("choices") or []
    if not choices:
        raise RuntimeError(f"Vision endpoint returned no choices: {body}")
    content = (choices[0].get("message") or {}).get("content") or ""
    if isinstance(content, list):
        content = " ".join(
            str(part.get("text") or "")
            for part in content
            if isinstance(part, dict) and part.get("type") == "text"
        )
    return str(content).strip(), m


def tag_emoji_with_vision(
    image_bytes: bytes,
    fallback_emoji: str = "",
    pack_name: str = "",
    max_new_tokens: int = 40,
    base_url: str = "",
    api_key: str = "",
    model: str = "",
) -> dict[str, str]:
    """Download/prepare an emoji image and tag it via any OpenAI-compatible vision endpoint."""
    if not image_bytes:
        raise ValueError("Empty image bytes provided for vision tagging.")

    png_bytes, mime = _prepare_emoji_image_bytes(image_bytes, target_size=384)
    prompt = (
        "Identify this single custom emoji, icon, or symbol clearly. "
        'Reply ONLY with valid JSON: {"tag": "<one lowercase word>", "meaning": "<1 to 3 words>"}. '
        "No extra text, no sentences, no emojis."
    )
    if pack_name:
        prompt += f" Pack: {pack_name}."

    raw, used_model = _call_openai_vision(
        png_bytes,
        prompt=prompt,
        mime_type=mime,
        base_url=base_url,
        api_key=api_key,
        model=model,
        max_tokens=max(24, min(int(max_new_tokens or 60), 120)),
        timeout=45,
    )

    cleaned_raw = (raw or "").strip()
    m_obj = re.search(r"\{.*?\}", cleaned_raw, flags=re.DOTALL)
    if m_obj:
        try:
            data = json.loads(m_obj.group(0))
            raw_tag = str(data.get("tag") or "").strip().lower()
            raw_meaning = str(data.get("meaning") or "").strip()
            tok = re.sub(r"[^a-z0-9_-]", "", raw_tag.split()[0]) if raw_tag else ""
            if tok:
                short_meaning = " ".join(raw_meaning.split()[:4]) or tok
                return {
                    "tag": tok[:24],
                    "meaning": short_meaning[:120],
                    "model": used_model,
                }
        except ValueError:
            pass

    words = [
        re.sub(r"[^a-z0-9_-]", "", w.lower())
        for w in re.split(r"[\s,.;:!?/\\]+", cleaned_raw)
    ]
    meaningful = [w for w in words if len(w) >= 2 and w not in _STOP_WORDS]
    tok = meaningful[0] if meaningful else next((w for w in words if len(w) >= 2), "")
    if tok:
        short_desc = " ".join(meaningful[:3]) if meaningful else tok
        return {
            "tag": tok[:24],
            "meaning": short_desc[:120],
            "model": used_model,
        }
    return {
        "tag": "custom",
        "meaning": f"emoji: {fallback_emoji}" if fallback_emoji else "custom",
        "model": used_model,
    }


def analyze_image_with_vision(
    image_bytes: bytes,
    prompt: str = "Describe this image clearly and concisely.",
    max_new_tokens: int = 300,
    base_url: str = "",
    api_key: str = "",
    model: str = "",
) -> dict[str, str]:
    """Analyze any photo/screenshot/GIF thumbnail via an OpenAI-compatible vision endpoint."""
    if not image_bytes:
        raise ValueError("Empty image bytes provided for vision analysis.")

    mime = _detect_mime(image_bytes)
    user_prompt = (prompt or "Describe this image clearly and concisely.").strip()
    analysis, used_model = _call_openai_vision(
        image_bytes,
        prompt=user_prompt,
        mime_type=mime,
        base_url=base_url,
        api_key=api_key,
        model=model,
        max_tokens=max(40, min(int(max_new_tokens or 300), 1024)),
        timeout=60,
    )
    return {
        "analysis": analysis,
        "model": used_model,
    }
