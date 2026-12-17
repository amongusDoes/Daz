"""Local SmolVLM-256M vision helper for custom emoji tagging (no API keys required)."""

import io
import logging
import os
import threading
from typing import Any

logger = logging.getLogger("Daz.Vision")

SMOLVLM_MODEL_ID = os.getenv("SMOLVLM_MODEL", "HuggingFaceTB/SmolVLM-256M-Instruct").strip()

_LOAD_LOCK = threading.Lock()
_PROCESSOR: Any = None
_MODEL: Any = None
_DEVICE: str = "cpu"


def _load_smolvlm() -> tuple[Any, Any, str]:
    """Lazy-load SmolVLM-256M on first use so bot startup stays fast and lightweight."""
    global _PROCESSOR, _MODEL, _DEVICE
    if _MODEL is not None and _PROCESSOR is not None:
        return _PROCESSOR, _MODEL, _DEVICE

    with _LOAD_LOCK:
        if _MODEL is not None and _PROCESSOR is not None:
            return _PROCESSOR, _MODEL, _DEVICE
        try:
            import torch
            from transformers import AutoModelForVision2Seq, AutoProcessor
        except ImportError as exc:
            raise RuntimeError(
                "Local SmolVLM dependencies are missing. Install them with: pip install -r requirements-vision.txt"
            ) from exc

        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.bfloat16 if device == "cuda" else torch.float32
        logger.info("Loading local vision model %s on %s...", SMOLVLM_MODEL_ID, device)
        processor = AutoProcessor.from_pretrained(SMOLVLM_MODEL_ID)
        model = AutoModelForVision2Seq.from_pretrained(
            SMOLVLM_MODEL_ID,
            torch_dtype=dtype,
            _attn_implementation="eager",
        ).to(device)
        model.eval()
        _PROCESSOR, _MODEL, _DEVICE = processor, model, device
        return _PROCESSOR, _MODEL, _DEVICE


def describe_emoji_with_smolvlm(
    image_bytes: bytes,
    fallback_emoji: str = "",
    pack_name: str = "",
    max_new_tokens: int = 40,
) -> str:
    """Run local SmolVLM-256M inference on a single sticker/emoji thumbnail."""
    if not image_bytes:
        raise ValueError("Empty image bytes provided to SmolVLM.")
    try:
        from PIL import Image
    except ImportError as exc:
        raise RuntimeError(
            "Pillow is required for SmolVLM image loading. Install it with: pip install -r requirements-vision.txt"
        ) from exc

    processor, model, device = _load_smolvlm()

    with Image.open(io.BytesIO(image_bytes)) as raw_img:
        image = raw_img.convert("RGB")
        # Keep sticker inputs compact (max 512px) for lower CPU RAM usage & faster inference.
        image.thumbnail((512, 512))

    prompt_text = (
        "Look at this custom emoji sticker and reply ONLY with valid JSON: "
        '{"tag": "<one lowercase English word>", "meaning": "<3-5 word description>"}. '
        f"Pack: {pack_name or 'unknown'}. Base emoji: {fallback_emoji or 'unknown'}."
    )
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": prompt_text},
            ],
        }
    ]
    prompt = processor.apply_chat_template(messages, add_generation_prompt=True)
    inputs = processor(text=prompt, images=[image], return_tensors="pt").to(device)

    import torch
    with torch.no_grad():
        generated_ids = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)

    # Strip prompt tokens so we only decode the newly generated reply
    prompt_len = inputs["input_ids"].shape[1]
    out_ids = generated_ids[:, prompt_len:]
    decoded = processor.batch_decode(out_ids, skip_special_tokens=True)[0].strip()
    return decoded
