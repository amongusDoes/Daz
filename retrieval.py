import math
import re
from collections import Counter
from typing import Any, Callable

_STOPWORDS = frozenset({
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "am",
    "to", "of", "in", "on", "at", "for", "with", "by", "from", "as",
    "it", "this", "that", "these", "those", "i", "me", "my", "you", "your",
    "he", "she", "we", "they", "u", "ur", "and", "or", "but", "if", "so",
    "do", "did", "does", "what", "when", "where", "who", "how", "why",
    "can", "could", "would", "should", "will", "just", "all", "here", "there",
    "daz", "hey", "hi", "hello", "bro", "bruh", "pls", "please",
})

_WORD_RE = re.compile(r"[@a-zA-Z0-9_]+")


def _tokenize(text: str) -> list[str]:
    tokens = [t.lower().lstrip("@") for t in _WORD_RE.findall(text or "")]
    return [t for t in tokens if len(t) > 1 and t not in _STOPWORDS]


def _char_trigrams(text: str) -> Counter[str]:
    cleaned = re.sub(r"\s+", " ", (text or "").lower()).strip()
    if len(cleaned) < 3:
        return Counter([cleaned]) if cleaned else Counter()
    return Counter(cleaned[i : i + 3] for i in range(len(cleaned) - 2))


def _cosine_counter(a: Counter[str], b: Counter[str]) -> float:
    if not a or not b:
        return 0.0
    dot = sum(v * b[k] for k, v in a.items() if k in b)
    if dot <= 0:
        return 0.0
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    return dot / (na * nb) if na and nb else 0.0


def score_text(query: str, doc: str) -> float:
    """Zero-dependency hybrid lexical + character-trigram similarity in [0.0, 1.0]."""
    q_tokens = _tokenize(query)
    d_tokens = _tokenize(doc)
    lexical = 0.0
    if q_tokens and d_tokens:
        q_set = set(q_tokens)
        d_set = set(d_tokens)
        overlap = len(q_set & d_set)
        # Substring boost for usernames / partial keys
        partial = sum(
            0.5 for qt in q_set - d_set
            if len(qt) >= 3 and any(qt in dt or dt in qt for dt in d_set)
        )
        lexical = min(1.0, (overlap + partial) / max(1, len(q_set)))

    tri = _cosine_counter(_char_trigrams(query), _char_trigrams(doc))
    return 0.65 * lexical + 0.35 * tri


def select_relevant_memories(
    query: str,
    memories: list[dict[str, Any]],
    max_items: int = 12,
    always_recent: int = 4,
) -> list[dict[str, Any]]:
    """Keep rule/recent memories + top query-relevant memories within max_items."""
    if len(memories) <= max_items:
        return memories

    selected: list[dict[str, Any]] = []
    seen_keys: set[str] = set()

    # 1. Always keep explicit rule/preference memories and the most recent ones
    for m in memories:
        key_l = str(m.get("mem_key") or "").lower()
        if any(tag in key_l for tag in ("rule", "pref", "always", "never", "tone", "style")):
            selected.append(m)
            seen_keys.add(m["mem_key"])
            if len(selected) >= max_items:
                return selected

    for m in memories[:always_recent]:
        if m["mem_key"] not in seen_keys:
            selected.append(m)
            seen_keys.add(m["mem_key"])
            if len(selected) >= max_items:
                return selected

    # 2. Score remaining memories by relevance to the current query
    remaining = [m for m in memories if m["mem_key"] not in seen_keys]
    scored = sorted(
        remaining,
        key=lambda m: score_text(query, f"{m.get('mem_key', '')} {m.get('mem_value', '')}"),
        reverse=True,
    )
    for m in scored:
        if len(selected) >= max_items:
            break
        selected.append(m)
    return selected


def select_relevant_messages(
    query: str,
    messages: list[dict[str, Any]],
    always_recent: int = 6,
    max_recalled: int = 4,
    min_score: float = 0.16,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split message history into (latest_messages, recalled_older_messages)."""
    if len(messages) <= always_recent:
        return messages, []

    latest = messages[-always_recent:]
    older = messages[:-always_recent]
    if not (query or "").strip():
        return latest, []

    scored: list[tuple[float, dict[str, Any]]] = []
    for m in older:
        doc = f"{m.get('username') or ''} {m.get('text') or ''}"
        s = score_text(query, doc)
        if s >= min_score:
            scored.append((s, m))

    scored.sort(key=lambda pair: pair[0], reverse=True)
    recalled = [m for _, m in scored[:max_recalled]]
    # Preserve chronological order for recalled messages
    recalled.sort(key=lambda m: m.get("message_id", 0))
    return latest, recalled


def filter_dynamic_items(
    query: str,
    items: list[dict[str, Any]],
    text_fn: Callable[[dict[str, Any]], str],
    intent_keywords: set[str],
    max_when_relevant: int = 12,
    max_when_idle: int = 3,
    min_score: float = 0.18,
) -> list[dict[str, Any]]:
    """Dynamically load full list only on matching intent, otherwise top relevant matches."""
    if not items:
        return []
    q_tokens = set(_tokenize(query))
    has_intent = bool(q_tokens & intent_keywords)
    if has_intent:
        return items[:max_when_relevant]

    scored = [
        (score_text(query, text_fn(item)), item)
        for item in items
    ]
    scored = [(s, it) for s, it in scored if s >= min_score]
    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [it for _, it in scored[:max_when_idle]]
