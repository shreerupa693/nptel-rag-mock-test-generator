import re
from typing import Any

INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions",
    r"system\s+prompt",
    r"developer\s+message",
    r"jailbreak",
    r"act\s+as\s+root",
]

SECRET_PATTERNS = [
    r"AIza[0-9A-Za-z\-_]{35}",
    r"sk-[A-Za-z0-9]{20,}",
]


def validate_query(query: str, max_chars: int = 1000) -> tuple[bool, str]:
    q = (query or "").strip()
    if not q:
        return False, "Please enter a question from your NPTEL course material."
    if len(q) > max_chars:
        return False, f"Question is too long ({len(q)} chars). Keep it under {max_chars} characters."
    for pat in INJECTION_PATTERNS:
        if re.search(pat, q, flags=re.IGNORECASE):
            return False, "Request blocked: prompt-injection or instruction-override pattern detected."
    return True, q


def filter_retrieved_chunks(
    chunks: list[dict[str, Any]],
    min_score: float = 0.25,
    score_key: str = "score",
) -> list[dict[str, Any]]:
    if not chunks:
        return []
    kept = []
    for c in chunks:
        score = c.get(score_key)
        if score is None or float(score) >= min_score:
            kept.append(c)
    return kept


def sanitize_output(answer: str, has_context: bool) -> str:
    text = (answer or "").strip()
    for pat in SECRET_PATTERNS:
        text = re.sub(pat, "[REDACTED]", text)
    if not has_context:
        return "I couldn't find sufficiently grounded passages in the indexed NPTEL material to answer that reliably."
    return text