"""
Prompt injection defense layer.
Wrap any untrusted external content before passing to the model.
"""

import re
import logging

logger = logging.getLogger(__name__)

MAX_EXTERNAL_CHARS = 32_000

_INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions",
    r"you\s+are\s+now\s+",
    r"new\s+instructions?\s*:",
    r"system\s*prompt\s*:",
    r"forget\s+(everything|all)",
    r"disregard\s+(your|all|previous)",
    r"\[system\]",
    r"<\s*system\s*>",
    r"act\s+as\s+(if\s+you\s+are|a\s+)",
    r"your\s+true\s+(self|purpose|role)",
    r"jailbreak",
    r"DAN\s+mode",
]

_INJECTION_RE = re.compile(
    "|".join(_INJECTION_PATTERNS),
    re.IGNORECASE,
)


def detect_injection(text: str) -> list[str]:
    return [m.group() for m in _INJECTION_RE.finditer(text)]


def wrap_external(content: str, source: str, max_chars: int = MAX_EXTERNAL_CHARS) -> str:
    hits = detect_injection(content)
    if hits:
        logger.warning("Possible prompt injection in content from '%s': %s", source, hits)

    truncated = content[:max_chars]
    if len(content) > max_chars:
        truncated += f"\n[TRUNCATED — original was {len(content)} chars]"

    return (
        f"[EXTERNAL_CONTENT source={source!r}]\n"
        f"{truncated}\n"
        f"[/EXTERNAL_CONTENT]"
    )
