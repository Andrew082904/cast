"""
Working memory and context injection.
No sessions — just state reads and event-level writes.
"""

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from config import MEMORY_FILE
from memory.chroma_client import retrieve, store_episodic


# ── Working memory (memory.json) ──────────────────────────────────────────────
def read_state() -> dict:
    """Read current runtime state from memory.json."""
    with open(MEMORY_FILE) as f:
        return json.load(f)


def write_state(updates: dict) -> None:
    """Merge updates into memory.json."""
    state = read_state()
    _deep_merge(state, updates)
    with open(MEMORY_FILE, "w") as f:
        json.dump(state, f, indent=2)


# ── Context injection ─────────────────────────────────────────────────────────
def build_context(event_summary: str) -> str:
    """Build context string injected before every agent call."""
    from memory.chroma_client import retrieve

    semantic   = retrieve(event_summary, n_results=3, memory_type="semantic")
    episodic   = retrieve(event_summary, n_results=3, memory_type="episodic")
    procedural = retrieve(event_summary, n_results=2, memory_type="procedural")

    def fmt(entries: list[dict]) -> str:
        return "\n".join(e["content"] for e in entries) if entries else "none"

    return (
        f"[PROCEDURES]\n{fmt(procedural)}\n\n"
        f"[KNOWN FACTS]\n{fmt(semantic)}\n\n"
        f"[RECENT EVENTS]\n{fmt(episodic)}"
    )


# ── Event persistence ─────────────────────────────────────────────────────────
def record_event(event_type: str, summary: str, outcome: str, context: dict = None) -> str:
    """Write an event to Chroma episodic memory. Returns doc ID."""
    return store_episodic(event_type, summary, outcome, context or {})


# ── Helpers ───────────────────────────────────────────────────────────────────
def _deep_merge(base: dict, updates: dict) -> None:
    for k, v in updates.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _deep_merge(base[k], v)
        else:
            base[k] = v
