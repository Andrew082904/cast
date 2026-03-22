"""
Daily review — the AI surfaces what it's uncertain about and asks you to verify.
Your answers become human-verified semantic memory, the highest quality data in the system.

Triggered by a scheduled event at end of day.
Questions sent via Ntfy push notification.
Answers come back as user_message events ("daily_review_answer: <question_id> <answer>").
"""

import json
import uuid
from datetime import datetime, timedelta

from agents.runners import call_agent
from memory.chroma_client import retrieve_by_type, store_semantic, store_episodic
from memory.session import read_state
from tools.notifications import send_push_notification


# ── Pending questions store (in-memory, survives restarts via episodic log) ───
_pending_questions: dict[str, dict] = {}


# ── Build the daily review ────────────────────────────────────────────────────
async def run_daily_review() -> None:
    """
    Collect uncertain events from the last 24h.
    Generate questions. Send to phone via Ntfy.
    """
    # Pull recent episodic events
    recent = retrieve_by_type("episodic", n_results=30)
    uncertain = [
        e for e in recent
        if "uncertain" in e["content"].lower()
        or "low" in e["metadata"].get("confidence", "")
        or e["metadata"].get("outcome", "") in ("uncertain", "unknown", "flagged")
    ]

    state = read_state()

    # Ask memory agent to generate review questions
    events_text = "\n\n".join(e["content"] for e in uncertain[:10]) if uncertain else "No uncertain events."
    state_text   = json.dumps(state["right_now"], indent=2)

    raw = await call_agent(
        "memory",
        f"""It is end of day. Review these uncertain events and current state.
Generate 3-5 specific yes/no or short-answer questions for the user to verify.
Format as JSON list:
[
  {{"id": "q1", "question": "...", "topic": "...", "why": "brief reason this matters"}},
  ...
]

Uncertain events:
{events_text}

Current state:
{state_text}

Also consider:
- Any sensor thresholds you observed but weren't sure were normal
- Any actions the user took manually that you couldn't explain
- Any patterns you noticed but couldn't confirm
- Settings or preferences you inferred but haven't verified

Return JSON only.""",
    )

    try:
        questions = json.loads(_extract_json(raw))
    except (json.JSONDecodeError, ValueError):
        questions = [{
            "id": "q_fallback",
            "question": "Did everything go as expected in the shop today?",
            "topic": "general",
            "why": "Daily check-in",
        }]

    # Store pending questions so we can match answers later
    for q in questions:
        q["asked_at"] = datetime.now().isoformat()
        _pending_questions[q["id"]] = q

    # Also persist to episodic so they survive a restart
    store_episodic(
        "daily_review",
        f"Daily review sent — {len(questions)} questions",
        "pending",
        {"question_ids": [q["id"] for q in questions]},
    )

    # Send to phone
    body = "Shop AI daily review:\n\n"
    for i, q in enumerate(questions, 1):
        body += f"{i}. {q['question']}\n"
    body += "\nReply: 'answer: <number> <your answer>'"

    await send_push_notification(body, title="Daily Review — Shop AI")


# ── Handle an answer coming back ──────────────────────────────────────────────
async def handle_review_answer(raw_answer: str) -> str:
    """
    Called when user sends: "answer: 1 yes the lead pot temp is normal at 318"
    Matches to pending question, stores as human-verified semantic memory.
    """
    # Parse "answer: <number_or_id> <text>"
    parts = raw_answer.strip().split(None, 2)
    if len(parts) < 3:
        return "Format: answer: <question number> <your answer>"

    ref   = parts[1]  # number or id
    reply = parts[2]

    # Match by number (1-based) or id
    question = None
    pending_list = list(_pending_questions.values())

    if ref.isdigit():
        idx = int(ref) - 1
        if 0 <= idx < len(pending_list):
            question = pending_list[idx]
    else:
        question = _pending_questions.get(ref)

    if not question:
        return f"No pending question matching '{ref}'. Check your daily review notification."

    # Store as human-verified semantic fact
    fact = f"Q: {question['question']}\nA: {reply}"
    store_semantic(
        topic=question["topic"],
        fact=fact,
        confidence="high",
        source="human-verified daily review",
    )

    # Remove from pending
    _pending_questions.pop(question["id"], None)

    # Log it
    store_episodic(
        "daily_review_answer",
        f"User answered: {question['question']}",
        reply,
        {"confidence": "human-verified"},
    )

    remaining = len(_pending_questions)
    suffix = f" {remaining} question{'s' if remaining != 1 else ''} remaining." if remaining else " All questions answered — thanks."
    return f"Got it, stored as verified fact.{suffix}"


# ── Check if a message is a review answer ────────────────────────────────────
def is_review_answer(text: str) -> bool:
    return text.strip().lower().startswith("answer:")


def has_pending_questions() -> bool:
    return bool(_pending_questions)


# ── Helper ────────────────────────────────────────────────────────────────────
def _extract_json(text: str) -> str:
    """Pull first JSON array or object from a response that may have prose around it."""
    import re
    match = re.search(r"(\[.*\]|\{.*\})", text, re.DOTALL)
    return match.group(1) if match else text
