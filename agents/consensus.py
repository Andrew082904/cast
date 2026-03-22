"""
Consensus runner — runs multiple model instances in parallel and cross-checks answers.
Disagreement is a signal. Agreement is confidence.

Usage:
    result = await consensus_check("Should I trigger ventilation?", context)
    # returns ConsensusResult with answer, confidence, and any dissent
"""

import asyncio
import re
from dataclasses import dataclass, field

from agents.runners import ollama_chat
from config import AGENT_CONFIGS


@dataclass
class ConsensusResult:
    answer: str               # final answer to use
    confidence: str           # "high" | "medium" | "low"
    agreement: str            # "full" | "majority" | "none"
    responses: list[str]      # all raw responses
    dissent: list[str]        # responses that disagreed with majority
    escalate: bool = False    # True if no consensus — needs gemma or user


# ── Confidence extraction ─────────────────────────────────────────────────────
def extract_confidence(text: str) -> tuple[str, str]:
    """
    Pull CONFIDENCE: high|medium|low from end of response.
    Returns (clean_text, confidence_level).
    """
    match = re.search(r"CONFIDENCE:\s*(high|medium|low)[^\n]*", text, re.IGNORECASE)
    if match:
        level = match.group(1).lower()
        clean = text[:match.start()].strip()
        return clean, level
    return text.strip(), "medium"


# ── Core consensus function ───────────────────────────────────────────────────
async def consensus_check(
    instruction: str,
    context: str = "",
    agent: str = "orchestrator",   # which agent config to use for system prompt
    n: int = 3,                    # number of parallel instances
    model_override: str = None,    # use a specific model instead of agent's default
) -> ConsensusResult:
    """
    Run `n` parallel instances of the same model on the same instruction.
    Compare responses and return a ConsensusResult.
    """
    cfg = AGENT_CONFIGS[agent]
    model = model_override or cfg["model"]
    system = cfg["system"]
    user_msg = f"{context}\n\n{instruction}".strip() if context else instruction

    # Fire all instances in parallel
    raw_responses = await asyncio.gather(*[
        ollama_chat(model, system, user_msg)
        for _ in range(n)
    ])

    # Extract confidence from each
    parsed = [extract_confidence(r) for r in raw_responses]
    clean_responses = [p[0] for p in parsed]
    confidences     = [p[1] for p in parsed]

    # Simple majority: find most common response by semantic similarity
    # For now use exact-ish grouping — normalize whitespace and case
    def normalize(s: str) -> str:
        return " ".join(s.lower().split())

    groups: dict[str, list[int]] = {}
    for i, resp in enumerate(clean_responses):
        key = normalize(resp)[:200]  # first 200 chars as group key
        groups.setdefault(key, []).append(i)

    # Largest group wins
    majority_key = max(groups, key=lambda k: len(groups[k]))
    majority_indices = groups[majority_key]
    dissent_indices  = [i for i in range(n) if i not in majority_indices]

    majority_answer = clean_responses[majority_indices[0]]
    dissent_answers = [clean_responses[i] for i in dissent_indices]

    # Confidence scoring
    agreement_ratio = len(majority_indices) / n
    majority_conf   = confidences[majority_indices[0]]

    if agreement_ratio == 1.0:
        agreement = "full"
        confidence = "high" if majority_conf != "low" else "medium"
    elif agreement_ratio >= 0.66:
        agreement = "majority"
        confidence = "medium"
    else:
        agreement = "none"
        confidence = "low"

    escalate = agreement == "none" or confidence == "low"

    return ConsensusResult(
        answer=majority_answer,
        confidence=confidence,
        agreement=agreement,
        responses=clean_responses,
        dissent=dissent_answers,
        escalate=escalate,
    )


# ── Convenience wrappers ──────────────────────────────────────────────────────
async def verified_answer(
    instruction: str,
    context: str = "",
    agent: str = "orchestrator",
) -> tuple[str, bool]:
    """
    Returns (answer, needs_escalation).
    Use this as a drop-in for call_agent() where you want consensus.
    """
    result = await consensus_check(instruction, context, agent=agent)
    return result.answer, result.escalate


async def math_consensus(
    instruction: str,
    inputs: dict,
    context: str = "",
) -> ConsensusResult:
    """
    For math/calculation tasks — runs consensus on the code agent
    with independent derivation prompt injected.
    """
    derivation_prompt = (
        f"{instruction}\n\n"
        f"Given inputs: {inputs}\n"
        "Derive the answer independently from first principles. "
        "Show your calculation. "
        "End with: CONFIDENCE: high|medium|low — <reason>"
    )
    return await consensus_check(derivation_prompt, context, agent="code", n=3)
