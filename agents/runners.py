"""
Agent execution layer - Qwen3.5-35B-A3B via Krasis (OpenAI-compatible API).
- krasis_chat()       raw API call (configurable token budget)
- call_agent()        call the model with an instruction and optional context
- call_agent_deep()   call with extended thinking + self-reflection for harder questions
- agent_tool_loop()   call model, handle TOOL_CALL: lines, return final result
"""

import json
import logging
import re

import httpx

from config import KRASIS_URL, KRASIS_MODEL, SYSTEM_PROMPT

log = logging.getLogger(__name__)

# ── Thinking tag handling ────────────────────────────────────────────────────

def _strip_think_tags(text: str) -> str:
    """Remove <think>...</think> blocks from model output."""
    stripped = re.sub(r"<think>.*?</think>\s*", "", text, flags=re.DOTALL)
    stripped = re.sub(r"^</think>\s*", "", stripped)
    return stripped.strip()


def _extract_thinking(text: str) -> str:
    """Pull out just the thinking content (for reflection pass)."""
    match = re.search(r"<think>(.*?)</think>", text, flags=re.DOTALL)
    return match.group(1).strip() if match else ""


# ── Krasis API call ──────────────────────────────────────────────────────────

async def krasis_chat(
    messages: list,
    timeout: int = 600,
    max_tokens: int = 800,
    temperature: float = 0.5,
    strip_thinking: bool = True,
) -> str:
    payload = {
        "model": KRASIS_MODEL,
        "messages": messages,
        "stream": False,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "repetition_penalty": 1.15,
    }
    async with httpx.AsyncClient(timeout=timeout) as client:
        try:
            resp = await client.post(f"{KRASIS_URL}/chat/completions", json=payload)
            resp.raise_for_status()
            data = resp.json()
            raw = data["choices"][0]["message"]["content"]
            return _strip_think_tags(raw) if strip_thinking else raw
        except httpx.HTTPStatusError as e:
            return f"API error: {e.response.status_code} - {e.response.reason_phrase}"
        except Exception as e:
            return f"Request error: {e}"


async def krasis_chat_raw(messages: list, **kwargs) -> str:
    """Same as krasis_chat but always returns raw output including think tags."""
    return await krasis_chat(messages, strip_thinking=False, **kwargs)


# ── Complexity classifier ────────────────────────────────────────────────────

_DEEP_RE = re.compile(
    r"\b("
    r"explain|why|how does|what happens|compare|difference|trade.?off|pros.?cons"
    r"|analyze|think about|walk me through|break down|deep dive"
    r"|design|architect|plan|strategy|approach"
    r"|debug|troubleshoot|diagnose|figure out|solve"
    r"|write.*(code|script|function|program|class)"
    r"|implement|build|create.*(system|tool|app|api)"
    r"|opinion|recommend|suggest|best way|should i"
    r"|what if|could you|would it"
    r")\b", re.I
)

_SHALLOW_RE = re.compile(
    r"^(hi|hey|hello|sup|yo|thanks|thank you|ok|okay|sure|yep|nope|bye|good|cool|nice|lol|haha)\s*[.!?]*$",
    re.I,
)

def needs_deep_thinking(text: str) -> bool:
    """Decide if a message warrants extended thinking + reflection."""
    if _SHALLOW_RE.match(text.strip()):
        return False
    if len(text.split()) < 4 and not _DEEP_RE.search(text):
        return False
    return bool(_DEEP_RE.search(text))


# ── Single agent call (fast path) ───────────────────────────────────────────

async def call_agent(instruction: str, context: str = "", history: list = None) -> str:
    user_msg = f"{context}\n\n{instruction}".strip() if context else instruction
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    if history:
        messages.extend(history)
    messages.append({"role": "user", "content": user_msg})
    return await krasis_chat(messages)


# ── Deep call with self-reflection ───────────────────────────────────────────

async def call_agent_deep(instruction: str, context: str = "", history: list = None) -> str:
    """
    Extended thinking path:
    1. Let the model think with a large token budget (3000 tokens)
    2. Get the raw response including thinking
    3. Feed both the thinking AND response back for self-critique
    4. Return the refined answer
    """
    user_msg = f"{context}\n\n{instruction}".strip() if context else instruction
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    if history:
        messages.extend(history)
    messages.append({"role": "user", "content": user_msg})

    # Pass 1: extended thinking with large budget
    raw = await krasis_chat_raw(messages, max_tokens=3000, temperature=0.6)
    thinking = _extract_thinking(raw)
    first_answer = _strip_think_tags(raw)

    # If thinking was trivial or empty, no point reflecting - just return
    if not thinking or len(thinking) < 50:
        return first_answer

    # Pass 2: self-reflection
    reflection_messages = [
        {"role": "system", "content": (
            "You are reviewing your own response for accuracy and completeness. "
            "Be critical. If the answer is good, return it unchanged. "
            "If you spot errors, gaps, or a better way to say it, fix it. "
            "Return ONLY the final answer - no meta-commentary about the review process."
        )},
        {"role": "user", "content": (
            f"Original question: {instruction}\n\n"
            f"Your reasoning:\n{thinking}\n\n"
            f"Your answer:\n{first_answer}\n\n"
            "Review this. Is it accurate and complete? Return the final answer."
        )},
    ]

    refined = await krasis_chat(reflection_messages, max_tokens=2000, temperature=0.3)

    # If reflection failed or returned garbage, fall back to first answer
    if not refined or refined.startswith(("API error", "Request error")) or len(refined) < 10:
        return first_answer

    log.info(f"Deep thinking: {len(thinking)} chars reasoning, reflected and refined")
    return refined


# ── Tool call loop ───────────────────────────────────────────────────────────

async def agent_tool_loop(instruction: str, context: str = "", history: list = None) -> str:
    """
    Run the model with tool execution. If it emits TOOL_CALL: lines, execute them
    and feed results back until no more tool calls remain. Max 8 iterations.
    Uses extended token budget since tool tasks are inherently complex.
    """
    from tools.registry import execute_tool

    user_msg = f"{context}\n\n{instruction}".strip() if context else instruction
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    if history:
        messages.extend(history)
    messages.append({"role": "user", "content": user_msg})

    content = ""
    for _ in range(8):
        content = await krasis_chat(messages, max_tokens=2000)
        messages.append({"role": "assistant", "content": content})

        tool_calls = re.findall(r"TOOL_CALL:\s*(\{.+?\})", content, re.DOTALL)
        if not tool_calls:
            break

        for raw in tool_calls:
            try:
                call = json.loads(raw)
                result = await execute_tool(call["name"], call.get("arguments", {}))
                messages.append({
                    "role": "user",
                    "content": f"Tool result for {call['name']}: {json.dumps(result)}",
                })
            except Exception as e:
                messages.append({
                    "role": "user",
                    "content": f"Tool error: {e}",
                })

    return content
