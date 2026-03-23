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

from config import KRASIS_URL, KRASIS_MODEL, SYSTEM_PROMPT, TOOL_PROMPT

log = logging.getLogger(__name__)

# ── Sampling defaults (shared between all paths) ────────────────────────────

SAMPLING_PARAMS = {
    "temperature": 0.3,
    "top_p": 0.9,
    "frequency_penalty": 0.5,
    "presence_penalty": 0.3,
    "repetition_penalty": 1.2,
}


# ── Thinking tag handling ────────────────────────────────────────────────────

def _strip_think_tags(text: str) -> str:
    """Remove <think>...</think> blocks and meta-preamble from model output."""
    stripped = re.sub(r"<think>.*?</think>\s*", "", text, flags=re.DOTALL)
    stripped = re.sub(r"^</think>\s*", "", stripped)
    # Strip meta-analysis preamble the model sometimes emits
    stripped = re.sub(r"^The user is [^\n]*\.\s*", "", stripped, count=1)
    stripped = re.sub(r"^(This|The) (system prompt|instruction|message|query|request) [^\n]*\.\s*", "", stripped, count=1)
    return stripped.strip()


# ── Meta-analysis detection ───────────────────────────────────────────────

_META_RE = re.compile(
    r"\b("
    r"system prompt|the prompt|the instruction|analyzing the|meta-analy"
    r"|the user is asking|appears to be a|seems to be asking"
    r"|let me (analyze|break down|examine|structure|draft|plan)"
    r"|I will (structure|ensure|interpret|make sure|generate|draft|address)"
    r"|response structure|getting started|how it works|benefits:"
    r"|role.{0,20}(cast|assistant|ai)|persona|character.{0,10}(defined|described)"
    r"|clarification of|this (implies|means|sounds like|emphasizes)"
    r"|the user.{0,20}(telling|asking|wants|mentioned|prompt)"
    r"|cloud.based|local (execution|ai)|no internet"
    r"|hardware requirements|software setup|model selection"
    r")\b", re.I
)

def _is_meta_analysis(text: str) -> bool:
    """Detect if the model is analyzing the prompt instead of answering."""
    if len(text) < 60:
        return False
    hits = len(_META_RE.findall(text))
    if hits >= 2:
        return True
    if re.search(r"\*\*Response Structure\*\*|\*\*Introduction:\*\*|\*\*Conclusion:\*\*", text):
        return True
    if re.search(r"breakdown of the response|I will (now )?generate the final", text, re.I):
        return True
    return False


def _is_prompt_echo(text: str) -> bool:
    """Detect if the model is echoing/riffing on the system prompt instead of answering."""
    lower = text.lower()
    # Direct system prompt echoes
    echo_phrases = [
        "you are a helpful assistant",
        "you are an ai assistant",
        "you run on his machine",
        "be casual, direct, and helpful",
        "short answers for simple questions",
        "go deep when it matters",
        "not the cloud",
    ]
    hits = sum(1 for p in echo_phrases if p in lower)
    if hits >= 2:
        return True
    # Model generating a role description instead of answering
    expert_count = lower.count("you are an expert")
    if expert_count >= 3:
        return True
    role_count = lower.count("you are a")
    if role_count >= 4:
        return True
    return False


def _is_input_echo(text: str, instruction: str) -> bool:
    """Detect if model just parroted the user's input back."""
    if not instruction or len(instruction) < 10:
        return False
    # Check if response is mostly the input repeated
    text_lower = text.strip().lower()
    inst_lower = instruction.strip().lower()
    if text_lower == inst_lower:
        return True
    # Check if the input appears as a large fraction of the output
    if inst_lower in text_lower and len(text_lower) < len(inst_lower) * 1.5:
        return True
    return False


def _is_history_repeat(text: str, history: list = None) -> bool:
    """Detect if model is repeating a previous response from conversation history."""
    if not history or len(text) < 50:
        return False
    text_stripped = text.strip()
    for msg in history:
        if msg.get("role") == "assistant" and msg.get("content", "").strip() == text_stripped:
            return True
    return False


def _is_bad_output(text: str, instruction: str = "", history: list = None) -> bool:
    """Combined check for all known failure modes."""
    return (_is_degenerate(text) or _is_meta_analysis(text)
            or _is_prompt_echo(text) or _is_input_echo(text, instruction)
            or _is_history_repeat(text, history))


def _extract_thinking(text: str) -> str:
    """Pull out just the thinking content (for reflection pass)."""
    match = re.search(r"<think>(.*?)</think>", text, flags=re.DOTALL)
    return match.group(1).strip() if match else ""


# ── Degenerate output detection ──────────────────────────────────────────────

def _is_degenerate(text: str) -> bool:
    """Detect if model output is repetitive garbage."""
    if not text or len(text) < 40:
        return False
    words = text.split()
    if len(words) < 10:
        return False
    from collections import Counter
    # Check if any single token is >50% of the output
    counts = Counter(words)
    most_common_word, most_common_count = counts.most_common(1)[0]
    if most_common_count / len(words) > 0.5:
        return True
    # Check for repeating short patterns (e.g. "no\nno\nno")
    lines = [l.strip() for l in text.strip().split("\n") if l.strip()]
    if len(lines) > 5:
        unique_lines = set(lines)
        if len(unique_lines) <= 2:
            return True
    # Check for repeating phrase patterns (e.g. "You are an expert in the field of X")
    # Extract 5-word prefixes from each sentence and look for repeats
    sentences = re.split(r'[.!\n]', text)
    sentences = [s.strip() for s in sentences if len(s.strip()) > 10]
    if len(sentences) >= 5:
        prefixes = []
        for s in sentences:
            w = s.split()[:5]
            if len(w) >= 4:
                prefixes.append(" ".join(w).lower())
        if prefixes:
            prefix_counts = Counter(prefixes)
            top_prefix, top_count = prefix_counts.most_common(1)[0]
            if top_count >= 4:
                return True
    return False


def _truncate_repetition(text: str) -> str:
    """If output has repetition, return just the unique prefix."""
    lines = text.split("\n")
    seen = set()
    result = []
    repeat_count = 0
    for line in lines:
        stripped = line.strip()
        if stripped in seen and stripped:
            repeat_count += 1
            if repeat_count > 2:
                break
        else:
            repeat_count = 0
            seen.add(stripped)
        result.append(line)
    return "\n".join(result).strip()


# ── Krasis API call ──────────────────────────────────────────────────────────

THINK_TOKEN_BUDGET = 1024  # max thinking tokens before we abort and use what we have

async def krasis_chat(
    messages: list,
    timeout: int = 600,
    max_tokens: int = 800,
    temperature: float = None,
    strip_thinking: bool = True,
) -> str:
    """Stream response from Krasis, capping thinking tokens at THINK_TOKEN_BUDGET."""
    payload = {
        "model": KRASIS_MODEL,
        "messages": messages,
        "stream": True,
        "max_tokens": max_tokens,
        **SAMPLING_PARAMS,
    }
    if temperature is not None:
        payload["temperature"] = temperature

    async with httpx.AsyncClient(timeout=timeout) as client:
        try:
            chunks = []
            in_think = False
            think_tokens = 0
            async with client.stream("POST", f"{KRASIS_URL}/chat/completions", json=payload) as resp:
                resp.raise_for_status()
                async for line in resp.aiter_lines():
                    if not line.startswith("data: "):
                        continue
                    data_str = line[6:].strip()
                    if data_str == "[DONE]":
                        break
                    try:
                        data = json.loads(data_str)
                        delta = data["choices"][0].get("delta", {})
                        token = delta.get("content", "")
                        if not token:
                            continue
                    except (json.JSONDecodeError, KeyError, IndexError):
                        continue

                    chunks.append(token)
                    full = "".join(chunks)
                    total_tokens = len(chunks)

                    # Log first few tokens to debug thinking detection
                    if total_tokens <= 3:
                        log.info(f"Token {total_tokens}: {repr(token)}")

                    # Track thinking state
                    if "<think>" in full and "</think>" not in full:
                        if not in_think:
                            log.info("Entered <think> block")
                        in_think = True
                    if "</think>" in full:
                        if in_think:
                            log.info(f"Exited </think> after {think_tokens} thinking tokens")
                        in_think = False

                    if in_think:
                        think_tokens += 1
                        if think_tokens >= THINK_TOKEN_BUDGET:
                            log.warning("Thinking token budget (%d) exceeded, aborting stream", THINK_TOKEN_BUDGET)
                            break

                    # Log progress every 500 tokens
                    if total_tokens % 500 == 0:
                        log.info(f"Stream progress: {total_tokens} total, {think_tokens} thinking, in_think={in_think}")

            raw = "".join(chunks)
            # If we aborted mid-think, close the tag so stripping works
            if in_think and "<think>" in raw and "</think>" not in raw:
                raw += "</think>"
            text = _strip_think_tags(raw) if strip_thinking else raw
            return text
        except httpx.HTTPStatusError as e:
            return f"API error: {e.response.status_code} - {e.response.reason_phrase}"
        except Exception as e:
            return f"Request error: {e}"


async def krasis_chat_raw(messages: list, **kwargs) -> str:
    """Same as krasis_chat but always returns raw output including think tags."""
    return await krasis_chat(messages, strip_thinking=False, **kwargs)


def get_streaming_payload(messages: list, max_tokens: int = 800) -> dict:
    """Build a streaming request payload with consistent sampling params."""
    return {
        "model": KRASIS_MODEL,
        "messages": messages,
        "stream": True,
        "max_tokens": max_tokens,
        **SAMPLING_PARAMS,
    }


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


# ── History flattening ────────────────────────────────────────────────────────

def _flatten_history(history: list, max_turns: int = 3) -> str:
    """Flatten recent chat history into a single text block for context.
    The INT4 model handles a single user message much better than multi-turn chat.
    """
    if not history:
        return ""
    # Take last N exchanges (user+assistant pairs)
    recent = history[-(max_turns * 2):]
    lines = []
    for msg in recent:
        role = "You" if msg["role"] == "assistant" else "User"
        lines.append(f"{role}: {msg['content']}")
    return "\n".join(lines)


# ── Single agent call (fast path) ───────────────────────────────────────────

async def call_agent(instruction: str, context: str = "", history: list = None) -> str:
    # Strategy: use assistant prefill (</think>) to skip the model's infinite thinking loop.
    # This forces it to answer immediately. Fall back to system prompt path only if needed.

    # Build context for the question
    parts = []
    conv_context = _flatten_history(history)
    if conv_context:
        parts.append(f"Previous conversation:\n{conv_context}\n")
    parts.append(f"Question: {instruction}")
    user_msg = "\n".join(parts)

    # Primary path: use </think> prefill to skip infinite thinking loop.
    # This exact format produced 3435 chars of real content in testing.
    force_messages = [
        {"role": "user", "content": user_msg},
        {"role": "assistant", "content": "</think>\n"},
    ]
    log.info(f"Sending prefilled prompt, ~{len(user_msg)} chars")
    result = await krasis_chat(force_messages, max_tokens=1200)
    log.info(f"Response: {len(result)} chars")

    # Only reject truly degenerate output (loops, prompt echoes)
    if result.strip() and not _is_degenerate(result) and not _is_prompt_echo(result) and not _is_input_echo(result, instruction):
        return result

    if result.strip():
        log.warning(f"Bad output from prefill path ({len(result)} chars), retrying with system prompt")
    else:
        log.warning("Empty response from prefill path, retrying with system prompt")

    # Retry: add system prompt context
    retry_messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Answer this directly: {instruction}"},
        {"role": "assistant", "content": "</think>\n"},
    ]
    result = await krasis_chat(retry_messages, max_tokens=1200)
    log.info(f"Retry response: {len(result)} chars")

    if not result.strip() or _is_degenerate(result):
        return "I'm having trouble with that one. Could you rephrase?"

    return result


async def call_agent_streaming(instruction: str, context: str = "", history: list = None):
    """
    Generator version of call_agent for streaming responses.
    Yields tokens as they come, with bad output detection + retry built in.
    """
    # Flatten history into user message — same approach as call_agent
    parts = []
    conv_context = _flatten_history(history)
    if conv_context:
        parts.append(f"Conversation so far:\n{conv_context}\n")
    if context:
        parts.append(context)
    parts.append(instruction)
    user_msg = "\n".join(parts)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_msg},
    ]

    payload = get_streaming_payload(messages)
    full_response = ""
    buffer = ""
    buffer_flushed = False
    in_think_block = False
    aborted = False

    try:
        async with httpx.AsyncClient(timeout=600) as client:
            async with client.stream("POST", f"{KRASIS_URL}/chat/completions", json=payload) as resp:
                async for line in resp.aiter_lines():
                    if line.startswith("data: "):
                        raw = line[6:]
                        if raw.strip() == "[DONE]":
                            break
                        try:
                            chunk = json.loads(raw)
                            token = chunk["choices"][0]["delta"].get("content", "")
                            if not token:
                                continue
                            full_response += token
                            if "<think>" in token:
                                in_think_block = True
                            if in_think_block:
                                if "</think>" in token:
                                    in_think_block = False
                                continue
                            if not buffer_flushed:
                                buffer += token
                                if len(buffer) >= 100:
                                    if _is_bad_output(buffer, instruction, history):
                                        log.warning("Bad output in buffer, aborting")
                                        aborted = True
                                        break
                                    yield {"type": "token", "data": buffer}
                                    buffer_flushed = True
                            else:
                                yield {"type": "token", "data": token}
                        except (json.JSONDecodeError, KeyError):
                            pass
        if not buffer_flushed and buffer and not aborted:
            if _is_bad_output(buffer, instruction, history):
                aborted = True
            else:
                yield {"type": "token", "data": buffer}
                buffer_flushed = True
    except Exception as e:
        yield {"type": "error", "data": str(e)}
        return

    full_response = _strip_think_tags(full_response)

    # Retry on any bad output
    if aborted or _is_bad_output(full_response, instruction, history):
        log.warning("Bad output detected, retrying with Q&A format")
        retry_prompt = "Answer this question directly and concisely:\n\n"
        if history and len(history) >= 2:
            last_user = history[-2].get("content", "") if history[-2].get("role") == "user" else ""
            last_asst = history[-1].get("content", "") if history[-1].get("role") == "assistant" else ""
            if last_user and last_asst:
                retry_prompt += f"Previous Q: {last_user}\nPrevious A: {last_asst}\n\nFollow-up: "
        retry_prompt += instruction
        qa_messages = [{"role": "user", "content": retry_prompt}]
        retry = await krasis_chat(qa_messages, max_tokens=1200)
        retry = _strip_think_tags(retry)
        if _is_bad_output(retry, instruction, history):
            retry = "I'm having trouble with that one. Could you rephrase?"
        for i in range(0, len(retry), 4):
            yield {"type": "token", "data": retry[i:i+4]}
        full_response = retry

    yield {"type": "done", "data": full_response}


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
    messages = [{"role": "system", "content": TOOL_PROMPT}]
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
