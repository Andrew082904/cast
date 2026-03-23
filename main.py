"""
Main event loop — always on, always watching.
Qwen3.5-35B-A3B (3B active MoE) via Krasis handles all tasks.
"""

import asyncio
import json
import logging
import uuid
from datetime import datetime

import httpx
import uvicorn
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
import traceback as _traceback

from config import LOG_DIR, BASE_DIR, KRASIS_URL, KRASIS_MODEL, SYSTEM_PROMPT
from agents.runners import call_agent, call_agent_deep, call_agent_streaming, agent_tool_loop, needs_deep_thinking, get_streaming_payload, _strip_think_tags, _is_degenerate, _is_meta_analysis, _is_bad_output, _SHALLOW_RE
from agents.news_ingest import news_ingest_loop
from tools.email import get_unseen_counts
from memory.session import build_context, record_event, read_state
from tools.notifications import send_push_notification

# ── Logging ───────────────────────────────────────────────────────────────────
LOG_DIR.mkdir(parents=True, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(LOG_DIR / "loop.log"),
        logging.StreamHandler(),
    ],
)
log = logging.getLogger(__name__)

# ── Fast router (zero LLM cost) ───────────────────────────────────────────────
import re as _re

_CODE_RE    = _re.compile(r'\b(write|fix|debug|code|script|function|program|python|bash|powershell|error|bug|run|execute|open|launch|start|close|kill|list|find|read|delete|move|copy|rename|create|folder|file|directory|app|application|website|browser|volume|screenshot|type|click)\b', _re.I)
_MEMORY_RE  = _re.compile(r'\b(remember|forget|recall|store|save|what did|have i|last time)\b', _re.I)

_OPEN_URL_RE  = _re.compile(r'\b(open|go to|navigate to|visit|launch)\b.*(https?://\S+|[\w-]+\.(com|org|net|io|dev|ai|co|uk|app))', _re.I)
_OPEN_APP_RE  = _re.compile(r'\b(open|launch|start)\s+(notepad|calculator|chrome|firefox|edge|explorer|spotify|discord|steam|vscode|code|terminal|cmd|powershell|obs|vlc|word|excel|paint)\b', _re.I)
_OPEN_SITE_RE = _re.compile(r'\b(open|go to|navigate to|visit|launch|show me)\b\s+(?:me\s+)?(\w[\w-]{1,30})\b', _re.I)

_SITES = {
    "youtube": "https://youtube.com",
    "google": "https://google.com",
    "gmail": "https://gmail.com",
    "github": "https://github.com",
    "reddit": "https://reddit.com",
    "twitter": "https://twitter.com",
    "x": "https://x.com",
    "netflix": "https://netflix.com",
    "twitch": "https://twitch.tv",
    "spotify": "https://open.spotify.com",
    "discord": "https://discord.com/app",
    "maps": "https://maps.google.com",
    "amazon": "https://amazon.com",
    "wikipedia": "https://wikipedia.org",
    "stack": "http://localhost:8001/widget",
}

async def try_direct_command(text: str) -> str | None:
    from tools.pc import open_app as _open_app
    m = _OPEN_URL_RE.search(text)
    if m:
        url = m.group(2)
        if not url.startswith("http"):
            url = "https://" + url
        result = await _open_app(url)
        return f"Opened {url}." if result.get("launched") else f"Failed: {result.get('reason')}"
    m = _OPEN_APP_RE.search(text)
    if m:
        app = m.group(2)
        result = await _open_app(app)
        return f"Opened {app}." if result.get("launched") else f"Failed: {result.get('reason')}"
    m = _OPEN_SITE_RE.search(text)
    if m:
        name = m.group(2).lower()
        url = _SITES.get(name, f"https://{name}.com")
        result = await _open_app(url)
        return f"Opened {url}." if result.get("launched") else f"Failed: {result.get('reason')}"
    return None

def needs_tools(text: str) -> bool:
    """True if the request likely needs tool execution."""
    return bool(_CODE_RE.search(text) or _MEMORY_RE.search(text))

# ── State ─────────────────────────────────────────────────────────────────────
model_ready: bool = False
_HISTORY_LIMIT = 10  # pairs — keep small to reduce prefill VRAM
conversation_history: list[dict] = []

# ── Event queue & pending responses ───────────────────────────────────────────
event_queue: asyncio.Queue = asyncio.Queue()
pending_responses: dict[str, asyncio.Future] = {}

# ── FastAPI ───────────────────────────────────────────────────────────────────
http_app = FastAPI()
http_app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

@http_app.get("/")
async def serve_ui():
    return FileResponse(BASE_DIR / "static" / "index.html")

@http_app.get("/widget")
async def serve_widget():
    return FileResponse(BASE_DIR / "static" / "widget.html")

@http_app.post("/chat/stream")
async def chat_stream_endpoint(request: Request):
    body = await request.json()
    text = body.get("text", "").strip()
    if not text:
        return JSONResponse({"error": "no text"}, status_code=400)

    async def generate():
        global conversation_history

        # Zero-latency direct commands
        direct = await try_direct_command(text)
        if direct:
            yield f"data: {json.dumps({'token': direct})}\n\n"
            yield f"data: {json.dumps({'done': True})}\n\n"
            conversation_history.append({"role": "user",      "content": text})
            conversation_history.append({"role": "assistant", "content": direct})
            return

        context = build_context(text)
        full_response = ""

        if needs_tools(text):
            # Tool loop — non-streaming, feed result as tokens
            try:
                full_response = await agent_tool_loop(
                    text, context,
                    history=conversation_history[-(_HISTORY_LIMIT * 2):]
                )
                for chunk in [full_response[i:i+4] for i in range(0, len(full_response), 4)]:
                    yield f"data: {json.dumps({'token': chunk})}\n\n"
            except Exception as e:
                yield f"data: {json.dumps({'error': str(e)})}\n\n"
        elif needs_deep_thinking(text):
            # Deep thinking — two-pass with reflection, non-streaming
            try:
                yield f"data: {json.dumps({'token': '[thinking deeply...] '})}\n\n"
                full_response = await call_agent_deep(
                    text, context,
                    history=conversation_history[-(_HISTORY_LIMIT * 2):]
                )
                for chunk in [full_response[i:i+4] for i in range(0, len(full_response), 4)]:
                    yield f"data: {json.dumps({'token': chunk})}\n\n"
            except Exception as e:
                yield f"data: {json.dumps({'error': str(e)})}\n\n"
        else:
            # Streaming chat with meta-analysis detection + auto-retry
            history_window = conversation_history[-(_HISTORY_LIMIT * 2):]
            async for event in call_agent_streaming(text, context, history=history_window):
                if event["type"] == "token":
                    yield f"data: {json.dumps({'token': event['data']})}\n\n"
                elif event["type"] == "error":
                    yield f"data: {json.dumps({'error': event['data']})}\n\n"
                elif event["type"] == "done":
                    full_response = event["data"]

        yield f"data: {json.dumps({'done': True})}\n\n"

        if full_response:
            conversation_history.append({"role": "user",      "content": text})
            conversation_history.append({"role": "assistant", "content": full_response})
            if len(conversation_history) > _HISTORY_LIMIT * 2:
                conversation_history = conversation_history[-(_HISTORY_LIMIT * 2):]

        record_event("user_message", text, full_response)

    return StreamingResponse(generate(), media_type="text/event-stream")

@http_app.get("/ready")
async def ready_endpoint():
    return {"ready": model_ready}

@http_app.get("/state")
async def state_endpoint():
    return read_state()

@http_app.get("/log")
async def log_endpoint():
    log_file = LOG_DIR / "loop.log"
    if not log_file.exists():
        return {"lines": []}
    with open(log_file, encoding="utf-8", errors="replace") as f:
        lines = f.readlines()
    return {"lines": [l.rstrip() for l in lines[-30:]]}

# ── Background memory storage ─────────────────────────────────────────────────
async def _async_memory_store(user_text: str, response: str) -> None:
    try:
        await call_agent(
            f"User asked: {user_text}\nResponse: {response}\n"
            "If this contains a fact, preference, or event worth remembering, store it. Otherwise do nothing.",
        )
    except Exception as e:
        log.warning(f"Memory store failed: {e}")

# ── Scheduled distillation ────────────────────────────────────────────────────
async def handle_scheduled_check() -> None:
    log.info("Scheduled memory distillation")
    try:
        await call_agent(
            "Review the most recent episodic events. "
            "If you see repeating patterns worth storing as permanent facts, store them as semantic memories. "
            "Otherwise do nothing."
        )
    except Exception as e:
        log.warning(f"Scheduled check failed: {e}")

async def email_monitor_loop(interval: int = 900) -> None:
    """Check for unseen emails every 15 min. Push notify if new mail arrives."""
    last_counts: dict = {}
    while True:
        await asyncio.sleep(interval)
        try:
            counts = await get_unseen_counts()
            for account, count in counts.items():
                prev = last_counts.get(account, count)
                if count > prev:
                    new = count - prev
                    await send_push_notification(
                        f"New mail ({account})",
                        f"{new} new email{'s' if new > 1 else ''} in {account}",
                    )
            last_counts = counts
        except Exception as e:
            log.warning(f"Email monitor error: {e}")


async def scheduled_check_loop(interval: int = 300) -> None:
    while True:
        await asyncio.sleep(interval)
        await handle_scheduled_check()

# ── Event loop (stdin dev mode) ───────────────────────────────────────────────
async def stdin_loop() -> None:
    import sys
    loop = asyncio.get_event_loop()
    chat_history = []  # rolling conversation history
    while True:
        line = await loop.run_in_executor(None, sys.stdin.readline)
        text = line.strip()
        if not text:
            continue
        # Handle simple greetings locally (model degenerates on these)
        if _SHALLOW_RE.match(text.strip()):
            import random
            _greetings = [
                "Hey, what's up?",
                "Hey Andrew. What are you working on?",
                "What's going on?",
                "Hey. Need anything?",
                "Yo. What can I do for you?",
            ]
            result = random.choice(_greetings)
            print(f"\nAI: {result}\n")
            chat_history.append({"role": "user", "content": text})
            chat_history.append({"role": "assistant", "content": result})
            record_event("user_message", text, result)
            continue
        # Zero-latency direct commands (open apps/sites)
        direct = await try_direct_command(text)
        if direct:
            print(f"\nAI: {direct}\n")
            chat_history.append({"role": "user", "content": text})
            chat_history.append({"role": "assistant", "content": direct})
            record_event("user_message", text, direct)
            continue
        # Skip context for now — ChromaDB context confuses the quantized model
        context = ""
        if needs_tools(text):
            result = await agent_tool_loop(text, context, history=chat_history)
        else:
            result = await call_agent(text, context, history=chat_history)
        print(f"\nAI: {result}\n")
        # Keep conversation history (last 20 turns to fit context window)
        chat_history.append({"role": "user", "content": text})
        chat_history.append({"role": "assistant", "content": result})
        if len(chat_history) > 20:
            chat_history = chat_history[-20:]
        record_event("user_message", text, result)

# ── Model warmup ──────────────────────────────────────────────────────────────
async def warmup_model() -> None:
    global model_ready
    log.info(f"Warming up {KRASIS_MODEL}...")
    try:
        async with httpx.AsyncClient(timeout=300) as client:
            # Stream warmup so we can abort if thinking runs away
            async with client.stream("POST", f"{KRASIS_URL}/chat/completions", json={
                "model": KRASIS_MODEL,
                "messages": [{"role": "user", "content": "x"}],
                "stream": True,
                "max_tokens": 1,
            }) as resp:
                resp.raise_for_status()
                token_count = 0
                async for line in resp.aiter_lines():
                    if not line.startswith("data: "):
                        continue
                    if line.strip() == "data: [DONE]":
                        break
                    token_count += 1
                    if token_count > 50:
                        log.info("Warmup generated enough tokens, aborting stream.")
                        break
        log.info(f"{KRASIS_MODEL} ready.")
    except Exception as e:
        log.warning(f"Warmup failed (Krasis may still be loading): {e}")
    model_ready = True

# ── Entry point ───────────────────────────────────────────────────────────────
async def main() -> None:
    log.info("Cast starting - single model mode.")
    (BASE_DIR / "static").mkdir(exist_ok=True)
    ui_server = uvicorn.Server(uvicorn.Config(http_app, host="0.0.0.0", port=8001, log_level="warning"))
    await asyncio.gather(
        warmup_model(),
        # scheduled_check_loop(),
        # news_ingest_loop(interval_hours=4),
        # email_monitor_loop(interval=900),
        stdin_loop(),
        ui_server.serve(),
    )

if __name__ == "__main__":
    asyncio.run(main())
