"""
Self-repair -catches exceptions from the event loop, asks deepseek-r1:8b
to diagnose and patch the broken file, reloads the module, retries the event.
"""

import importlib
import logging
import sys
import traceback
from pathlib import Path

from config import BASE_DIR
from agents.runners import call_agent
from memory.chroma_client import store_training_pair

log = logging.getLogger(__name__)

# Never auto-patch these -they're too core to touch without a human
_PROTECTED = {"main.py", "config.py", "self_repair.py"}

# How many times we'll attempt repair on the same event
MAX_REPAIR_ATTEMPTS = 2


async def attempt_repair(exc: Exception, tb_str: str) -> bool:
    """
    Diagnose the exception, patch the offending file, reload the module.
    Returns True if a patch was written.
    """
    target = _extract_file(tb_str)
    if not target:
        log.warning("self_repair: could not identify a patchable file in traceback")
        return False

    if target.name in _PROTECTED:
        log.warning(f"self_repair: {target.name} is protected -skipping auto-patch")
        return False

    try:
        source = target.read_text(encoding="utf-8")
    except Exception as e:
        log.error(f"self_repair: could not read {target}: {e}")
        return False

    log.info(f"self_repair: asking reasoning agent to fix {target.name}")

    prompt = (
        f"A Python runtime error occurred. Diagnose the root cause and return a fixed version of the file.\n\n"
        f"TRACEBACK:\n{tb_str}\n\n"
        f"FILE: {target.name}\n"
        f"FULL SOURCE:\n{source}\n\n"
        f"Rules:\n"
        f"- Return ONLY the complete corrected Python source file\n"
        f"- No markdown fences, no explanation, no preamble\n"
        f"- Start with the very first line of the file\n"
        f"- Make the minimal change that fixes the error"
    )

    response = await call_agent(prompt, "")
    if not response or not response.strip():
        log.warning("self_repair: reasoning agent returned empty response")
        return False

    fixed_source = _strip_fences(response)

    if fixed_source.strip() == source.strip():
        log.info("self_repair: model returned identical source -no patch needed or model gave up")
        return False

    try:
        target.write_text(fixed_source, encoding="utf-8")
    except Exception as e:
        log.error(f"self_repair: write failed: {e}")
        return False

    reloaded = _reload_module(target)
    log.info(f"self_repair: patched {target.name} (reloaded={reloaded})")

    # Store the fix as a training pair -builds a library of known issues over time
    try:
        store_training_pair(
            instruction=f"Fix this Python error:\n{tb_str[:600]}",
            response=fixed_source,
            agent="self_repair",
            quality="applied",
        )
    except Exception:
        pass

    # Ntfy notification -non-blocking
    try:
        from tools.notifications import send_push_notification
        await send_push_notification(
            f"Auto-patched {target.name}. Retrying event.",
            title="Shop AI -Self-Repair",
        )
    except Exception:
        pass

    return True


def _extract_file(tb_str: str) -> Path | None:
    """
    Walk the traceback lines and return the last Stack file mentioned.
    Ignores site-packages and anything outside BASE_DIR.
    """
    base = str(BASE_DIR).replace("\\", "/").lower()
    candidate = None
    for line in tb_str.splitlines():
        normalized = line.replace("\\", "/")
        if 'File "' in normalized and base in normalized.lower():
            try:
                start = normalized.index('File "') + 6
                end = normalized.index('"', start)
                path = Path(normalized[start:end])
                if path.exists() and path.suffix == ".py":
                    candidate = path
            except ValueError:
                continue
    return candidate


def _strip_fences(text: str) -> str:
    """Remove markdown code fences if the model wrapped its output."""
    lines = text.strip().splitlines()
    if lines and lines[0].startswith("```"):
        lines = lines[1:]
    if lines and lines[-1].strip().startswith("```"):
        lines = lines[:-1]
    return "\n".join(lines)


def _reload_module(file_path: Path) -> bool:
    """Reload the module in sys.modules that corresponds to the patched file."""
    try:
        rel = file_path.relative_to(BASE_DIR)
        module_name = ".".join(rel.with_suffix("").parts)
        if module_name in sys.modules:
            importlib.reload(sys.modules[module_name])
            return True
    except Exception as e:
        log.debug(f"self_repair: reload skipped: {e}")
    return False
