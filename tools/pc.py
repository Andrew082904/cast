"""
PC control tools — run commands, open apps, browse directories, manage files.
Every write/execute operation passes through the safety reviewer before running.
"""

import asyncio
import os
import shutil
import subprocess
from pathlib import Path

from tools.safety import safety_check


# ── Run shell command ──────────────────────────────────────────────────────────

async def run_command(command: str, timeout: int = 30, context: str = "") -> dict:
    """
    Execute a shell command via PowerShell after safety review.
    Returns stdout, stderr, exit code, and the safety review result.
    """
    review = await safety_check(command, context)

    if not review["approved"]:
        return {
            "executed": False,
            "blocked_by": review["layer"],
            "risk_level": review["risk_level"],
            "reason": review["reason"],
            "injection_detected": review.get("injection_detected", False),
            "stdout": "",
            "stderr": "",
            "exit_code": None,
        }

    try:
        proc = await asyncio.create_subprocess_exec(
            "powershell", "-NoProfile", "-NonInteractive", "-Command", command,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=timeout)
        return {
            "executed": True,
            "risk_level": review["risk_level"],
            "stdout": stdout.decode("utf-8", errors="replace").strip(),
            "stderr": stderr.decode("utf-8", errors="replace").strip(),
            "exit_code": proc.returncode,
        }
    except asyncio.TimeoutError:
        try:
            proc.kill()
        except Exception:
            pass
        return {
            "executed": False,
            "reason": f"Command timed out after {timeout}s",
            "stdout": "",
            "stderr": "",
            "exit_code": -1,
        }
    except Exception as e:
        return {
            "executed": False,
            "reason": str(e),
            "stdout": "",
            "stderr": "",
            "exit_code": -1,
        }


# ── Open application ───────────────────────────────────────────────────────────

async def open_app(name_or_path: str) -> dict:
    """
    Launch an application by name (e.g. 'notepad', 'chrome', 'explorer') or full path.
    Uses PowerShell Start-Process. Does not wait for the app to close.
    """
    review = await safety_check(f"Start-Process \"{name_or_path}\"", context="opening application")

    if not review["approved"]:
        return {
            "launched": False,
            "reason": review["reason"],
            "risk_level": review["risk_level"],
        }

    try:
        subprocess.Popen(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command",
             f"Start-Process \"{name_or_path}\""],
            creationflags=subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP,
        )
        return {"launched": True, "app": name_or_path}
    except Exception as e:
        return {"launched": False, "reason": str(e)}


# ── List directory ─────────────────────────────────────────────────────────────

def list_directory(path: str = ".", show_hidden: bool = False) -> dict:
    """
    List contents of a directory. Returns files and subdirectories with sizes and dates.
    Read-only — no safety review needed.
    """
    p = Path(path).expanduser().resolve()
    if not p.exists():
        return {"error": f"Path does not exist: {path}"}
    if not p.is_dir():
        return {"error": f"Not a directory: {path}"}

    entries = {"path": str(p), "directories": [], "files": []}

    try:
        for item in sorted(p.iterdir()):
            if not show_hidden and item.name.startswith("."):
                continue
            try:
                stat = item.stat()
                info = {
                    "name": item.name,
                    "modified": __import__("datetime").datetime.fromtimestamp(stat.st_mtime).isoformat(),
                }
                if item.is_dir():
                    entries["directories"].append(info)
                else:
                    info["size_bytes"] = stat.st_size
                    entries["files"].append(info)
            except (PermissionError, OSError):
                continue
    except PermissionError:
        return {"error": f"Permission denied: {path}"}

    return entries


# ── Manage files ───────────────────────────────────────────────────────────────

async def manage_file(action: str, source: str, destination: str = "") -> dict:
    """
    Perform file operations: move, copy, delete, rename.
    action: "move" | "copy" | "delete" | "rename"
    All write/delete operations pass through safety review.
    """
    src = Path(source).expanduser().resolve()

    command_desc = f"{action} file: {source}" + (f" -> {destination}" if destination else "")
    review = await safety_check(command_desc, context=f"file management operation: {action}")

    if not review["approved"]:
        return {
            "success": False,
            "reason": review["reason"],
            "risk_level": review["risk_level"],
        }

    try:
        if action == "delete":
            if not src.exists():
                return {"success": False, "reason": f"File not found: {source}"}
            if src.is_dir():
                shutil.rmtree(src)
            else:
                src.unlink()
            return {"success": True, "deleted": str(src)}

        elif action in ("move", "rename"):
            if not destination:
                return {"success": False, "reason": "destination required for move/rename"}
            dst = Path(destination).expanduser().resolve()
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src), str(dst))
            return {"success": True, "moved": str(src), "to": str(dst)}

        elif action == "copy":
            if not destination:
                return {"success": False, "reason": "destination required for copy"}
            dst = Path(destination).expanduser().resolve()
            dst.parent.mkdir(parents=True, exist_ok=True)
            if src.is_dir():
                shutil.copytree(str(src), str(dst))
            else:
                shutil.copy2(str(src), str(dst))
            return {"success": True, "copied": str(src), "to": str(dst)}

        else:
            return {"success": False, "reason": f"Unknown action: {action}. Use move, copy, delete, or rename."}

    except PermissionError as e:
        return {"success": False, "reason": f"Permission denied: {e}"}
    except Exception as e:
        return {"success": False, "reason": str(e)}
