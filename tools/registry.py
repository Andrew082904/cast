"""
Tool registry — maps tool names to async callables.
The code agent emits TOOL_CALL: {"name": "...", "arguments": {...}}
execute_tool() dispatches here.
"""

from tools.filesystem import (
    read_file,
    write_file,
    search_files,
    get_recent_file_activity,
)
from tools.pc import (
    run_command,
    open_app,
    list_directory,
    manage_file,
)
from tools.notifications import send_push_notification
from tools.email import check_inbox, search_email, send_email
from tools.search import web_search, fetch_page
from tools.vision import take_screenshot, screenshot_region
from memory.chroma_client import retrieve, store_semantic, store_episodic, store_procedural
from memory.session import read_state, write_state, record_event

TOOLS = {
    # Filesystem
    "read_file":                read_file,
    "write_file":               write_file,
    "search_files":             search_files,
    "get_recent_file_activity": get_recent_file_activity,
    # PC control
    "run_command":              run_command,
    "open_app":                 open_app,
    "list_directory":           list_directory,
    "manage_file":              manage_file,
    # Web
    "web_search":               web_search,
    "fetch_page":               fetch_page,
    # Vision
    "take_screenshot":          take_screenshot,
    "screenshot_region":        screenshot_region,
    # Notifications
    "send_push_notification":   send_push_notification,
    # Email
    "check_inbox":              check_inbox,
    "search_email":             search_email,
    "send_email":               send_email,
    # Memory
    "retrieve_memory":          retrieve,
    "store_semantic":           store_semantic,
    "store_episodic":           store_episodic,
    "store_procedural":         store_procedural,
    "read_state":               read_state,
    "write_state":              write_state,
    "record_event":             record_event,
}


async def execute_tool(name: str, arguments: dict) -> object:
    fn = TOOLS.get(name)
    if fn is None:
        return {"error": f"Unknown tool: {name}"}
    import asyncio, inspect
    if inspect.iscoroutinefunction(fn):
        return await fn(**arguments)
    return fn(**arguments)


def list_tools() -> list[str]:
    return sorted(TOOLS.keys())
