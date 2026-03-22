"""
MCP Server — exposes all shop tools over SSE/HTTP.
Open WebUI connects here at http://localhost:8000/sse

Run standalone:  python mcp_server.py
Run alongside main loop: both can run in separate terminals,
or integrate via asyncio (see bottom of file).
"""

import asyncio
import json
import logging
from typing import Any

import uvicorn
from mcp.server import Server
from mcp.server.sse import SseServerTransport
from mcp.types import (
    Tool,
    TextContent,
    CallToolResult,
    ListToolsResult,
)
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.routing import Mount, Route

from tools.registry import execute_tool

log = logging.getLogger(__name__)

# ── MCP Server instance ───────────────────────────────────────────────────────
app = Server("shop-ai")

# ── Tool schemas ──────────────────────────────────────────────────────────────
# Each tool needs a name, description, and inputSchema (JSON Schema).
# These are what Open WebUI displays and validates against.

TOOL_SCHEMAS: list[Tool] = [

    # ── ESP32 ─────────────────────────────────────────────────────────────────
    Tool(
        name="get_lead_pot_temp",
        description="Get current temperature of the lead pot from ESP32 thermocouple.",
        inputSchema={"type": "object", "properties": {}, "required": []},
    ),
    Tool(
        name="trigger_ventilation",
        description="Turn on the ventilation fan relay for a specified duration.",
        inputSchema={
            "type": "object",
            "properties": {
                "duration_seconds": {
                    "type": "integer",
                    "description": "How long to run ventilation in seconds.",
                    "default": 300,
                }
            },
            "required": [],
        },
    ),
    Tool(
        name="trigger_curing_station",
        description="Turn on the UV curing station relay for a specified duration.",
        inputSchema={
            "type": "object",
            "properties": {
                "duration_seconds": {
                    "type": "integer",
                    "description": "How long to run UV curing in seconds.",
                    "default": 240,
                }
            },
            "required": [],
        },
    ),
    Tool(
        name="get_vulcanizer_status",
        description="Get current status and timer from the vulcanizer.",
        inputSchema={"type": "object", "properties": {}, "required": []},
    ),
    Tool(
        name="get_filament_status",
        description="Check filament runout sensor status on the FDM printer.",
        inputSchema={"type": "object", "properties": {}, "required": []},
    ),

    # ── Printers ──────────────────────────────────────────────────────────────
    Tool(
        name="get_resin_print_status",
        description="Get current status of the Saturn 3 Ultra resin printer via NanoDLP.",
        inputSchema={"type": "object", "properties": {}, "required": []},
    ),
    Tool(
        name="get_fdm_print_status",
        description="Get current status of the FDM printer via OctoPrint.",
        inputSchema={"type": "object", "properties": {}, "required": []},
    ),
    Tool(
        name="get_all_printer_status",
        description="Get status of both resin and FDM printers in one call.",
        inputSchema={"type": "object", "properties": {}, "required": []},
    ),
    Tool(
        name="pause_resin_print",
        description="Pause the current resin print job.",
        inputSchema={"type": "object", "properties": {}, "required": []},
    ),
    Tool(
        name="cancel_resin_print",
        description="Cancel the current resin print job.",
        inputSchema={"type": "object", "properties": {}, "required": []},
    ),
    Tool(
        name="start_fdm_print",
        description="Start an FDM print job by filename.",
        inputSchema={
            "type": "object",
            "properties": {
                "filename": {
                    "type": "string",
                    "description": "Filename of the gcode file on OctoPrint.",
                }
            },
            "required": ["filename"],
        },
    ),

    # ── PC Control ────────────────────────────────────────────────────────────
    Tool(
        name="run_command",
        description=(
            "Execute a PowerShell command on the PC. "
            "Every command is reviewed by a safety model before execution — "
            "harmful, destructive, or injection-risk commands are automatically blocked."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "PowerShell command to run."},
                "timeout": {"type": "integer", "description": "Max seconds to wait. Default 30.", "default": 30},
                "context": {"type": "string", "description": "Why this command is being run (helps safety reviewer).", "default": ""},
            },
            "required": ["command"],
        },
    ),
    Tool(
        name="open_app",
        description="Launch an application by name (e.g. 'notepad', 'chrome', 'explorer') or full path.",
        inputSchema={
            "type": "object",
            "properties": {
                "name_or_path": {"type": "string", "description": "App name or full executable path."},
            },
            "required": ["name_or_path"],
        },
    ),
    Tool(
        name="list_directory",
        description="List files and subdirectories at a given path. Read-only.",
        inputSchema={
            "type": "object",
            "properties": {
                "path":        {"type": "string",  "description": "Directory path. Defaults to current directory.", "default": "."},
                "show_hidden": {"type": "boolean", "description": "Include hidden files.", "default": False},
            },
            "required": [],
        },
    ),
    Tool(
        name="manage_file",
        description="Move, copy, delete, or rename a file or folder. Passes through safety review.",
        inputSchema={
            "type": "object",
            "properties": {
                "action":      {"type": "string", "description": "move | copy | delete | rename"},
                "source":      {"type": "string", "description": "Source file or folder path."},
                "destination": {"type": "string", "description": "Destination path (required for move, copy, rename).", "default": ""},
            },
            "required": ["action", "source"],
        },
    ),

    # ── Filesystem ────────────────────────────────────────────────────────────
    Tool(
        name="read_file",
        description="Read the contents of a file by path.",
        inputSchema={
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Absolute or relative file path."}
            },
            "required": ["path"],
        },
    ),
    Tool(
        name="write_file",
        description="Write content to a file. Creates directories if needed.",
        inputSchema={
            "type": "object",
            "properties": {
                "path":    {"type": "string", "description": "File path to write to."},
                "content": {"type": "string", "description": "Content to write."},
            },
            "required": ["path", "content"],
        },
    ),
    Tool(
        name="search_files",
        description="Search for files by name query under a root directory.",
        inputSchema={
            "type": "object",
            "properties": {
                "query":      {"type": "string",  "description": "Filename substring to search for."},
                "root":       {"type": "string",  "description": "Root directory to search. Defaults to current dir.", "default": "."},
                "extensions": {"type": "array",   "items": {"type": "string"}, "description": "Optional list of extensions to filter by, e.g. [\".stl\", \".py\"]"},
            },
            "required": ["query"],
        },
    ),
    Tool(
        name="get_recent_file_activity",
        description="Get the most recently modified files under a directory.",
        inputSchema={
            "type": "object",
            "properties": {
                "root": {"type": "string", "description": "Root directory. Defaults to current dir.", "default": "."},
                "n":    {"type": "integer", "description": "Number of files to return.", "default": 10},
            },
            "required": [],
        },
    ),

    # ── Jig ───────────────────────────────────────────────────────────────────
    Tool(
        name="scale_jig",
        description=(
            "Compute the uniform scale factor to hit a target weight for a jig STL. "
            "Uses 95/5 Pb/Sb alloy density (10.66 g/cm³) by default. "
            "Returns scale factor, current volume, and target volume."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "stl_path":       {"type": "string",  "description": "Path to the STL file."},
                "target_weight_g":{"type": "number",  "description": "Target weight in grams."},
                "alloy_density":  {"type": "number",  "description": "Alloy density in g/cm³. Defaults to 10.66.", "default": 10.66},
            },
            "required": ["stl_path", "target_weight_g"],
        },
    ),
    Tool(
        name="estimate_weight",
        description="Estimate the cast weight of a known volume using alloy density.",
        inputSchema={
            "type": "object",
            "properties": {
                "volume_cm3":    {"type": "number", "description": "Volume in cm³."},
                "alloy_density": {"type": "number", "description": "Alloy density in g/cm³. Defaults to 10.66.", "default": 10.66},
            },
            "required": ["volume_cm3"],
        },
    ),
    Tool(
        name="volume_for_weight",
        description="Calculate the required volume in cm³ to achieve a target weight.",
        inputSchema={
            "type": "object",
            "properties": {
                "weight_g":      {"type": "number", "description": "Target weight in grams."},
                "alloy_density": {"type": "number", "description": "Alloy density in g/cm³. Defaults to 10.66.", "default": 10.66},
            },
            "required": ["weight_g"],
        },
    ),

    # ── Notifications ─────────────────────────────────────────────────────────
    Tool(
        name="send_push_notification",
        description="Send a push notification to your phone via Ntfy.",
        inputSchema={
            "type": "object",
            "properties": {
                "message": {"type": "string", "description": "Notification body."},
                "title":   {"type": "string", "description": "Notification title.", "default": "Shop AI"},
            },
            "required": ["message"],
        },
    ),
    Tool(
        name="send_sms",
        description="Send an SMS via Twilio. Requires Twilio credentials in config.",
        inputSchema={
            "type": "object",
            "properties": {
                "message": {"type": "string", "description": "SMS body text."}
            },
            "required": ["message"],
        },
    ),

    # ── Memory ────────────────────────────────────────────────────────────────
    Tool(
        name="retrieve_memory",
        description="Semantic search over shop memory (semantic, episodic, procedural).",
        inputSchema={
            "type": "object",
            "properties": {
                "query":       {"type": "string",  "description": "Search query."},
                "n_results":   {"type": "integer", "description": "Number of results.", "default": 5},
                "memory_type": {"type": "string",  "description": "Filter by type: semantic | episodic | procedural | training", "default": ""},
                "topic":       {"type": "string",  "description": "Filter by topic.", "default": ""},
            },
            "required": ["query"],
        },
    ),
    Tool(
        name="store_semantic",
        description="Store a distilled fact into long-term semantic memory.",
        inputSchema={
            "type": "object",
            "properties": {
                "topic":      {"type": "string", "description": "Topic category, e.g. resin_profile"},
                "fact":       {"type": "string", "description": "The fact to store."},
                "confidence": {"type": "string", "description": "high | medium | low", "default": "medium"},
                "source":     {"type": "string", "description": "Where this fact came from.", "default": ""},
            },
            "required": ["topic", "fact"],
        },
    ),
    Tool(
        name="store_episodic",
        description="Record an event to episodic memory.",
        inputSchema={
            "type": "object",
            "properties": {
                "event_type": {"type": "string", "description": "Event category, e.g. print_failure"},
                "summary":    {"type": "string", "description": "What happened."},
                "outcome":    {"type": "string", "description": "Result or action taken."},
            },
            "required": ["event_type", "summary", "outcome"],
        },
    ),
    Tool(
        name="read_state",
        description="Read current runtime state from memory.json (devices, projects, settings).",
        inputSchema={"type": "object", "properties": {}, "required": []},
    ),
    Tool(
        name="write_state",
        description="Merge updates into the runtime state in memory.json.",
        inputSchema={
            "type": "object",
            "properties": {
                "updates": {"type": "object", "description": "Dict of state updates to merge in."}
            },
            "required": ["updates"],
        },
    ),
]


# ── Handlers ──────────────────────────────────────────────────────────────────
@app.list_tools()
async def list_tools() -> ListToolsResult:
    return ListToolsResult(tools=TOOL_SCHEMAS)


@app.call_tool()
async def call_tool(name: str, arguments: dict) -> CallToolResult:
    try:
        result = await execute_tool(name, arguments)
        text = json.dumps(result, indent=2) if not isinstance(result, str) else result
        return CallToolResult(content=[TextContent(type="text", text=text)])
    except Exception as e:
        log.error(f"Tool error [{name}]: {e}", exc_info=True)
        return CallToolResult(
            content=[TextContent(type="text", text=f"Error: {e}")],
            isError=True,
        )


# ── Starlette app (SSE transport) ─────────────────────────────────────────────
def build_starlette_app() -> Starlette:
    sse = SseServerTransport("/messages/")

    async def handle_sse(request: Request):
        async with sse.connect_sse(
            request.scope, request.receive, request._send
        ) as streams:
            await app.run(
                streams[0], streams[1], app.create_initialization_options()
            )

    return Starlette(
        routes=[
            Route("/sse", endpoint=handle_sse),
            Mount("/messages/", app=sse.handle_post_message),
        ]
    )


starlette_app = build_starlette_app()


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    uvicorn.run(starlette_app, host="0.0.0.0", port=8000, log_level="info")
