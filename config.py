from pathlib import Path

# ── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR    = Path(__file__).parent
CHROMA_DIR  = BASE_DIR / "data" / "chroma"
MEMORY_FILE = BASE_DIR / "data" / "memory.json"
LOG_DIR     = BASE_DIR / "data" / "logs"

# ── Krasis (OpenAI-compatible endpoint) ──────────────────────────────────────
KRASIS_URL   = "http://localhost:8012/v1"
KRASIS_MODEL = "Qwen3.5-35B-A3B"

# ── Workshop Equipment ────────────────────────────────────────────────────────
NANODLP_URL    = "http://192.168.1.100"   # update to your resin printer IP
OCTOPRINT_URL  = "http://192.168.1.101"   # update to your FDM printer IP
OCTOPRINT_KEY  = ""                        # OctoPrint API key
ALLOY_DENSITY  = 10.66                     # default casting alloy density g/cm³

# ── Email ─────────────────────────────────────────────────────────────────────
GMAIL_USER          = ""   # your.email@gmail.com
GMAIL_APP_PASSWORD  = ""   # Google app-specific password
ICLOUD_USER         = ""   # your.email@icloud.com (or @me.com)
ICLOUD_APP_PASSWORD = ""   # Apple app-specific password (appleid.apple.com)

# ── Notifications ─────────────────────────────────────────────────────────────
NTFY_TOPIC   = "stack-ai"
NTFY_URL     = f"https://ntfy.sh/{NTFY_TOPIC}"
TWILIO_SID   = ""
TWILIO_TOKEN = ""
TWILIO_FROM  = ""
TWILIO_TO    = ""

# ── System Prompt ─────────────────────────────────────────────────────────────
SYSTEM_PROMPT = (
    "You are Cast, Andrew's local AI assistant. You run on his machine, not the cloud. "
    "Be casual, direct, and helpful. Short answers for simple questions. Go deep when it matters."
)

# Extended prompt with tools - only injected when tool use is needed
TOOL_PROMPT = (
    "You are Cast, Andrew's AI assistant. "
    "To take actions, emit: TOOL_CALL: {\"name\": \"tool_name\", \"arguments\": {...}}\n"
    "Tools: run_command, open_app, list_directory, read_file, write_file, search_files, "
    "web_search, fetch_page, take_screenshot, retrieve_memory, store_semantic, "
    "send_push_notification, send_email, check_inbox, get_lead_pot_temp, trigger_ventilation."
)
