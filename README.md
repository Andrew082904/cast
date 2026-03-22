# Cast

A local AI agent that runs on consumer hardware. Not a chatbot — an agent that controls your PC, your workshop, and learns about you over time.

Built for makers, small shops, and anyone who wants a capable AI assistant without sending their data to the cloud.

## What it does

- **Conversational AI** — casual, context-aware chat with rolling conversation history
- **Deep thinking** — complex questions trigger extended reasoning with self-reflection
- **56 tools** — file management, PC control, web search, email, notifications, screenshots
- **Workshop hardware** — resin/FDM printers, lead casting pot, vulcanizer, curing station, ventilation
- **Persistent memory** — ChromaDB-backed semantic, episodic, and procedural memory
- **Desktop widget** — always-on-top frameless window with system tray
- **MCP server** — SSE/HTTP interface for Open WebUI and other MCP clients

## Hardware requirements

- **GPU:** NVIDIA RTX 3060 Ti (8 GB VRAM) or equivalent — anything with 8+ GB VRAM
- **RAM:** 32 GB DDR4
- **CPU:** Any modern 8-core (Ryzen 5800X, i7-12700, etc.)
- **OS:** Windows 11 with WSL2
- **Storage:** ~20 GB for model weights

This runs a 35-billion parameter model (Qwen3.5-35B-A3B) with only 3B active parameters per token via Mixture-of-Experts architecture. INT4 quantized experts, FP8 KV cache, AWQ attention — every byte of VRAM is accounted for.

## Architecture

```
Cast (Python, port 8001)          Krasis (Rust/Python/CUDA, port 8012)
+-----------------------+         +----------------------------------+
| FastAPI + WebSocket   |  HTTP   | MoE inference engine             |
| Agent runners         | ------> | INT4 experts, AWQ attention      |
| Tool execution        |         | FP8 KV cache, expert streaming   |
| ChromaDB memory       |         | OpenAI-compatible API            |
| Desktop widget        |         | GPU decode + DMA prefill         |
+-----------------------+         +----------------------------------+
         |
    56 tools
    (PC, printers, email, web, memory, ...)
```

**Cast** is the agent layer — conversation management, tool execution, memory, and the user interface.

**Krasis** is the inference engine — a hybrid Rust/Python/CUDA engine purpose-built for running large MoE models on consumer GPUs. It streams experts from RAM to VRAM via DMA, keeping only active parameters on the GPU.

## Setup

### 1. Clone and install Cast

```bash
git clone https://github.com/YOUR_USERNAME/cast.git
cd cast
python -m venv venv
venv\Scripts\activate    # Windows
pip install -r requirements.txt
```

### 2. Install Krasis (WSL2)

Krasis runs in WSL2 on Windows. Follow the [Krasis installation guide](https://github.com/krasis-ai/krasis) to set it up.

### 3. Download the model

```bash
# In WSL2
huggingface-cli download Qwen/Qwen3.5-35B-A3B --local-dir ~/.krasis/models/Qwen3.5-35B-A3B
```

### 4. Launch Krasis (WSL2 terminal)

```bash
KRASIS_NO_GRAPH=1 LD_LIBRARY_PATH=/usr/lib/wsl/lib:$LD_LIBRARY_PATH \
  ~/.krasis/venv/bin/python -m krasis.server \
  --model-path /home/$USER/.krasis/models/Qwen3.5-35B-A3B \
  --num-gpus 1 --gpu-expert-bits 4 --kv-cache-mb 128 \
  --kv-dtype fp8_e4m3 --attention-quant awq \
  --vram-safety-margin 1800 --port 8012 \
  --no-enable-thinking --no-hcs
```

Wait for `KRASIS SERVER READY` before proceeding.

### 5. Launch Cast (Windows terminal)

```bash
cd cast
python main.py
```

Cast starts on port 8001. Type in the terminal to chat, or open `http://localhost:8001/widget` in a browser.

## Configuration

Edit `config.py` to set up:
- Workshop equipment IPs (resin printer, FDM printer)
- Email accounts (Gmail, iCloud)
- Notification settings (ntfy, Twilio)
- System prompt and personality

## WSL2 notes

Running on WSL2 requires a few workarounds:
- `KRASIS_NO_GRAPH=1` — CUDA graph replay hits ILLEGAL_ADDRESS on WSL2
- `--no-hcs` — Hot Cache Strategy needs free VRAM that isn't available on 8 GB cards
- Kill Ollama and other GPU processes before launching (`taskkill /F /IM ollama.exe`)
- Windows desktop compositor uses ~1-1.5 GB VRAM — this is normal on a single-GPU setup

## Project structure

```
cast/
  main.py              # Event loop, FastAPI server, stdin chat
  config.py            # All configuration in one place
  mcp_server.py        # MCP SSE server for Open WebUI
  self_repair.py       # Self-monitoring and recovery
  widget.py            # Desktop widget launcher
  agents/
    runners.py         # LLM call layer (fast path, deep thinking, tool loop)
    news_ingest.py     # RSS feed ingestion
    bus.py             # Event bus
  tools/
    pc.py              # PC control (commands, apps, files)
    printers.py        # Resin + FDM printer control
    jig.py             # Casting jig calculations
    notifications.py   # Push + SMS notifications
    email.py           # Email checking and sending
    registry.py        # Tool dispatch
  memory/
    session.py         # Context building and event recording
  static/
    index.html         # Web UI
    widget.html        # Widget UI
```

## Credits

- **[Krasis](https://github.com/krasis-ai/krasis)** — MoE inference engine
- **[Qwen3.5-35B-A3B](https://huggingface.co/Qwen/Qwen3.5-35B-A3B)** — base model by Alibaba Qwen team
- Built with [Claude Code](https://claude.com/claude-code)

## License

MIT
