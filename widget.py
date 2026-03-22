"""
Desktop widget launcher.
- Auto-starts main.py backend if not running
- Frameless always-on-top window
- Close button hides to system tray instead of quitting
- Tray icon: left-click to show/hide, right-click for menu
"""

import os
import sys
import time
import threading
import subprocess
from pathlib import Path

import httpx
import webview
import pystray
from PIL import Image, ImageDraw

BASE_DIR = Path(__file__).parent


# ── Tray icon image (amber dot on dark background) ────────────────────────────
def make_tray_icon() -> Image.Image:
    img = Image.new("RGBA", (64, 64), (8, 10, 13, 255))
    draw = ImageDraw.Draw(img)
    draw.ellipse([16, 16, 48, 48], fill=(224, 123, 16, 255))
    return img


# ── Backend management ────────────────────────────────────────────────────────
def is_backend_running() -> bool:
    try:
        httpx.get("http://localhost:8001/state", timeout=2)
        return True
    except Exception:
        return False


def start_backend():
    venv_python = BASE_DIR / "venv" / "Scripts" / "python.exe"
    python = str(venv_python) if venv_python.exists() else sys.executable
    subprocess.Popen(
        [python, str(BASE_DIR / "main.py")],
        cwd=str(BASE_DIR),
        creationflags=subprocess.CREATE_NO_WINDOW,
    )


def wait_for_backend(timeout: int = 30) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if is_backend_running():
            return True
        time.sleep(0.5)
    return False


# ── Widget API (called from JS) ───────────────────────────────────────────────
class WidgetApi:
    def __init__(self, win_ref: list):
        self._win = win_ref

    def close(self):
        """Hide to tray instead of destroying."""
        w = self._win[0]
        if w:
            w.hide()

    def minimize(self):
        w = self._win[0]
        if w:
            w.minimize()


# ── Tray ──────────────────────────────────────────────────────────────────────
def run_tray(win_ref: list, tray_ref: list):
    def on_show(icon, item):
        w = win_ref[0]
        if w:
            w.show()

    def on_quit(icon, item):
        icon.stop()
        w = win_ref[0]
        if w:
            w.destroy()

    menu = pystray.Menu(
        pystray.MenuItem("Show", on_show, default=True),
        pystray.MenuItem("Quit", on_quit),
    )
    icon = pystray.Icon("STACK", make_tray_icon(), "STACK", menu)
    tray_ref[0] = icon
    icon.run()


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    if not is_backend_running():
        print("Starting backend...")
        start_backend()
        if not wait_for_backend():
            print("Backend failed to start within 30s")
            sys.exit(1)
        print("Backend ready.")

    win_ref  = [None]
    tray_ref = [None]
    api = WidgetApi(win_ref)

    # Start tray in background thread
    tray_thread = threading.Thread(target=run_tray, args=(win_ref, tray_ref), daemon=True)
    tray_thread.start()

    window = webview.create_window(
        title="STACK",
        url="http://localhost:8001/widget",
        width=360,
        height=580,
        frameless=True,
        on_top=True,
        background_color="#080a0d",
        js_api=api,
        min_size=(300, 420),
    )
    win_ref[0] = window
    webview.start(gui='edgechromium', debug=False)

    # webview exited — stop tray too
    if tray_ref[0]:
        tray_ref[0].stop()


if __name__ == "__main__":
    main()
