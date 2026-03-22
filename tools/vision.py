"""
Vision tools — screenshot capture and basic image analysis.
"""

import base64
import os
from pathlib import Path
from datetime import datetime


def take_screenshot(save_path: str = None) -> dict:
    """Capture the full screen. Returns path and base64 of the image."""
    import pyautogui
    from PIL import Image
    import io

    if save_path is None:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        save_dir = Path(os.environ.get("USERPROFILE", "C:/Users/PC")) / "AppData/Local/Temp/stack_screenshots"
        save_dir.mkdir(parents=True, exist_ok=True)
        save_path = str(save_dir / f"screenshot_{ts}.png")

    img = pyautogui.screenshot()
    img.save(save_path)

    # Also encode as base64 for model consumption (resized to save tokens)
    img_small = img.resize((1280, 720))
    buf = io.BytesIO()
    img_small.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode()

    return {
        "path": save_path,
        "width": img.width,
        "height": img.height,
        "base64": b64,
    }


def screenshot_region(x: int, y: int, width: int, height: int) -> dict:
    """Capture a specific region of the screen."""
    import pyautogui
    import io

    img = pyautogui.screenshot(region=(x, y, width, height))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode()

    return {
        "region": {"x": x, "y": y, "width": width, "height": height},
        "base64": b64,
    }
