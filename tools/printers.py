import httpx
from config import NANODLP_URL, OCTOPRINT_URL


# ── Resin (NanoDLP via Pi 4) ──────────────────────────────────────────────────
async def get_resin_print_status() -> dict:
    async with httpx.AsyncClient(timeout=5) as client:
        resp = await client.get(f"{NANODLP_URL}/api/status")
        resp.raise_for_status()
        return resp.json()


async def pause_resin_print() -> dict:
    async with httpx.AsyncClient(timeout=5) as client:
        resp = await client.post(f"{NANODLP_URL}/api/pause")
        resp.raise_for_status()
        return resp.json()


async def cancel_resin_print() -> dict:
    async with httpx.AsyncClient(timeout=5) as client:
        resp = await client.post(f"{NANODLP_URL}/api/cancel")
        resp.raise_for_status()
        return resp.json()


# ── FDM (OctoPrint / Moonraker) ───────────────────────────────────────────────
async def get_fdm_print_status() -> dict:
    async with httpx.AsyncClient(timeout=5) as client:
        resp = await client.get(f"{OCTOPRINT_URL}/api/job")
        resp.raise_for_status()
        return resp.json()


async def start_fdm_print(filename: str) -> dict:
    async with httpx.AsyncClient(timeout=5) as client:
        resp = await client.post(
            f"{OCTOPRINT_URL}/api/files/local/{filename}",
            json={"command": "select", "print": True},
        )
        resp.raise_for_status()
        return resp.json()


# ── Combined ──────────────────────────────────────────────────────────────────
async def get_all_printer_status() -> dict:
    import asyncio
    resin, fdm = await asyncio.gather(
        get_resin_print_status(),
        get_fdm_print_status(),
        return_exceptions=True,
    )
    return {
        "resin": resin if not isinstance(resin, Exception) else {"error": str(resin)},
        "fdm":   fdm   if not isinstance(fdm,   Exception) else {"error": str(fdm)},
    }
