import asyncio
import httpx
from config import NTFY_URL, TWILIO_SID, TWILIO_TOKEN, TWILIO_FROM, TWILIO_TO


async def send_push_notification(message: str, title: str = "Shop AI") -> dict:
    async with httpx.AsyncClient(timeout=5) as client:
        resp = await client.post(
            NTFY_URL,
            content=message,
            headers={"Title": title},
        )
        return {"status": resp.status_code, "message": message}


async def send_sms(message: str) -> dict:
    if not TWILIO_SID:
        return {"error": "Twilio not configured"}
    async with httpx.AsyncClient(timeout=10) as client:
        resp = await client.post(
            f"https://api.twilio.com/2010-04-01/Accounts/{TWILIO_SID}/Messages.json",
            auth=(TWILIO_SID, TWILIO_TOKEN),
            data={"From": TWILIO_FROM, "To": TWILIO_TO, "Body": message},
        )
        resp.raise_for_status()
        return resp.json()


async def watch_print_job(printer: str, notify_method: str = "push", interval: int = 30) -> None:
    """
    Poll printer status until job completes, then notify.
    Runs as a background asyncio task.
    """
    from tools.printers import get_resin_print_status, get_fdm_print_status

    get_status = get_resin_print_status if printer == "resin" else get_fdm_print_status

    while True:
        await asyncio.sleep(interval)
        try:
            status = await get_status()
            # NanoDLP: check for "Finished" state
            # OctoPrint: check job.completion == 100
            done = (
                status.get("State") == "Finished"
                or (status.get("job", {}).get("completion") or 0) >= 100
            )
            if done:
                msg = f"{printer.title()} print job complete."
                if notify_method == "push":
                    await send_push_notification(msg)
                elif notify_method == "sms":
                    await send_sms(msg)
                break
        except Exception:
            pass  # device unreachable — keep polling
