"""
Email tool — IMAP read + SMTP send for Gmail and iCloud.
Synchronous imaplib/smtplib wrapped in asyncio.to_thread().
"""

import asyncio
import imaplib
import re
import smtplib
from email import message_from_bytes
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from email.header import decode_header

from config import GMAIL_USER, GMAIL_APP_PASSWORD, ICLOUD_USER, ICLOUD_APP_PASSWORD

# ── Account definitions ───────────────────────────────────────────────────────
_ACCOUNTS = {
    "gmail": {
        "imap_host": "imap.gmail.com",
        "imap_port": 993,
        "smtp_host": "smtp.gmail.com",
        "smtp_port": 587,
        "user":     lambda: GMAIL_USER,
        "password": lambda: GMAIL_APP_PASSWORD,
    },
    "icloud": {
        "imap_host": "imap.mail.me.com",
        "imap_port": 993,
        "smtp_host": "smtp.mail.me.com",
        "smtp_port": 587,
        "user":     lambda: ICLOUD_USER,
        "password": lambda: ICLOUD_APP_PASSWORD,
    },
}


# ── Helpers ───────────────────────────────────────────────────────────────────
def _decode_header_value(raw: str) -> str:
    parts = decode_header(raw or "")
    out = []
    for chunk, enc in parts:
        if isinstance(chunk, bytes):
            out.append(chunk.decode(enc or "utf-8", errors="replace"))
        else:
            out.append(chunk)
    return "".join(out)


def _extract_body(msg) -> str:
    if msg.is_multipart():
        for part in msg.walk():
            ct = part.get_content_type()
            if ct == "text/plain":
                payload = part.get_payload(decode=True)
                if payload:
                    return payload.decode(errors="replace")[:1500]
            if ct == "text/html":
                payload = part.get_payload(decode=True)
                if payload:
                    raw = payload.decode(errors="replace")
                    return re.sub(r"<[^>]+>", " ", raw)[:1500]
    else:
        payload = msg.get_payload(decode=True)
        if payload:
            return payload.decode(errors="replace")[:1500]
    return ""


def _account_names(account: str) -> list[str]:
    if account == "all":
        return list(_ACCOUNTS.keys())
    if account in _ACCOUNTS:
        return [account]
    return []


# ── IMAP operations (sync, run in thread) ────────────────────────────────────
def _imap_fetch(account_name: str, n: int, search: str = "ALL") -> list[dict]:
    cfg = _ACCOUNTS[account_name]
    user, password = cfg["user"](), cfg["password"]()
    if not user or not password:
        return [{"error": f"{account_name} credentials not configured"}]

    results = []
    try:
        with imaplib.IMAP4_SSL(cfg["imap_host"], cfg["imap_port"]) as imap:
            imap.login(user, password)
            imap.select("INBOX", readonly=True)
            _, data = imap.search(None, search)
            uids = data[0].split()
            recent = uids[-n:] if len(uids) >= n else uids
            for uid in reversed(recent):
                _, msg_data = imap.fetch(uid, "(RFC822)")
                if not msg_data or not msg_data[0]:
                    continue
                raw = msg_data[0][1]
                msg = message_from_bytes(raw)
                results.append({
                    "account":  account_name,
                    "from":     _decode_header_value(msg.get("From", "")),
                    "subject":  _decode_header_value(msg.get("Subject", "(no subject)")),
                    "date":     msg.get("Date", ""),
                    "body":     _extract_body(msg).strip(),
                })
    except Exception as e:
        results.append({"error": f"{account_name}: {e}"})

    return results


def _imap_unseen_count(account_name: str) -> int:
    cfg = _ACCOUNTS[account_name]
    user, password = cfg["user"](), cfg["password"]()
    if not user or not password:
        return 0
    try:
        with imaplib.IMAP4_SSL(cfg["imap_host"], cfg["imap_port"]) as imap:
            imap.login(user, password)
            imap.select("INBOX", readonly=True)
            _, data = imap.search(None, "UNSEEN")
            return len(data[0].split()) if data[0] else 0
    except Exception:
        return 0


def _smtp_send(account_name: str, to: str, subject: str, body: str) -> dict:
    cfg = _ACCOUNTS[account_name]
    user, password = cfg["user"](), cfg["password"]()
    if not user or not password:
        return {"error": f"{account_name} credentials not configured"}

    msg = MIMEMultipart()
    msg["From"]    = user
    msg["To"]      = to
    msg["Subject"] = subject
    msg.attach(MIMEText(body, "plain"))

    try:
        with smtplib.SMTP(cfg["smtp_host"], cfg["smtp_port"]) as smtp:
            smtp.ehlo()
            smtp.starttls()
            smtp.login(user, password)
            smtp.sendmail(user, to, msg.as_string())
        return {"sent": True, "account": account_name, "to": to}
    except Exception as e:
        return {"error": str(e)}


# ── Public async tools ────────────────────────────────────────────────────────
async def check_inbox(account: str = "all", n: int = 10) -> list[dict]:
    """Read recent emails. account: 'gmail', 'icloud', or 'all'."""
    names = _account_names(account)
    if not names:
        return [{"error": f"Unknown account: {account}"}]
    results = []
    for name in names:
        emails = await asyncio.to_thread(_imap_fetch, name, n)
        results.extend(emails)
    return results


async def search_email(query: str, account: str = "all", n: int = 5) -> list[dict]:
    """Search emails by subject or sender. account: 'gmail', 'icloud', or 'all'."""
    names = _account_names(account)
    imap_search = f'(OR SUBJECT "{query}" FROM "{query}")'
    results = []
    for name in names:
        emails = await asyncio.to_thread(_imap_fetch, name, n, imap_search)
        results.extend(emails)
    return results


async def send_email(to: str, subject: str, body: str, account: str = "gmail") -> dict:
    """Send an email. account: 'gmail' or 'icloud'."""
    if account not in _ACCOUNTS:
        return {"error": f"Unknown account: {account}. Use 'gmail' or 'icloud'."}
    return await asyncio.to_thread(_smtp_send, account, to, subject, body)


async def get_unseen_counts() -> dict:
    """Returns unseen email count per account. Used by background monitor."""
    counts = {}
    for name in _ACCOUNTS:
        counts[name] = await asyncio.to_thread(_imap_unseen_count, name)
    return counts
