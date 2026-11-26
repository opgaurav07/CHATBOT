"""Utility helpers for validation, formatting, and secret redaction."""

from __future__ import annotations

import re
from datetime import datetime, timezone
from pathlib import Path


_SECRET_PATTERNS = (
    re.compile(r"nvapi-[A-Za-z0-9_-]{8,}"),
    re.compile(r"tvly-[A-Za-z0-9_-]{8,}"),
    re.compile(r"Bearer\s+[A-Za-z0-9._-]{10,}", re.IGNORECASE),
)
_THINK_BLOCK_PATTERN = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def sanitize_error_message(error: Exception | str) -> str:
    """Return a user-safe error string with any API keys or tokens redacted."""
    text = str(error)
    for pattern in _SECRET_PATTERNS:
        text = pattern.sub("[REDACTED]", text)
    return text.strip() or "An unexpected error occurred."


def utc_now_iso() -> str:
    """Return the current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


def format_timestamp(iso_str: str | None) -> str:
    """Format an ISO-8601 timestamp into a compact local-time string."""
    if not iso_str:
        return ""
    try:
        dt = datetime.fromisoformat(iso_str)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        local_dt = dt.astimezone()
        now_local = datetime.now(timezone.utc).astimezone()
        if local_dt.date() == now_local.date():
            return local_dt.strftime("%I:%M %p").lstrip("0")
        return local_dt.strftime("%b %d, %I:%M %p").replace(" 0", " ")
    except ValueError:
        return ""


def generate_conversation_title(first_message: str, max_len: int = 42) -> str:
    """Create a clean conversation title from the user's opening prompt."""
    cleaned = " ".join(first_message.strip().split())
    if not cleaned:
        return "New Chat"
    if len(cleaned) <= max_len:
        return cleaned
    return cleaned[: max_len - 1].rstrip() + "…"


def sanitize_filename(file_name: str) -> str:
    """Return a safe basename without directory traversal characters."""
    base = Path(file_name).name
    safe = re.sub(r"[^A-Za-z0-9._-]", "_", base).strip("._")
    return safe or "document.pdf"


def validate_pdf_upload(
    file_name: str, file_bytes: bytes, max_bytes: int
) -> tuple[bool, str]:
    """Validate an uploaded PDF file's extension, size, and header signature."""
    if not file_name or not file_name.lower().endswith(".pdf"):
        return False, "Only `.pdf` files are supported."
    if not file_bytes:
        return False, "The uploaded PDF file is empty."
    if len(file_bytes) > max_bytes:
        max_mb = max_bytes // (1024 * 1024)
        return False, f"PDF exceeds the {max_mb} MB size limit."
    if not file_bytes.lstrip().startswith(b"%PDF-"):
        return False, "The uploaded file does not appear to be a valid PDF document."
    return True, ""


def strip_thinking_blocks(text: str) -> str:
    """Remove internal `<think>...</think>` reasoning tags if emitted by a model."""
    if "<think>" not in text.lower():
        return text
    cleaned = _THINK_BLOCK_PATTERN.sub("", text)
    # Handle incomplete opening <think> tag while streaming
    lower = cleaned.lower()
    if "<think>" in lower:
        idx = lower.index("<think>")
        cleaned = cleaned[:idx]
    return cleaned.strip()
