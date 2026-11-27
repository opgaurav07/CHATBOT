"""PDF text extraction, scanned-document detection, and page-aware chunking."""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any

from pypdf import PdfReader
from pypdf.errors import PdfReadError

from config import MAX_PDF_SIZE_BYTES, PDF_CHUNK_OVERLAP, PDF_CHUNK_SIZE, UPLOAD_DIR
from utils.helpers import sanitize_filename, validate_pdf_upload


class PDFProcessingError(Exception):
    """User-friendly error raised when a PDF cannot be processed."""


@dataclass
class ProcessedPDF:
    """Result of extracting and chunking an uploaded PDF document."""

    filename: str
    file_path: str
    file_size: int
    page_count: int
    chunks: list[dict[str, Any]]
    is_scanned: bool = False
    warning: str = ""


def chunk_text(
    text: str,
    chunk_size: int = PDF_CHUNK_SIZE,
    overlap: int = PDF_CHUNK_OVERLAP,
) -> list[str]:
    """Split text into overlapping chunks preferring paragraph and sentence boundaries."""
    cleaned = " ".join(text.split())
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    step_floor = max(1, chunk_size // 3)

    while start < len(cleaned):
        end = min(len(cleaned), start + chunk_size)
        if end < len(cleaned):
            # Prefer breaking at a sentence or word boundary near the end of the window
            window = cleaned[start:end]
            split_at = max(
                window.rfind(". "),
                window.rfind("? "),
                window.rfind("! "),
                window.rfind("; "),
            )
            if split_at >= step_floor:
                end = start + split_at + 1
            else:
                space_at = window.rfind(" ")
                if space_at >= step_floor:
                    end = start + space_at

        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= len(cleaned):
            break
        start = max(start + 1, end - overlap)

    return chunks


def extract_chunks_from_pdf_bytes(
    file_name: str,
    file_bytes: bytes,
    chunk_size: int = PDF_CHUNK_SIZE,
    overlap: int = PDF_CHUNK_OVERLAP,
) -> tuple[int, list[dict[str, Any]], bool, str]:
    """Extract page-referenced text chunks from PDF bytes and detect scanned PDFs."""
    try:
        reader = PdfReader(BytesIO(file_bytes))
    except PdfReadError as exc:
        raise PDFProcessingError(f"Could not read `{file_name}`: invalid or corrupted PDF.") from exc
    except Exception as exc:
        raise PDFProcessingError(f"Failed to parse `{file_name}`: {exc}") from exc

    if reader.is_encrypted:
        try:
            decrypt_status = reader.decrypt("")
            if decrypt_status == 0:
                raise PDFProcessingError(
                    f"`{file_name}` is password-protected and cannot be read."
                )
        except PDFProcessingError:
            raise
        except Exception as exc:
            raise PDFProcessingError(
                f"`{file_name}` is encrypted and could not be unlocked."
            ) from exc

    page_count = len(reader.pages)
    if page_count == 0:
        raise PDFProcessingError(f"`{file_name}` contains no pages.")

    chunks: list[dict[str, Any]] = []
    total_chars = 0
    pages_with_text = 0

    for page_idx, page in enumerate(reader.pages, start=1):
        try:
            page_text = page.extract_text() or ""
        except Exception:
            page_text = ""

        normalized = " ".join(page_text.split())
        if len(normalized) >= 15:
            pages_with_text += 1
        total_chars += len(normalized)

        for chunk_idx, piece in enumerate(
            chunk_text(page_text, chunk_size=chunk_size, overlap=overlap)
        ):
            chunks.append(
                {
                    "filename": file_name,
                    "page": page_idx,
                    "chunk_index": chunk_idx,
                    "text": piece,
                }
            )

    if total_chars < 40 or pages_with_text == 0 or not chunks:
        return (
            page_count,
            [],
            True,
            (
                f"`{file_name}` appears to be a scanned or image-only PDF with no selectable text. "
                "OCR is not enabled, so only text-based PDFs are supported."
            ),
        )

    return page_count, chunks, False, ""


def process_uploaded_pdf(
    file_name: str,
    file_bytes: bytes,
    conversation_id: str,
    upload_dir: Path = UPLOAD_DIR,
    max_bytes: int = MAX_PDF_SIZE_BYTES,
) -> ProcessedPDF:
    """Validate, extract, chunk, and persist a valid text-based PDF for a conversation."""
    is_valid, err_msg = validate_pdf_upload(file_name, file_bytes, max_bytes=max_bytes)
    if not is_valid:
        raise PDFProcessingError(err_msg)

    safe_name = sanitize_filename(file_name)
    page_count, chunks, is_scanned, warning = extract_chunks_from_pdf_bytes(
        file_name=safe_name,
        file_bytes=file_bytes,
    )

    if is_scanned:
        return ProcessedPDF(
            filename=safe_name,
            file_path="",
            file_size=len(file_bytes),
            page_count=page_count,
            chunks=[],
            is_scanned=True,
            warning=warning,
        )

    conv_dir = upload_dir / sanitize_filename(conversation_id)
    conv_dir.mkdir(parents=True, exist_ok=True)
    target_path = conv_dir / safe_name
    target_path.write_bytes(file_bytes)

    return ProcessedPDF(
        filename=safe_name,
        file_path=str(target_path),
        file_size=len(file_bytes),
        page_count=page_count,
        chunks=chunks,
        is_scanned=False,
        warning="",
    )
