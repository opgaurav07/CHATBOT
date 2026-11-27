"""Automated unit and integration tests for NVIDIA NIM AI Chatbot."""

from __future__ import annotations

import io
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from pypdf import PdfWriter

from database.db import Database
from modules.chat import (
    ChatServiceError,
    _filter_think_stream,
    build_system_prompt,
    check_nvidia_connection,
    get_available_models,
    stream_chat_response,
)
from modules.embeddings import PDFVectorStore
from modules.history import ChatHistoryManager
from modules.pdf_processor import (
    PDFProcessingError,
    chunk_text,
    extract_chunks_from_pdf_bytes,
    process_uploaded_pdf,
)
from modules.web_search import WebSearchError, search_web, should_auto_search
from utils.helpers import (
    generate_conversation_title,
    sanitize_error_message,
    sanitize_filename,
    validate_pdf_upload,
)


def _make_blank_pdf_bytes() -> bytes:
    """Create a valid PDF with a blank page (simulating an image-only/scanned PDF)."""
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


def _make_text_pdf_bytes(text: str) -> bytes:
    """Create a minimal valid text-based PDF containing extractable ASCII text."""
    escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream_data = f"BT /F1 12 Tf 50 700 Td ({escaped}) Tj ET".encode("latin-1")

    objects = [
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n",
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n",
        (
            b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >> endobj\n"
        ),
        b"4 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n",
        (
            f"5 0 obj << /Length {len(stream_data)} >> stream\n".encode("latin-1")
            + stream_data
            + b"\nendstream endobj\n"
        ),
    ]

    pdf = bytearray(b"%PDF-1.4\n")
    offsets = []
    for obj in objects:
        offsets.append(len(pdf))
        pdf.extend(obj)

    xref_pos = len(pdf)
    pdf.extend(f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode("latin-1"))
    for off in offsets:
        pdf.extend(f"{off:010d} 00000 n \n".encode("latin-1"))
    pdf.extend(
        f"trailer << /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode(
            "latin-1"
        )
    )
    return bytes(pdf)


def test_secret_redaction_and_helpers() -> None:
    raw = "Error with nvapi-supersecretkey12345 and tvly-anothersecret98765"
    sanitized = sanitize_error_message(raw)
    assert "supersecretkey" not in sanitized
    assert "anothersecret" not in sanitized
    assert sanitized.count("[REDACTED]") == 2

    assert generate_conversation_title("  Hello   world  from   NIM ") == "Hello world from NIM"
    assert sanitize_filename("../../evil name?.pdf") == "evil_name_.pdf"


def test_sqlite_history_lifecycle(tmp_path: Path) -> None:
    db = Database(db_path=tmp_path / "test.db")
    mgr = ChatHistoryManager(db=db)

    conv = mgr.create_conversation(model="nvidia/llama-3.3-nemotron-super-49b-v1.5")
    cid = conv["id"]

    mgr.add_user_message(cid, "What is NVIDIA NIM and how does it work?")
    mgr.add_assistant_message(
        cid,
        "NVIDIA NIM provides optimized inference microservices.",
        sources=[{"title": "NVIDIA", "url": "https://nvidia.com", "snippet": "NIM"}],
        pdf_refs=[{"filename": "guide.pdf", "page": 2, "text": "NIM overview"}],
        used_web_search=True,
        used_pdf_rag=True,
        model_used="nvidia/llama-3.3-nemotron-super-49b-v1.5",
    )

    loaded_conv = mgr.get_conversation(cid)
    assert loaded_conv is not None
    assert "What is NVIDIA NIM" in loaded_conv["title"]

    msgs = mgr.get_messages(cid)
    assert len(msgs) == 2
    assert msgs[1]["used_web_search"] is True
    assert msgs[1]["used_pdf_rag"] is True
    assert msgs[1]["sources"][0]["url"] == "https://nvidia.com"
    assert msgs[1]["pdf_refs"][0]["page"] == 2

    mgr.clear_conversation_context(cid)
    assert mgr.get_messages(cid) == []

    mgr.delete_conversation(cid)
    assert mgr.get_conversation(cid) is None


def test_pdf_validation_chunking_and_scanned_detection(tmp_path: Path) -> None:
    ok, msg = validate_pdf_upload("notes.txt", b"hello", max_bytes=1024)
    assert not ok and "pdf" in msg.lower()

    ok, msg = validate_pdf_upload("bad.pdf", b"not-a-pdf", max_bytes=1024)
    assert not ok

    scanned_bytes = _make_blank_pdf_bytes()
    processed_scanned = process_uploaded_pdf(
        file_name="scanned.pdf",
        file_bytes=scanned_bytes,
        conversation_id="conv1",
        upload_dir=tmp_path,
    )
    assert processed_scanned.is_scanned is True
    assert "OCR" in processed_scanned.warning

    text_pdf = _make_text_pdf_bytes(
        "NVIDIA NIM accelerates inference for Nemotron models. "
        "Retrieval-augmented generation improves factual grounding with page citations."
    )
    processed_ok = process_uploaded_pdf(
        file_name="nim_guide.pdf",
        file_bytes=text_pdf,
        conversation_id="conv1",
        upload_dir=tmp_path,
    )
    assert processed_ok.is_scanned is False
    assert processed_ok.page_count == 1
    assert len(processed_ok.chunks) >= 1
    assert processed_ok.chunks[0]["page"] == 1
    assert Path(processed_ok.file_path).is_file()

    long_chunks = chunk_text("Sentence one. " * 120, chunk_size=300, overlap=50)
    assert len(long_chunks) > 2


def test_pdf_invalid_raises() -> None:
    with pytest.raises(PDFProcessingError):
        extract_chunks_from_pdf_bytes("broken.pdf", b"%PDF-1.4\nbroken")


def test_faiss_vector_store_indexing_and_retrieval() -> None:
    store = PDFVectorStore(api_key="nvapi-test-key")

    def fake_embed(texts: list[str], input_type: str) -> np.ndarray:
        vecs = []
        for t in texts:
            if "faiss" in t.lower():
                vecs.append([1.0, 0.0, 0.0])
            else:
                vecs.append([0.0, 1.0, 0.0])
        arr = np.asarray(vecs, dtype="float32")
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        return arr / norms

    with patch.object(store, "_embed_texts", side_effect=fake_embed):
        added = store.add_chunks(
            [
                {"filename": "doc.pdf", "page": 1, "chunk_index": 0, "text": "FAISS vector search is fast."},
                {"filename": "doc.pdf", "page": 2, "chunk_index": 1, "text": "SQLite stores chat history."},
            ]
        )
        assert added == 2
        matches, context = store.retrieve("How does FAISS work?", top_k=1)
        assert len(matches) == 1
        assert matches[0]["page"] == 1
        assert "FAISS vector search" in context


def test_web_search_detection_and_mocked_tavily() -> None:
    assert should_auto_search("What is the latest NVIDIA Nemotron release in 2026?") is True
    assert should_auto_search("Write a Python binary search function.") is False

    with pytest.raises(WebSearchError):
        search_web("latest AI news", api_key="")

    mock_client = MagicMock()
    mock_client.search.return_value = {
        "results": [
            {
                "title": "NVIDIA NIM Docs",
                "url": "https://docs.nvidia.com/nim",
                "content": "Official NIM documentation.",
            }
        ]
    }
    with patch("modules.web_search.TavilyClient", return_value=mock_client):
        sources, ctx = search_web("NVIDIA NIM docs", api_key="tvly-test-key")
        assert len(sources) == 1
        assert sources[0]["url"] == "https://docs.nvidia.com/nim"
        assert "NVIDIA NIM Docs" in ctx


def test_chat_module_filtering_connection_and_streaming() -> None:
    # Connection missing key
    status = check_nvidia_connection(api_key="")
    assert status["connected"] is False

    # Endpoint model filtering (catalog match + custom fallback)
    models = get_available_models(["nvidia/nemotron-3.5-bolt-e4b"])
    assert [m.model_id for m in models] == ["nvidia/nemotron-3.5-bolt-e4b"]
    fallback_models = get_available_models(["custom/nim-model"])
    assert [m.model_id for m in fallback_models] == ["custom/nim-model"]

    # Think block filtering across split chunks
    raw_chunks = iter(["<thi", "nk>internal", " reasoning</think>\n\nFinal ", "answer."])
    filtered = "".join(_filter_think_stream(raw_chunks))
    assert filtered == "Final answer."

    # System prompt includes both contexts when provided
    sys_prompt = build_system_prompt(
        response_style="Detailed",
        web_context="[1] Title: Test",
        pdf_context="[Source: a.pdf | Page 1]",
    )
    assert "WEB SEARCH CONTEXT" in sys_prompt
    assert "DOCUMENT CONTEXT" in sys_prompt

    # Streaming response using mocked OpenAI client
    mock_chunks = [
        SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="Hello "))]),
        SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="world!"))]),
    ]
    mock_client = MagicMock()
    mock_client.chat.completions.create.return_value = iter(mock_chunks)

    with patch("modules.chat._create_client", return_value=mock_client):
        out = "".join(
            stream_chat_response(
                user_prompt="Hi",
                history=[],
                model="nvidia/llama-3.3-nemotron-super-49b-v1.5",
                temperature=0.2,
                response_style="Short",
            )
        )
        assert out == "Hello world!"

    with pytest.raises(ChatServiceError):
        list(
            stream_chat_response(
                user_prompt="Hi",
                history=[],
                model="nvidia/llama-3.3-nemotron-super-49b-v1.5",
                api_key="",
            )
        )


def test_streamlit_ui_apptest(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """End-to-end Streamlit AppTest covering welcome screen, theme toggle, and chat turn."""
    from streamlit.testing.v1 import AppTest
    import streamlit as st

    import database.db as db_mod

    st.cache_resource.clear()
    st.cache_data.clear()

    test_db_path = tmp_path / "ui_test.db"
    orig_init = db_mod.Database.__init__

    def _patched_db_init(self, db_path=test_db_path):
        orig_init(self, db_path=test_db_path)

    monkeypatch.setattr(db_mod.Database, "__init__", _patched_db_init)

    mock_client = MagicMock()
    mock_client.models.list.return_value = SimpleNamespace(
        data=[SimpleNamespace(id="nvidia/nemotron-3.5-bolt-e4b")]
    )
    mock_client.chat.completions.create.return_value = iter(
        [
            SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        delta=SimpleNamespace(content="NVIDIA NIM makes inference fast and reliable.")
                    )
                ]
            )
        ]
    )
    monkeypatch.setattr("modules.chat.NVIDIA_API_KEY", "nvapi-test-key")
    monkeypatch.setattr("modules.chat._create_client", lambda **kwargs: mock_client)
    monkeypatch.setattr("config.get_workspace_pdfs", lambda: [])

    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=15)
    at.run()
    assert not at.exception
    assert at.session_state["theme"] == "Dark"

    # Toggle theme to Light
    theme_btn = [b for b in at.sidebar.button if b.key == "theme_toggle"][0]
    theme_btn.click().run()
    assert not at.exception
    assert at.session_state["theme"] == "Light"

    # Submit a chat message via chat_input
    at.chat_input[0].set_value("What is NVIDIA NIM?").run()
    assert not at.exception

    test_mgr = ChatHistoryManager(db=Database(db_path=test_db_path))
    conv_id = at.session_state["active_conversation_id"]
    saved = test_mgr.get_messages(conv_id)
    assert len(saved) == 2
    assert saved[0]["role"] == "user"
    assert saved[1]["role"] == "assistant"
    assert "NVIDIA NIM makes inference fast" in saved[1]["content"]

    st.cache_resource.clear()
    st.cache_data.clear()

