"""NVIDIA NIM embeddings + FAISS vector store for PDF question answering."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import faiss
import numpy as np
from openai import (
    APIConnectionError,
    APIError,
    APITimeoutError,
    AuthenticationError,
    OpenAI,
    RateLimitError,
)

from config import (
    NVIDIA_API_KEY,
    NVIDIA_BASE_URL,
    NVIDIA_EMBEDDING_MODEL,
    PDF_TOP_K,
    REQUEST_TIMEOUT_SECONDS,
    normalize_nvidia_base_url,
)
from modules.pdf_processor import extract_chunks_from_pdf_bytes
from utils.helpers import sanitize_error_message


class EmbeddingError(Exception):
    """User-friendly error raised during embedding generation or FAISS indexing."""


class PDFVectorStore:
    """In-memory FAISS cosine-similarity index backed by NVIDIA NIM embeddings."""

    def __init__(
        self,
        embedding_model: str = NVIDIA_EMBEDDING_MODEL,
        api_key: str | None = None,
        base_url: str | None = None,
    ) -> None:
        self.embedding_model = embedding_model
        self.api_key = api_key
        self.base_url = base_url
        self.index: faiss.IndexFlatIP | None = None
        self.chunks: list[dict[str, Any]] = []
        self.indexed_files: set[str] = set()

    def _get_client(self) -> OpenAI:
        key = (self.api_key if self.api_key is not None else NVIDIA_API_KEY).strip()
        url = normalize_nvidia_base_url(
            self.base_url if self.base_url is not None else NVIDIA_BASE_URL
        )
        if not key:
            raise EmbeddingError(
                "NVIDIA API key is required to generate document embeddings."
            )
        return OpenAI(base_url=url, api_key=key, timeout=REQUEST_TIMEOUT_SECONDS)

    def _embed_texts(self, texts: list[str], input_type: str) -> np.ndarray:
        """Call NVIDIA NIM embeddings API in batches and return L2-normalized float32 vectors."""
        if not texts:
            return np.empty((0, 0), dtype="float32")

        client = self._get_client()
        vectors: list[list[float]] = []
        batch_size = 32

        try:
            for i in range(0, len(texts), batch_size):
                batch = texts[i : i + batch_size]
                response = client.embeddings.create(
                    model=self.embedding_model,
                    input=batch,
                    encoding_format="float",
                    extra_body={"input_type": input_type, "truncate": "END"},
                )
                ordered = sorted(response.data, key=lambda item: item.index)
                vectors.extend(item.embedding for item in ordered)
        except AuthenticationError as exc:
            raise EmbeddingError(
                "NVIDIA API key is invalid for embedding generation."
            ) from exc
        except RateLimitError as exc:
            raise EmbeddingError(
                "NVIDIA embedding rate limit reached. Please retry in a moment."
            ) from exc
        except (APITimeoutError, APIConnectionError) as exc:
            raise EmbeddingError(
                "Could not reach NVIDIA embedding endpoint. Check your network connection."
            ) from exc
        except APIError as exc:
            raise EmbeddingError(
                f"NVIDIA embedding API error: {sanitize_error_message(exc)}"
            ) from exc
        except Exception as exc:
            raise EmbeddingError(
                f"Failed to compute embeddings: {sanitize_error_message(exc)}"
            ) from exc

        arr = np.asarray(vectors, dtype="float32")
        if arr.ndim != 2 or arr.shape[0] != len(texts):
            raise EmbeddingError("Unexpected embedding vector shape returned by API.")
        faiss.normalize_L2(arr)
        return arr

    def add_chunks(self, chunks: list[dict[str, Any]]) -> int:
        """Embed document chunks and add them to the FAISS index."""
        if not chunks:
            return 0

        texts = [c["text"] for c in chunks]
        embeddings = self._embed_texts(texts, input_type="passage")
        dim = embeddings.shape[1]

        if self.index is None:
            self.index = faiss.IndexFlatIP(dim)
        elif self.index.d != dim:
            raise EmbeddingError(
                f"Embedding dimension mismatch ({dim} vs {self.index.d})."
            )

        self.index.add(embeddings)
        self.chunks.extend(chunks)
        for chunk in chunks:
            if chunk.get("filename"):
                self.indexed_files.add(chunk["filename"])
        return len(chunks)

    def retrieve(
        self, query: str, top_k: int = PDF_TOP_K
    ) -> tuple[list[dict[str, Any]], str]:
        """Search FAISS for the most relevant PDF chunks and format RAG context."""
        if self.index is None or not self.chunks or self.index.ntotal == 0:
            return [], ""

        cleaned_query = (query or "").strip()
        if not cleaned_query:
            return [], ""

        query_vec = self._embed_texts([cleaned_query], input_type="query")
        k = min(top_k, len(self.chunks))
        scores, indices = self.index.search(query_vec, k)

        matches: list[dict[str, Any]] = []
        context_blocks: list[str] = []

        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self.chunks):
                continue
            chunk = self.chunks[idx]
            match = {
                "filename": chunk["filename"],
                "page": chunk["page"],
                "text": chunk["text"],
                "score": round(float(score), 4),
            }
            matches.append(match)
            context_blocks.append(
                f"[Source: {chunk['filename']} | Page {chunk['page']}]\n{chunk['text']}"
            )

        return matches, "\n\n".join(context_blocks)

    def load_from_document_records(self, documents: list[dict[str, Any]]) -> int:
        """Rebuild FAISS index from persisted PDF files on disk when reopening a chat."""
        all_chunks: list[dict[str, Any]] = []
        for doc in documents:
            filename = doc.get("filename", "")
            file_path = doc.get("file_path", "")
            if not filename or filename in self.indexed_files or not file_path:
                continue
            path = Path(file_path)
            if not path.is_file():
                continue
            _, chunks, is_scanned, _ = extract_chunks_from_pdf_bytes(
                file_name=filename,
                file_bytes=path.read_bytes(),
            )
            if not is_scanned and chunks:
                all_chunks.extend(chunks)

        if not all_chunks:
            return 0
        return self.add_chunks(all_chunks)

    def clear(self) -> None:
        """Reset the FAISS index and stored chunks."""
        self.index = None
        self.chunks = []
        self.indexed_files = set()
