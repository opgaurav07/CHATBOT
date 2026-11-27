"""Conversation and chat history management backed by SQLite."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

from database.db import Database
from utils.helpers import generate_conversation_title


class ChatHistoryManager:
    """High-level operations for managing conversations, messages, and PDF records."""

    def __init__(self, db: Database | None = None) -> None:
        self.db = db or Database()

    def create_conversation(
        self, model: str, title: str = "New Chat"
    ) -> dict[str, Any]:
        conversation_id = uuid.uuid4().hex[:12]
        return self.db.create_conversation(
            conversation_id=conversation_id,
            title=title,
            model=model,
        )

    def list_conversations(self) -> list[dict[str, Any]]:
        return self.db.list_conversations()

    def get_conversation(self, conversation_id: str) -> dict[str, Any] | None:
        return self.db.get_conversation(conversation_id)

    def ensure_conversation(
        self, conversation_id: str | None, model: str
    ) -> dict[str, Any]:
        if conversation_id:
            existing = self.db.get_conversation(conversation_id)
            if existing:
                return existing
        return self.create_conversation(model=model)

    def get_messages(self, conversation_id: str) -> list[dict[str, Any]]:
        return self.db.get_messages(conversation_id)

    def add_user_message(
        self, conversation_id: str, content: str
    ) -> dict[str, Any]:
        existing = self.db.get_messages(conversation_id)
        if not existing:
            self.db.update_conversation_title(
                conversation_id, generate_conversation_title(content)
            )
        msg_id = self.db.add_message(
            conversation_id=conversation_id,
            role="user",
            content=content,
        )
        return {
            "id": msg_id,
            "conversation_id": conversation_id,
            "role": "user",
            "content": content,
            "sources": [],
            "pdf_refs": [],
            "used_web_search": False,
            "used_pdf_rag": False,
            "model_used": "",
        }

    def add_assistant_message(
        self,
        conversation_id: str,
        content: str,
        sources: list[dict[str, Any]] | None = None,
        pdf_refs: list[dict[str, Any]] | None = None,
        used_web_search: bool = False,
        used_pdf_rag: bool = False,
        model_used: str = "",
    ) -> dict[str, Any]:
        msg_id = self.db.add_message(
            conversation_id=conversation_id,
            role="assistant",
            content=content,
            sources=sources,
            pdf_refs=pdf_refs,
            used_web_search=used_web_search,
            used_pdf_rag=used_pdf_rag,
            model_used=model_used,
        )
        return {
            "id": msg_id,
            "conversation_id": conversation_id,
            "role": "assistant",
            "content": content,
            "sources": sources or [],
            "pdf_refs": pdf_refs or [],
            "used_web_search": used_web_search,
            "used_pdf_rag": used_pdf_rag,
            "model_used": model_used,
        }

    def clear_conversation_context(self, conversation_id: str) -> None:
        self.db.clear_messages(conversation_id)
        self.db.update_conversation_title(conversation_id, "New Chat")

    def delete_conversation(self, conversation_id: str) -> None:
        file_paths = self.db.delete_conversation(conversation_id)
        for path_str in file_paths:
            self._safe_remove_file(path_str)

    def add_document(
        self,
        conversation_id: str,
        filename: str,
        file_path: str,
        file_size: int,
        page_count: int,
        chunk_count: int,
    ) -> int:
        return self.db.add_document(
            conversation_id=conversation_id,
            filename=filename,
            file_path=file_path,
            file_size=file_size,
            page_count=page_count,
            chunk_count=chunk_count,
        )

    def get_documents(self, conversation_id: str) -> list[dict[str, Any]]:
        return self.db.get_documents(conversation_id)

    def clear_documents(self, conversation_id: str) -> None:
        file_paths = self.db.delete_documents(conversation_id)
        for path_str in file_paths:
            self._safe_remove_file(path_str)

    @staticmethod
    def _safe_remove_file(path_str: str) -> None:
        try:
            path = Path(path_str)
            if path.is_file():
                path.unlink()
        except OSError:
            pass
