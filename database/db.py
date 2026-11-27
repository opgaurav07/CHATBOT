"""SQLite persistence layer for conversations, messages, and PDF metadata."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from config import DB_PATH
from utils.helpers import utc_now_iso


class Database:
    """Thread-safe SQLite wrapper for chat history and document metadata."""

    def __init__(self, db_path: Path | str = DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_db()

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA foreign_keys = ON;")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def init_db(self) -> None:
        """Create required SQLite tables if they do not yet exist."""
        with self._connection() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS conversations (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    model TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    conversation_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    sources_json TEXT NOT NULL DEFAULT '[]',
                    pdf_refs_json TEXT NOT NULL DEFAULT '[]',
                    used_web_search INTEGER NOT NULL DEFAULT 0,
                    used_pdf_rag INTEGER NOT NULL DEFAULT 0,
                    model_used TEXT NOT NULL DEFAULT '',
                    FOREIGN KEY (conversation_id)
                        REFERENCES conversations(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS documents (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    conversation_id TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    file_path TEXT NOT NULL,
                    file_size INTEGER NOT NULL,
                    page_count INTEGER NOT NULL,
                    chunk_count INTEGER NOT NULL,
                    uploaded_at TEXT NOT NULL,
                    FOREIGN KEY (conversation_id)
                        REFERENCES conversations(id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_messages_conversation_id
                    ON messages(conversation_id, id);
                CREATE INDEX IF NOT EXISTS idx_documents_conversation_id
                    ON documents(conversation_id, id);
                """
            )

    def create_conversation(
        self, conversation_id: str, title: str, model: str
    ) -> dict[str, Any]:
        now = utc_now_iso()
        with self._connection() as conn:
            conn.execute(
                """
                INSERT INTO conversations (id, title, model, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (conversation_id, title, model, now, now),
            )
        return {
            "id": conversation_id,
            "title": title,
            "model": model,
            "created_at": now,
            "updated_at": now,
        }

    def list_conversations(self) -> list[dict[str, Any]]:
        with self._connection() as conn:
            rows = conn.execute(
                """
                SELECT id, title, model, created_at, updated_at
                FROM conversations
                ORDER BY updated_at DESC
                """
            ).fetchall()
        return [dict(row) for row in rows]

    def get_conversation(self, conversation_id: str) -> dict[str, Any] | None:
        with self._connection() as conn:
            row = conn.execute(
                """
                SELECT id, title, model, created_at, updated_at
                FROM conversations
                WHERE id = ?
                """,
                (conversation_id,),
            ).fetchone()
        return dict(row) if row else None

    def update_conversation_title(self, conversation_id: str, title: str) -> None:
        now = utc_now_iso()
        with self._connection() as conn:
            conn.execute(
                """
                UPDATE conversations
                SET title = ?, updated_at = ?
                WHERE id = ?
                """,
                (title, now, conversation_id),
            )

    def update_conversation_model(self, conversation_id: str, model: str) -> None:
        now = utc_now_iso()
        with self._connection() as conn:
            conn.execute(
                """
                UPDATE conversations
                SET model = ?, updated_at = ?
                WHERE id = ?
                """,
                (model, now, conversation_id),
            )

    def delete_conversation(self, conversation_id: str) -> list[str]:
        """Delete a conversation and return associated stored PDF file paths."""
        with self._connection() as conn:
            doc_rows = conn.execute(
                "SELECT file_path FROM documents WHERE conversation_id = ?",
                (conversation_id,),
            ).fetchall()
            file_paths = [row["file_path"] for row in doc_rows]
            conn.execute(
                "DELETE FROM conversations WHERE id = ?",
                (conversation_id,),
            )
        return file_paths

    def clear_messages(self, conversation_id: str) -> None:
        now = utc_now_iso()
        with self._connection() as conn:
            conn.execute(
                "DELETE FROM messages WHERE conversation_id = ?",
                (conversation_id,),
            )
            conn.execute(
                "UPDATE conversations SET updated_at = ? WHERE id = ?",
                (now, conversation_id),
            )

    def add_message(
        self,
        conversation_id: str,
        role: str,
        content: str,
        sources: list[dict[str, Any]] | None = None,
        pdf_refs: list[dict[str, Any]] | None = None,
        used_web_search: bool = False,
        used_pdf_rag: bool = False,
        model_used: str = "",
        timestamp: str | None = None,
    ) -> int:
        ts = timestamp or utc_now_iso()
        sources_json = json.dumps(sources or [])
        pdf_refs_json = json.dumps(pdf_refs or [])
        with self._connection() as conn:
            cursor = conn.execute(
                """
                INSERT INTO messages (
                    conversation_id, role, content, timestamp,
                    sources_json, pdf_refs_json, used_web_search,
                    used_pdf_rag, model_used
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    conversation_id,
                    role,
                    content,
                    ts,
                    sources_json,
                    pdf_refs_json,
                    int(used_web_search),
                    int(used_pdf_rag),
                    model_used,
                ),
            )
            conn.execute(
                "UPDATE conversations SET updated_at = ? WHERE id = ?",
                (ts, conversation_id),
            )
            return int(cursor.lastrowid)

    def get_messages(self, conversation_id: str) -> list[dict[str, Any]]:
        with self._connection() as conn:
            rows = conn.execute(
                """
                SELECT id, conversation_id, role, content, timestamp,
                       sources_json, pdf_refs_json, used_web_search,
                       used_pdf_rag, model_used
                FROM messages
                WHERE conversation_id = ?
                ORDER BY id ASC
                """,
                (conversation_id,),
            ).fetchall()

        messages: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            item["sources"] = json.loads(item.pop("sources_json") or "[]")
            item["pdf_refs"] = json.loads(item.pop("pdf_refs_json") or "[]")
            item["used_web_search"] = bool(item["used_web_search"])
            item["used_pdf_rag"] = bool(item["used_pdf_rag"])
            messages.append(item)
        return messages

    def add_document(
        self,
        conversation_id: str,
        filename: str,
        file_path: str,
        file_size: int,
        page_count: int,
        chunk_count: int,
    ) -> int:
        now = utc_now_iso()
        with self._connection() as conn:
            cursor = conn.execute(
                """
                INSERT INTO documents (
                    conversation_id, filename, file_path,
                    file_size, page_count, chunk_count, uploaded_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    conversation_id,
                    filename,
                    file_path,
                    file_size,
                    page_count,
                    chunk_count,
                    now,
                ),
            )
            return int(cursor.lastrowid)

    def get_documents(self, conversation_id: str) -> list[dict[str, Any]]:
        with self._connection() as conn:
            rows = conn.execute(
                """
                SELECT id, conversation_id, filename, file_path,
                       file_size, page_count, chunk_count, uploaded_at
                FROM documents
                WHERE conversation_id = ?
                ORDER BY id ASC
                """,
                (conversation_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def delete_documents(self, conversation_id: str) -> list[str]:
        with self._connection() as conn:
            rows = conn.execute(
                "SELECT file_path FROM documents WHERE conversation_id = ?",
                (conversation_id,),
            ).fetchall()
            file_paths = [row["file_path"] for row in rows]
            conn.execute(
                "DELETE FROM documents WHERE conversation_id = ?",
                (conversation_id,),
            )
        return file_paths
