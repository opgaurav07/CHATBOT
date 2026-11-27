"""NVIDIA NIM AI Chatbot — Streamlit application entrypoint."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

import streamlit as st
import streamlit.components.v1 as components

from config import (
    ASSETS_DIR,
    EXAMPLE_PROMPTS,
    MAX_PDF_SIZE_MB,
    NVIDIA_API_KEY,
    NVIDIA_BASE_URL,
    NVIDIA_MODEL,
    get_workspace_pdfs,
)
from modules.chat import (
    ChatServiceError,
    check_nvidia_connection,
    get_available_models,
    get_model_spec,
    stream_chat_response,
)
from modules.embeddings import EmbeddingError, PDFVectorStore
from modules.history import ChatHistoryManager
from modules.pdf_processor import PDFProcessingError, process_uploaded_pdf
from modules.web_search import (
    WebSearchError,
    is_tavily_configured,
    search_web,
    should_auto_search,
)
from utils.helpers import format_timestamp, sanitize_error_message, utc_now_iso

st.set_page_config(
    page_title="NVIDIA NIM AI Assistant",
    page_icon="🟢",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def get_history_manager() -> ChatHistoryManager:
    """Return a shared SQLite-backed conversation history manager."""
    return ChatHistoryManager()


@st.cache_data(ttl=120, show_spinner=False)
def cached_connection_status(refresh_nonce: int, base_url: str) -> dict[str, Any]:
    """Check NVIDIA NIM endpoint connectivity without passing secrets into cache keys."""
    _ = refresh_nonce
    return check_nvidia_connection(base_url=base_url)


def load_css(theme: str) -> None:
    """Inject theme tokens (Dark / Light) and custom stylesheet."""
    css_path = ASSETS_DIR / "style.css"
    base_css = css_path.read_text(encoding="utf-8") if css_path.is_file() else ""

    if theme == "Dark":
        theme_vars = """
        :root {
          --bg-main: #0f1419;
          --bg-sidebar: #141a21;
          --surface-elevated: #18202a;
          --surface-subtle: #1d2632;
          --user-bubble: #1b2836;
          --assistant-bubble: #151c24;
          --text-primary: #f1f5f9;
          --text-secondary: #94a3b8;
          --border-color: #273241;
          --input-bg: #18202a;
        }
        .stApp, [data-testid="stAppViewContainer"] {
          background-color: var(--bg-main);
          color: var(--text-primary);
        }
        section[data-testid="stSidebar"] {
          background-color: var(--bg-sidebar);
          border-right: 1px solid var(--border-color);
        }
        [data-testid="stBottom"], [data-testid="stChatInput"] {
          background-color: var(--bg-main);
        }
        """
    else:
        theme_vars = """
        :root {
          --bg-main: #f8fafc;
          --bg-sidebar: #ffffff;
          --surface-elevated: #ffffff;
          --surface-subtle: #f1f5f9;
          --user-bubble: #eef6e6;
          --assistant-bubble: #ffffff;
          --text-primary: #0f172a;
          --text-secondary: #475569;
          --border-color: #e2e8f0;
          --input-bg: #ffffff;
        }
        .stApp, [data-testid="stAppViewContainer"] {
          background-color: var(--bg-main);
          color: var(--text-primary);
        }
        section[data-testid="stSidebar"] {
          background-color: var(--bg-sidebar);
          border-right: 1px solid var(--border-color);
        }
        """

    st.markdown(f"<style>{theme_vars}\n{base_css}</style>", unsafe_allow_html=True)


def render_copy_button(text: str, key: str, theme: str) -> None:
    """Render an interactive client-side clipboard copy button for a response."""
    encoded_text = json.dumps(text)
    if theme == "Dark":
        btn_bg, btn_fg, btn_border = "#1d2632", "#cbd5e1", "#2e3b4e"
    else:
        btn_bg, btn_fg, btn_border = "#f1f5f9", "#334155", "#cbd5e1"

    snippet = f"""
    <div style="display:flex;align-items:center;margin:0;padding:0;">
      <button id="copy-btn-{key}" onclick="copyResponse_{key}()"
        style="
          font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
          font-size: 12px;
          font-weight: 500;
          padding: 3px 10px;
          border-radius: 6px;
          border: 1px solid {btn_border};
          background: {btn_bg};
          color: {btn_fg};
          cursor: pointer;
          transition: all 0.15s ease;
        ">
        Copy
      </button>
    </div>
    <script>
      async function copyResponse_{key}() {{
        const text = {encoded_text};
        const btn = document.getElementById("copy-btn-{key}");
        try {{
          if (navigator.clipboard && navigator.clipboard.writeText) {{
            await navigator.clipboard.writeText(text);
          }} else {{
            const ta = document.createElement("textarea");
            ta.value = text;
            ta.style.position = "fixed";
            ta.style.opacity = "0";
            document.body.appendChild(ta);
            ta.select();
            document.execCommand("copy");
            document.body.removeChild(ta);
          }}
          btn.innerText = "Copied!";
          btn.style.borderColor = "#76b900";
          btn.style.color = "#76b900";
          setTimeout(() => {{
            btn.innerText = "Copy";
            btn.style.borderColor = "{btn_border}";
            btn.style.color = "{btn_fg}";
          }}, 1600);
        }} catch (e) {{
          btn.innerText = "Copy failed";
        }}
      }}
    </script>
    """
    if hasattr(st, "iframe"):
        st.iframe(snippet, height=34)
    else:
        components.html(snippet, height=34)


def _workspace_pdf_records(conversation_id: str) -> list[dict[str, Any]]:
    """Build document records for workspace-attached PDFs unless dismissed for this chat."""
    dismissed: set[str] = st.session_state.get("dismissed_workspace_pdfs", set())
    records: list[dict[str, Any]] = []
    for pdf_path in get_workspace_pdfs():
        key = f"{conversation_id}:{pdf_path.name}"
        if key in dismissed:
            continue
        records.append(
            {
                "filename": pdf_path.name,
                "file_path": str(pdf_path),
                "is_workspace": True,
            }
        )
    return records


def get_vector_store(
    conversation_id: str, history_mgr: ChatHistoryManager
) -> PDFVectorStore:
    """Retrieve or lazily rebuild the FAISS PDFVectorStore for a conversation."""
    stores: dict[str, PDFVectorStore] = st.session_state.setdefault("vector_stores", {})
    if conversation_id not in stores:
        store = PDFVectorStore()
        docs = history_mgr.get_documents(conversation_id) + _workspace_pdf_records(
            conversation_id
        )
        if docs and NVIDIA_API_KEY:
            try:
                store.load_from_document_records(docs)
            except (EmbeddingError, PDFProcessingError) as exc:
                st.warning(f"Could not reload saved PDF index: {exc}")
        stores[conversation_id] = store
    return stores[conversation_id]


def init_session_state(history_mgr: ChatHistoryManager) -> None:
    """Initialize required Streamlit session state variables."""
    if "theme" not in st.session_state:
        st.session_state["theme"] = "Dark"
    if "conn_refresh_nonce" not in st.session_state:
        st.session_state["conn_refresh_nonce"] = 0
    if "selected_model" not in st.session_state:
        st.session_state["selected_model"] = NVIDIA_MODEL
    if "temperature" not in st.session_state:
        st.session_state["temperature"] = 0.3
    if "response_style" not in st.session_state:
        st.session_state["response_style"] = "Short"
    if "web_search_mode" not in st.session_state:
        st.session_state["web_search_mode"] = "Auto" if is_tavily_configured() else "Off"
    if "processed_uploads" not in st.session_state:
        st.session_state["processed_uploads"] = set()
    if "pending_prompt" not in st.session_state:
        st.session_state["pending_prompt"] = None

    if "active_conversation_id" not in st.session_state:
        conversations = history_mgr.list_conversations()
        if conversations:
            st.session_state["active_conversation_id"] = conversations[0]["id"]
        else:
            conv = history_mgr.create_conversation(model=st.session_state["selected_model"])
            st.session_state["active_conversation_id"] = conv["id"]


def render_message_extras(
    msg: dict[str, Any], msg_key: str, theme: str
) -> None:
    """Render timestamps, feature badges, copy button, and citations for a chat message."""
    role = msg.get("role", "assistant")
    ts_str = format_timestamp(msg.get("timestamp"))
    used_web = bool(msg.get("used_web_search"))
    used_pdf = bool(msg.get("used_pdf_rag"))
    sources = msg.get("sources") or []
    pdf_refs = msg.get("pdf_refs") or []

    badges_html = ""
    if used_web:
        badges_html += '<span class="feature-badge web">🌐 Web Search Used</span>'
    if used_pdf:
        badges_html += '<span class="feature-badge">📄 PDF Context Used</span>'
    if ts_str:
        badges_html += f"<span>{html.escape(ts_str)}</span>"
    if role == "assistant" and msg.get("model_used"):
        badges_html += f"<span>• {html.escape(msg['model_used'])}</span>"

    if role == "assistant":
        col_meta, col_copy = st.columns([6, 1])
        with col_meta:
            if badges_html:
                st.markdown(
                    f'<div class="msg-meta-row">{badges_html}</div>',
                    unsafe_allow_html=True,
                )
        with col_copy:
            render_copy_button(msg.get("content", ""), key=msg_key, theme=theme)
    elif ts_str:
        st.markdown(
            f'<div class="msg-meta-row"><span>{html.escape(ts_str)}</span></div>',
            unsafe_allow_html=True,
        )

    if sources:
        with st.expander(f"Web Sources ({len(sources)})", expanded=False):
            for src in sources:
                title = html.escape(src.get("title") or src.get("url", "Source"))
                url = html.escape(src.get("url", ""))
                st.markdown(
                    f"""
                    <a class="source-link-item" href="{url}" target="_blank" rel="noopener noreferrer">
                      <div class="source-link-title">{title}</div>
                      <div class="source-link-url">{url}</div>
                    </a>
                    """,
                    unsafe_allow_html=True,
                )

    if pdf_refs:
        unique_refs: list[str] = []
        seen: set[str] = set()
        for ref in pdf_refs:
            label = f"{ref.get('filename', 'Document')} — Page {ref.get('page', '?')}"
            if label not in seen:
                seen.add(label)
                unique_refs.append(label)
        with st.expander(f"PDF References ({len(unique_refs)})", expanded=False):
            for ref in pdf_refs:
                fname = ref.get("filename", "Document")
                page = ref.get("page", "?")
                excerpt = (ref.get("text") or "")[:240]
                st.markdown(f"**{fname} (Page {page})**\n> {excerpt}...")


def render_sidebar(
    history_mgr: ChatHistoryManager, conn_info: dict[str, Any]
) -> tuple[str, list[str]]:
    """Render sidebar with connection status, chat history, PDF upload, and AI settings."""
    endpoint_models: list[str] = conn_info.get("endpoint_models") or []
    available_specs = get_available_models(endpoint_models)
    model_ids = [spec.model_id for spec in available_specs]
    if st.session_state["selected_model"] not in model_ids and model_ids:
        st.session_state["selected_model"] = model_ids[0]

    with st.sidebar:
        top_col1, top_col2 = st.columns([3, 1.3])
        with top_col1:
            st.markdown("### 🟢 NVIDIA NIM AI")
        with top_col2:
            next_theme = "Light" if st.session_state["theme"] == "Dark" else "Dark"
            theme_icon = "☀️" if st.session_state["theme"] == "Dark" else "🌙"
            if st.button(f"{theme_icon} {next_theme}", use_container_width=True, key="theme_toggle"):
                st.session_state["theme"] = next_theme
                st.rerun()

        # API connection status indicator
        dot_cls = "ok" if conn_info["connected"] else "err"
        if "Rate Limited" in conn_info.get("status_label", ""):
            dot_cls = "warn"
        status_col, refresh_col = st.columns([4, 1])
        with status_col:
            st.markdown(
                f'<span class="status-pill"><span class="status-dot {dot_cls}"></span>'
                f'NIM: {html.escape(conn_info["status_label"])}</span>',
                unsafe_allow_html=True,
            )
        with refresh_col:
            if st.button("↻", help="Refresh NVIDIA API status", key="refresh_conn"):
                st.session_state["conn_refresh_nonce"] += 1
                st.rerun()

        if not conn_info["connected"]:
            st.caption(conn_info["detail"])

        st.divider()

        # Action buttons: New Chat & Clear Chat
        act_col1, act_col2 = st.columns(2)
        with act_col1:
            if st.button("＋ New Chat", type="primary", use_container_width=True):
                new_conv = history_mgr.create_conversation(
                    model=st.session_state["selected_model"]
                )
                st.session_state["active_conversation_id"] = new_conv["id"]
                st.rerun()
        with act_col2:
            if st.button("🧹 Clear Chat", use_container_width=True):
                active_id = st.session_state["active_conversation_id"]
                history_mgr.clear_conversation_context(active_id)
                st.rerun()

        # Conversation History
        st.markdown('<div class="sidebar-section-label">Chat History</div>', unsafe_allow_html=True)
        conversations = history_mgr.list_conversations()
        active_id = st.session_state["active_conversation_id"]

        for conv in conversations:
            c_id = conv["id"]
            is_active = c_id == active_id
            label = conv["title"] or "New Chat"
            row_col1, row_col2 = st.columns([5, 1])
            with row_col1:
                btn_type = "secondary" if not is_active else "primary"
                if st.button(
                    f"{'💬 ' if is_active else ''}{label}",
                    key=f"conv_{c_id}",
                    use_container_width=True,
                    type=btn_type,
                ):
                    st.session_state["active_conversation_id"] = c_id
                    st.rerun()
            with row_col2:
                if st.button("🗑️", key=f"del_{c_id}", help="Delete conversation"):
                    history_mgr.delete_conversation(c_id)
                    st.session_state.get("vector_stores", {}).pop(c_id, None)
                    remaining = history_mgr.list_conversations()
                    if remaining:
                        if c_id == active_id:
                            st.session_state["active_conversation_id"] = remaining[0]["id"]
                    else:
                        fresh = history_mgr.create_conversation(
                            model=st.session_state["selected_model"]
                        )
                        st.session_state["active_conversation_id"] = fresh["id"]
                    st.rerun()

        st.divider()

        # PDF Upload & Knowledge Base
        st.markdown('<div class="sidebar-section-label">PDF Documents</div>', unsafe_allow_html=True)
        uploaded_files = st.file_uploader(
            f"Upload text-based PDFs (max {MAX_PDF_SIZE_MB} MB)",
            type=["pdf"],
            accept_multiple_files=True,
            key=f"pdf_uploader_{active_id}",
        )

        if uploaded_files:
            vector_store = get_vector_store(active_id, history_mgr)
            for uf in uploaded_files:
                file_bytes = uf.getvalue()
                upload_sig = f"{active_id}:{uf.name}:{len(file_bytes)}"
                if upload_sig in st.session_state["processed_uploads"]:
                    continue
                with st.spinner(f"Indexing {uf.name}..."):
                    try:
                        processed = process_uploaded_pdf(
                            file_name=uf.name,
                            file_bytes=file_bytes,
                            conversation_id=active_id,
                        )
                        if processed.is_scanned:
                            st.warning(processed.warning)
                            st.session_state["processed_uploads"].add(upload_sig)
                            continue
                        vector_store.add_chunks(processed.chunks)
                        history_mgr.add_document(
                            conversation_id=active_id,
                            filename=processed.filename,
                            file_path=processed.file_path,
                            file_size=processed.file_size,
                            page_count=processed.page_count,
                            chunk_count=len(processed.chunks),
                        )
                        st.session_state["processed_uploads"].add(upload_sig)
                        st.success(
                            f"Indexed `{processed.filename}` ({processed.page_count} pages)"
                        )
                    except (PDFProcessingError, EmbeddingError) as exc:
                        st.error(str(exc))

        saved_docs = history_mgr.get_documents(active_id)
        workspace_docs = _workspace_pdf_records(active_id)
        if saved_docs or workspace_docs:
            for doc in workspace_docs:
                st.markdown(
                    f'<div class="doc-chip">'
                    f'<span>📄 {html.escape(doc["filename"])}</span>'
                    f'<span class="doc-chip-meta">Attached</span>'
                    f"</div>",
                    unsafe_allow_html=True,
                )
            for doc in saved_docs:
                st.markdown(
                    f'<div class="doc-chip">'
                    f'<span>📄 {html.escape(doc["filename"])}</span>'
                    f'<span class="doc-chip-meta">{doc["page_count"]}p</span>'
                    f"</div>",
                    unsafe_allow_html=True,
                )
            if st.button("Remove PDFs from Chat", use_container_width=True, key="clear_pdfs"):
                history_mgr.clear_documents(active_id)
                dismissed = st.session_state.setdefault("dismissed_workspace_pdfs", set())
                for doc in workspace_docs:
                    dismissed.add(f"{active_id}:{doc['filename']}")
                if active_id in st.session_state.get("vector_stores", {}):
                    st.session_state["vector_stores"][active_id].clear()
                st.rerun()

        st.divider()

        # AI Response Settings
        st.markdown('<div class="sidebar-section-label">AI Settings</div>', unsafe_allow_html=True)
        selected_model = st.selectbox(
            "NVIDIA Model",
            options=model_ids,
            index=model_ids.index(st.session_state["selected_model"]) if model_ids else 0,
            format_func=lambda mid: get_model_spec(mid, endpoint_models).display_name,
            help="Models supported by the configured NVIDIA NIM endpoint.",
        )
        st.session_state["selected_model"] = selected_model
        active_spec = get_model_spec(selected_model, endpoint_models)
        st.caption(active_spec.description)

        if active_spec.supports_temperature:
            st.session_state["temperature"] = st.slider(
                "Creativity (Temperature)",
                min_value=float(active_spec.min_temperature),
                max_value=float(active_spec.max_temperature),
                value=float(st.session_state["temperature"]),
                step=0.05,
                help="Lower values produce more focused answers; higher values increase creativity.",
            )

        st.session_state["response_style"] = st.radio(
            "Answer Detail",
            options=["Short", "Detailed"],
            index=0 if st.session_state["response_style"] == "Short" else 1,
            horizontal=True,
        )

        tavily_ready = is_tavily_configured()
        web_options = ["Off", "Auto", "Always On"] if tavily_ready else ["Off"]
        current_web_mode = st.session_state["web_search_mode"]
        if current_web_mode not in web_options:
            current_web_mode = web_options[0]
        st.session_state["web_search_mode"] = st.radio(
            "Web Search (Tavily)",
            options=web_options,
            index=web_options.index(current_web_mode),
            horizontal=True,
            help=(
                "Auto searches Tavily only when a prompt asks for current or live info."
                if tavily_ready
                else "Set TAVILY_API_KEY in .env to enable live web search."
            ),
        )

    return active_id, endpoint_models


def render_welcome_screen() -> None:
    """Display the welcome hero and clickable example prompt cards."""
    st.markdown(
        """
        <div class="welcome-hero">
          <div class="welcome-badge">⚡ Powered by NVIDIA NIM &amp; Nemotron</div>
          <h1>How can I help you today?</h1>
          <p>
            Ask a question, search the live web with Tavily, or upload text-based PDFs
            in the sidebar for grounded answers with page citations.
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    cols = st.columns(2)
    for idx, item in enumerate(EXAMPLE_PROMPTS):
        with cols[idx % 2]:
            if st.button(
                f"✨ **{item['title']}**\n\n{item['prompt']}",
                key=f"example_prompt_{idx}",
                use_container_width=True,
            ):
                st.session_state["pending_prompt"] = item["prompt"]
                st.rerun()


def handle_user_turn(
    prompt: str,
    conversation_id: str,
    history_mgr: ChatHistoryManager,
    endpoint_models: list[str],
) -> None:
    """Process a single user turn: optional PDF RAG, optional Tavily search, and streaming."""
    cleaned_prompt = (prompt or "").strip()
    if not cleaned_prompt:
        st.warning("Please enter a non-empty message.")
        return

    # Load prior history before adding the new user turn
    prior_messages = history_mgr.get_messages(conversation_id)
    user_msg = history_mgr.add_user_message(conversation_id, cleaned_prompt)
    user_msg["timestamp"] = utc_now_iso()

    with st.chat_message("user", avatar="🧑"):
        st.markdown(cleaned_prompt)
        render_message_extras(user_msg, msg_key=f"u_{user_msg['id']}", theme=st.session_state["theme"])

    selected_model = st.session_state["selected_model"]
    temperature = st.session_state["temperature"]
    response_style = st.session_state["response_style"]
    web_mode = st.session_state["web_search_mode"]

    sources: list[dict[str, str]] = []
    web_context = ""
    used_web_search = False

    pdf_refs: list[dict[str, Any]] = []
    pdf_context = ""
    used_pdf_rag = False

    with st.chat_message("assistant", avatar="🤖"):
        # 1. Retrieve PDF context if documents (uploaded or workspace-attached) are indexed
        saved_docs = history_mgr.get_documents(conversation_id)
        workspace_docs = _workspace_pdf_records(conversation_id)
        if saved_docs or workspace_docs:
            with st.spinner("Searching attached PDFs..."):
                try:
                    vector_store = get_vector_store(conversation_id, history_mgr)
                    if vector_store.chunks:
                        pdf_refs, pdf_context = vector_store.retrieve(cleaned_prompt)
                        used_pdf_rag = bool(pdf_refs)
                except EmbeddingError as exc:
                    st.warning(str(exc))

        # 2. Run Tavily web search if enabled/triggered
        run_web = web_mode == "Always On" or (
            web_mode == "Auto" and should_auto_search(cleaned_prompt)
        )
        if run_web and is_tavily_configured():
            with st.spinner("Searching the web with Tavily..."):
                try:
                    sources, web_context = search_web(cleaned_prompt)
                    used_web_search = bool(sources)
                except WebSearchError as exc:
                    st.warning(str(exc))

        # 3. Stream answer from NVIDIA NIM
        try:
            with st.spinner("Thinking..."):
                token_stream = stream_chat_response(
                    user_prompt=cleaned_prompt,
                    history=prior_messages,
                    model=selected_model,
                    temperature=temperature,
                    response_style=response_style,
                    web_context=web_context,
                    pdf_context=pdf_context,
                    endpoint_model_ids=endpoint_models,
                )
                full_response = st.write_stream(token_stream)
        except ChatServiceError as exc:
            st.error(str(exc))
            return
        except Exception as exc:
            st.error(f"Unexpected error: {sanitize_error_message(exc)}")
            return

        if not isinstance(full_response, str) or not full_response.strip():
            st.warning("The model returned an empty response. Please try again.")
            return

        saved_assistant = history_mgr.add_assistant_message(
            conversation_id=conversation_id,
            content=full_response,
            sources=sources,
            pdf_refs=pdf_refs,
            used_web_search=used_web_search,
            used_pdf_rag=used_pdf_rag,
            model_used=selected_model,
        )
        saved_assistant["timestamp"] = utc_now_iso()
        render_message_extras(
            saved_assistant,
            msg_key=f"a_{saved_assistant['id']}",
            theme=st.session_state["theme"],
        )
        st.rerun()


def main() -> None:
    history_mgr = get_history_manager()
    init_session_state(history_mgr)
    load_css(st.session_state["theme"])

    conn_info = cached_connection_status(
        st.session_state["conn_refresh_nonce"], NVIDIA_BASE_URL
    )
    active_conv_id, endpoint_models = render_sidebar(history_mgr, conn_info)
    active_conv = history_mgr.ensure_conversation(
        active_conv_id, st.session_state["selected_model"]
    )
    active_conv_id = active_conv["id"]
    st.session_state["active_conversation_id"] = active_conv_id

    # Top header bar
    active_spec = get_model_spec(st.session_state["selected_model"], endpoint_models)
    st.markdown(
        f"""
        <div class="chat-topbar">
          <div class="chat-topbar-title">💬 {html.escape(active_conv["title"] or "New Chat")}</div>
          <div class="chat-topbar-model">{html.escape(active_spec.display_name)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    messages = history_mgr.get_messages(active_conv_id)
    if not messages and not st.session_state.get("pending_prompt"):
        render_welcome_screen()
    else:
        for msg in messages:
            avatar = "🧑" if msg["role"] == "user" else "🤖"
            with st.chat_message(msg["role"], avatar=avatar):
                st.markdown(msg["content"])
                render_message_extras(
                    msg,
                    msg_key=f"hist_{msg['id']}",
                    theme=st.session_state["theme"],
                )

    chat_input = st.chat_input("Ask anything, search the web, or ask about your PDF...")
    prompt_to_run = chat_input or st.session_state.pop("pending_prompt", None)

    if prompt_to_run is not None:
        if not prompt_to_run.strip():
            st.warning("Please enter a message before sending.")
        else:
            handle_user_turn(
                prompt=prompt_to_run,
                conversation_id=active_conv_id,
                history_mgr=history_mgr,
                endpoint_models=endpoint_models,
            )


if __name__ == "__main__":
    main()
