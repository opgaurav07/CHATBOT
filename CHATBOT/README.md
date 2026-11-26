# NVIDIA NIM AI Assistant

A modern, ChatGPT-inspired AI chatbot built with **Python**, **Streamlit**, **NVIDIA NIM API**, **Tavily Web Search**, **PyPDF**, **FAISS**, and **SQLite**.

## Features

- **Real-Time Streaming AI Chat**: Powered by NVIDIA NIM (`https://integrate.api.nvidia.com/v1`) and NVIDIA Nemotron / Meta Llama models using the official OpenAI-compatible Python SDK.
- **Modern ChatGPT-Style UI**: Dark & Light theme switcher, collapsible sidebar, chat timestamps, user & assistant avatars, copy-to-clipboard buttons, welcome screen with example prompts, and live API connection status indicator.
- **Live Web Search (Tavily)**: `Off`, `Auto` (smart detection for current/recent queries), and `Always On` modes with transparent `"Web Search Used"` badges and clickable source links.
- **PDF Chat (RAG with PyPDF + FAISS)**: Upload text-based PDFs (up to 20 MB), extract and chunk pages, generate asymmetric NVIDIA NIM retrieval embeddings (`nvidia/nemotron-3.5-embed-1b`), query with FAISS, and cite filename + page numbers. Scanned/image-only PDFs are detected cleanly with a clear unsupported-document notice.
- **Persistent SQLite Chat History**: Automatically saves conversations, messages, citations, and PDF records in SQLite so you can create, reopen, clear, or delete conversations anytime.
- **Endpoint-Aware AI Settings**: Select models supported by your NVIDIA NIM endpoint, tune temperature (creativity), and switch between `Short` (default) and `Detailed` answers.

## Project Structure

```text
CHATBOT/
├── app.py                     # Streamlit frontend and chat orchestration
├── config.py                  # Environment variables, model catalog, and limits
├── requirements.txt           # Python dependencies
├── .env.example               # Example environment configuration
├── .gitignore                 # Excludes .env, .venv, local DB, and uploads
├── README.md
├── assets/
│   └── style.css              # Custom dark/light theme & chat UI styling
├── database/
│   ├── __init__.py
│   └── db.py                  # SQLite schema and CRUD operations
├── modules/
│   ├── __init__.py
│   ├── chat.py                # NVIDIA NIM chat streaming & model discovery
│   ├── web_search.py          # Tavily Search API integration
│   ├── pdf_processor.py       # PyPDF extraction, scanned detection & chunking
│   ├── embeddings.py          # NVIDIA embeddings + FAISS vector store
│   └── history.py             # Conversation history & document lifecycle
├── utils/
│   ├── __init__.py
│   └── helpers.py             # Validation, timestamps, and secret redaction
├── tests/
│   └── test_chatbot.py        # Automated unit and integration tests
└── uploaded_files/            # Stored PDFs scoped by conversation
```

## Obtaining API Keys

1. **NVIDIA API Key (`NVIDIA_API_KEY`)**:
   - Visit [NVIDIA Build](https://build.nvidia.com/).
   - Sign in or create an NVIDIA Developer account.
   - Open any model in the API Catalog (for example, `nvidia/nemotron-3.5-bolt-e4b`), click **Get API Key**, and copy the key starting with `nvapi-`.
2. **Tavily API Key (`TAVILY_API_KEY`)**:
   - Visit [Tavily](https://app.tavily.com/).
   - Sign up for an account and copy your API key starting with `tvly-` from the dashboard.

## Setup & Installation

### 1. Create and activate a virtual environment

**Windows (PowerShell):**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

*(If `python` resolves to a Windows Store alias, use `C:\Python313\python.exe -m venv .venv`.)*

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure environment variables

Copy `.env.example` to `.env` and fill in your API keys:

```bash
cp .env.example .env
```

```env
NVIDIA_API_KEY=nvapi-your-nvidia-api-key-here
NVIDIA_MODEL=nvidia/nemotron-3.5-bolt-e4b
NVIDIA_EMBEDDING_MODEL=nvidia/nemotron-3.5-embed-1b
NVIDIA_BASE_URL=https://integrate.api.nvidia.com/v1
TAVILY_API_KEY=tvly-your-tavily-api-key-here
```

### 4. Run the application

```bash
streamlit run app.py
```

If using the project virtual environment directly on Windows without activating it:

```powershell
.venv\Scripts\streamlit.exe run app.py
```

## Running Tests

```bash
pytest -v
```
