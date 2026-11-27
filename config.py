"""Central configuration for the NVIDIA NIM AI Chatbot."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(dotenv_path=BASE_DIR / ".env", override=False)


@dataclass(frozen=True)
class ModelSpec:
    """Metadata and supported parameters for an NVIDIA NIM endpoint model."""

    model_id: str
    display_name: str
    description: str
    supports_temperature: bool = True
    min_temperature: float = 0.0
    max_temperature: float = 1.0
    default_temperature: float = 0.3
    supports_top_p: bool = True
    default_top_p: float = 0.9
    max_output_tokens: int = 2048
    supports_streaming: bool = True


MODEL_CATALOG: dict[str, ModelSpec] = {
    "nvidia/nemotron-3.5-bolt-e4b": ModelSpec(
        model_id="nvidia/nemotron-3.5-bolt-e4b",
        display_name="NVIDIA Nemotron 3.5 Bolt E4B",
        description="Fast, lightweight NVIDIA Nemotron model for responsive chat.",
        supports_temperature=True,
        min_temperature=0.0,
        max_temperature=1.0,
        default_temperature=0.3,
        supports_top_p=True,
        default_top_p=0.9,
        max_output_tokens=2048,
        supports_streaming=True,
    ),
    "nvidia/nemotron-3.5-lightning-30b-a3b": ModelSpec(
        model_id="nvidia/nemotron-3.5-lightning-30b-a3b",
        display_name="NVIDIA Nemotron 3.5 Lightning 30B",
        description="High-speed MoE NVIDIA Nemotron model for balanced reasoning and chat.",
        supports_temperature=True,
        min_temperature=0.0,
        max_temperature=1.0,
        default_temperature=0.3,
        supports_top_p=True,
        default_top_p=0.9,
        max_output_tokens=2048,
        supports_streaming=True,
    ),
    "nvidia/nemotron-3.5-super-vl-120b-a12b": ModelSpec(
        model_id="nvidia/nemotron-3.5-super-vl-120b-a12b",
        display_name="NVIDIA Nemotron 3.5 Super 120B",
        description="High-accuracy NVIDIA Nemotron model for detailed reasoning and RAG.",
        supports_temperature=True,
        min_temperature=0.0,
        max_temperature=1.0,
        default_temperature=0.3,
        supports_top_p=True,
        default_top_p=0.9,
        max_output_tokens=2048,
        supports_streaming=True,
    ),
    "nvidia/nemotron-3-ultra-550b-a55b": ModelSpec(
        model_id="nvidia/nemotron-3-ultra-550b-a55b",
        display_name="NVIDIA Nemotron 3 Ultra 550B",
        description="Flagship large-scale NVIDIA Nemotron model for complex analysis.",
        supports_temperature=True,
        min_temperature=0.0,
        max_temperature=1.0,
        default_temperature=0.3,
        supports_top_p=True,
        default_top_p=0.9,
        max_output_tokens=2048,
        supports_streaming=True,
    ),
}

DEFAULT_NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"
DEFAULT_NVIDIA_MODEL = "nvidia/nemotron-3.5-bolt-e4b"
DEFAULT_EMBEDDING_MODEL = "nvidia/nemotron-3.5-embed-1b"

def normalize_nvidia_base_url(url: str) -> str:
    """Normalize NVIDIA NIM base URL for the OpenAI-compatible SDK."""
    cleaned = (url or "").strip().rstrip("/")
    if cleaned.endswith("/chat/completions"):
        cleaned = cleaned[: -len("/chat/completions")]
    return cleaned or DEFAULT_NVIDIA_BASE_URL


NVIDIA_API_KEY: str = os.getenv("NVIDIA_API_KEY", "").strip()
NVIDIA_BASE_URL: str = normalize_nvidia_base_url(
    os.getenv("NVIDIA_BASE_URL", DEFAULT_NVIDIA_BASE_URL)
)
NVIDIA_MODEL: str = os.getenv("NVIDIA_MODEL", DEFAULT_NVIDIA_MODEL).strip() or DEFAULT_NVIDIA_MODEL
NVIDIA_EMBEDDING_MODEL: str = (
    os.getenv("NVIDIA_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL).strip() or DEFAULT_EMBEDDING_MODEL
)
TAVILY_API_KEY: str = os.getenv("TAVILY_API_KEY", "").strip()

# Ensure a custom NVIDIA_MODEL configured via .env is selectable
if NVIDIA_MODEL not in MODEL_CATALOG:
    MODEL_CATALOG[NVIDIA_MODEL] = ModelSpec(
        model_id=NVIDIA_MODEL,
        display_name=NVIDIA_MODEL,
        description="Custom model configured via NVIDIA_MODEL environment variable.",
        supports_temperature=True,
        min_temperature=0.0,
        max_temperature=1.0,
        default_temperature=0.3,
        supports_top_p=True,
        default_top_p=0.9,
        max_output_tokens=2048,
        supports_streaming=True,
    )

# Storage paths
DATABASE_DIR = BASE_DIR / "database"
DB_PATH = DATABASE_DIR / "chat_history.db"
UPLOAD_DIR = BASE_DIR / "uploaded_files"
ASSETS_DIR = BASE_DIR / "assets"


def get_workspace_pdfs() -> list[Path]:
    """Return PDF files placed directly in the project root folder (e.g., STATS.pdf)."""
    return sorted(
        p for p in BASE_DIR.iterdir() if p.is_file() and p.suffix.lower() == ".pdf"
    )

# Limits and RAG settings
MAX_PDF_SIZE_MB = 20
MAX_PDF_SIZE_BYTES = MAX_PDF_SIZE_MB * 1024 * 1024
PDF_CHUNK_SIZE = 800
PDF_CHUNK_OVERLAP = 150
PDF_TOP_K = 5
WEB_SEARCH_MAX_RESULTS = 5
MAX_HISTORY_MESSAGES = 14
REQUEST_TIMEOUT_SECONDS = 60

RESPONSE_STYLE_CONFIG = {
    "Short": {
        "max_tokens": 512,
        "instruction": (
            "Provide a short, clear, accurate, and easy-to-understand answer. "
            "Use concise paragraphs or bullet points and avoid unnecessary fluff."
        ),
    },
    "Detailed": {
        "max_tokens": 1800,
        "instruction": (
            "Provide a thorough, well-structured, detailed explanation with clear headings, "
            "step-by-step reasoning, and practical examples where helpful."
        ),
    },
}

EXAMPLE_PROMPTS = [
    {
        "title": "Explain a concept",
        "prompt": "Explain how retrieval-augmented generation (RAG) reduces LLM hallucinations in simple terms.",
    },
    {
        "title": "Live web research",
        "prompt": "What are the latest updates on NVIDIA NIM and Nemotron models?",
    },
    {
        "title": "Code assistance",
        "prompt": "Write a clean Python function using pathlib to find the 5 largest files in a directory.",
    },
    {
        "title": "Compare architectures",
        "prompt": "Compare FAISS flat L2 search vs HNSW indexing for a medium-sized PDF knowledge base.",
    },
]
