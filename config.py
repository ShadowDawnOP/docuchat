"""
Central configuration for DocuChat.

Every tunable value in this project (chunk size, model names, top-k, etc.)
lives here and nowhere else. When we tune retrieval quality in Day 6, we
change one number in one place instead of hunting through five files.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# --- Paths ---
PROJECT_ROOT = Path(__file__).resolve().parent
UPLOAD_DIR = PROJECT_ROOT / "data" / "uploads"
CHROMA_DB_DIR = PROJECT_ROOT / "chroma_db"

# --- API keys ---
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

# --- Embedding model ---
# all-MiniLM-L6-v2: 384-dimensional, ~80MB, runs fast on CPU.
# We'll compare this against alternatives on Day 2 before treating it as final.
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"

# --- Chunking ---
# Placeholder values — we derive and justify these properly on Day 4
# rather than picking numbers arbitrarily today.
CHUNK_SIZE = 500       # characters per chunk
CHUNK_OVERLAP = 50     # characters shared between consecutive chunks

# --- Retrieval ---
TOP_K_RESULTS = 4

# --- Generation ---
# Flash is the free-tier model: fast, and enough quality for grounded
# QA over a handful of chunks. We revisit this choice properly on Day 8.
LLM_MODEL_NAME = "gemini-3.5-flash"
MAX_ANSWER_TOKENS = 1000


def validate_config() -> None:
    """Fail loudly at startup if required secrets are missing, instead of
    failing confusingly later when the first API call is made."""
    if not GEMINI_API_KEY or GEMINI_API_KEY == "your-key-here":
        raise RuntimeError(
            "GEMINI_API_KEY is not set. Copy .env.example to .env "
            "and add your real key."
        )