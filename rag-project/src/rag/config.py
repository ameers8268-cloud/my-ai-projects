import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent.parent
DATA_DIR = BASE_DIR / "data"
DOCUMENTS_DIR = DATA_DIR / "documents"
VECTORSTORE_DIR = DATA_DIR / "vectorstore"


class Config:
    """Central configuration for the RAG application."""

    # HuggingFace models (local, no API key needed)
    LLM_MODEL: str = os.getenv("LLM_MODEL", "google/flan-t5-base")
    EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")

    # Generation settings
    MAX_NEW_TOKENS: int = int(os.getenv("MAX_NEW_TOKENS", "512"))

    # Chunking
    CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "1000"))
    CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "200"))

    # Retrieval
    TOP_K: int = int(os.getenv("TOP_K", "4"))

    # Paths
    DOCUMENTS_DIR: Path = DOCUMENTS_DIR
    VECTORSTORE_DIR: Path = VECTORSTORE_DIR
