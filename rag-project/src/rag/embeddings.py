"""Manage embedding generation via HuggingFace (local)."""

from langchain_huggingface import HuggingFaceEmbeddings

from rag.config import Config


class EmbeddingManager:
    """Wrapper around HuggingFace sentence-transformers embeddings (runs locally)."""

    def __init__(self, model: str | None = None) -> None:
        model_name = model or Config.EMBEDDING_MODEL
        print(f"Loading embedding model: {model_name}")
        self.embeddings = HuggingFaceEmbeddings(
            model_name=model_name,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )

    def get_embeddings(self) -> HuggingFaceEmbeddings:
        """Return the embeddings instance for use with vector stores."""
        return self.embeddings
