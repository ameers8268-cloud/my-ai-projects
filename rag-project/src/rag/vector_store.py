"""FAISS-based vector store for document embeddings."""

from pathlib import Path

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from rag.config import Config


class VectorStore:
    """Manage a FAISS vector store: create, save, load, and query."""

    def __init__(self, embeddings: Embeddings, persist_dir: str | Path | None = None) -> None:
        self.embeddings = embeddings
        self.persist_dir = Path(persist_dir or Config.VECTORSTORE_DIR)
        self.store: FAISS | None = None

    def build(self, chunks: list[Document]) -> None:
        """Create a new vector store from document chunks."""
        if not chunks:
            raise ValueError("No chunks provided to build the vector store.")
        self.store = FAISS.from_documents(chunks, self.embeddings)
        print(f"Vector store built with {len(chunks)} chunks")

    def save(self) -> None:
        """Persist the vector store to disk."""
        if self.store is None:
            raise RuntimeError("No vector store to save. Call build() first.")
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.store.save_local(str(self.persist_dir))
        print(f"Vector store saved to {self.persist_dir}")

    def load(self) -> None:
        """Load a previously saved vector store from disk."""
        index_file = self.persist_dir / "index.faiss"
        if not index_file.exists():
            raise FileNotFoundError(
                f"No vector store found at {self.persist_dir}. Run ingestion first."
            )
        self.store = FAISS.load_local(
            str(self.persist_dir),
            self.embeddings,
            allow_dangerous_deserialization=True,
        )
        print(f"Vector store loaded from {self.persist_dir}")

    def similarity_search(self, query: str, k: int | None = None) -> list[Document]:
        """Return the top-k most similar documents for a query."""
        if self.store is None:
            raise RuntimeError("Vector store not initialized. Call build() or load() first.")
        return self.store.similarity_search(query, k=k or Config.TOP_K)

    def as_retriever(self, k: int | None = None):
        """Return a LangChain retriever interface."""
        if self.store is None:
            raise RuntimeError("Vector store not initialized. Call build() or load() first.")
        return self.store.as_retriever(
            search_type="similarity",
            search_kwargs={"k": k or Config.TOP_K},
        )
