"""Main entry point for the RAG application."""

import argparse
import sys

from rag.chain import RAGChain
from rag.chunker import TextChunker
from rag.config import Config
from rag.document_loader import DocumentLoader
from rag.embeddings import EmbeddingManager
from rag.vector_store import VectorStore


def ingest(source_dir: str | None = None) -> None:
    """Load documents, chunk them, embed, and save to vector store."""
    source = source_dir or str(Config.DOCUMENTS_DIR)
    print(f"Loading documents from: {source}")

    loader = DocumentLoader(source)
    documents = loader.load()
    if not documents:
        print("No documents to ingest. Add files to the data/documents/ directory.")
        return

    chunker = TextChunker()
    chunks = chunker.split(documents)

    embedding_manager = EmbeddingManager()
    store = VectorStore(embedding_manager.get_embeddings())
    store.build(chunks)
    store.save()

    print("Ingestion complete!")


def query(question: str, show_sources: bool = False) -> None:
    """Query the RAG system with a question."""
    embedding_manager = EmbeddingManager()
    store = VectorStore(embedding_manager.get_embeddings())
    store.load()

    chain = RAGChain(store)

    if show_sources:
        result = chain.ask_with_sources(question)
        print(f"\nAnswer: {result['answer']}\n")
        print("Sources:")
        for i, src in enumerate(result["sources"], 1):
            meta = src["metadata"]
            print(f"  [{i}] {meta.get('source', 'unknown')}")
            print(f"      {src['content']}")
    else:
        answer = chain.ask(question)
        print(f"\nAnswer: {answer}")


def interactive() -> None:
    """Start an interactive Q&A session."""
    embedding_manager = EmbeddingManager()
    store = VectorStore(embedding_manager.get_embeddings())
    store.load()

    chain = RAGChain(store)

    print("RAG Interactive Mode (type 'quit' or 'exit' to stop)")
    print("-" * 50)

    while True:
        try:
            question = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not question:
            continue
        if question.lower() in ("quit", "exit"):
            print("Goodbye!")
            break

        answer = chain.ask(question)
        print(f"\nAssistant: {answer}")


def main() -> None:
    parser = argparse.ArgumentParser(description="RAG Application")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # ingest command
    ingest_parser = subparsers.add_parser("ingest", help="Ingest documents into the vector store")
    ingest_parser.add_argument(
        "--source", "-s", type=str, default=None,
        help="Source directory for documents (default: data/documents/)",
    )

    # query command
    query_parser = subparsers.add_parser("query", help="Ask a single question")
    query_parser.add_argument("question", type=str, help="The question to ask")
    query_parser.add_argument(
        "--sources", action="store_true",
        help="Show source documents with the answer",
    )

    # chat command
    subparsers.add_parser("chat", help="Start an interactive Q&A session")

    args = parser.parse_args()

    if args.command == "ingest":
        ingest(args.source)
    elif args.command == "query":
        query(args.question, args.sources)
    elif args.command == "chat":
        interactive()
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
