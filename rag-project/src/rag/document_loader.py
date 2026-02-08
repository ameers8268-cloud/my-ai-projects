"""Load documents from various file formats."""

from pathlib import Path

from langchain_community.document_loaders import (
    DirectoryLoader,
    PyPDFLoader,
    TextLoader,
    UnstructuredMarkdownLoader,
)
from langchain_core.documents import Document


class DocumentLoader:
    """Load documents from a directory, supporting .txt, .pdf, and .md files."""

    LOADER_MAP = {
        ".txt": (TextLoader, {"encoding": "utf-8"}),
        ".pdf": (PyPDFLoader, {}),
        ".md": (UnstructuredMarkdownLoader, {}),
    }

    def __init__(self, source_dir: str | Path) -> None:
        self.source_dir = Path(source_dir)

    def load(self) -> list[Document]:
        """Load all supported documents from the source directory."""
        if not self.source_dir.exists():
            raise FileNotFoundError(f"Directory not found: {self.source_dir}")

        documents: list[Document] = []
        for ext, (loader_cls, kwargs) in self.LOADER_MAP.items():
            glob_pattern = f"**/*{ext}"
            try:
                dir_loader = DirectoryLoader(
                    str(self.source_dir),
                    glob=glob_pattern,
                    loader_cls=loader_cls,
                    loader_kwargs=kwargs,
                    show_progress=True,
                    use_multithreading=True,
                )
                documents.extend(dir_loader.load())
            except Exception as e:
                print(f"Warning: Failed to load {ext} files: {e}")

        if not documents:
            print(f"No documents found in {self.source_dir}")

        return documents

    def load_file(self, file_path: str | Path) -> list[Document]:
        """Load a single file."""
        file_path = Path(file_path)
        ext = file_path.suffix.lower()

        if ext not in self.LOADER_MAP:
            raise ValueError(
                f"Unsupported file type: {ext}. "
                f"Supported: {list(self.LOADER_MAP.keys())}"
            )

        loader_cls, kwargs = self.LOADER_MAP[ext]
        loader = loader_cls(str(file_path), **kwargs)
        return loader.load()
