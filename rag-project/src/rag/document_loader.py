"""Load documents from various file formats."""

import json
from pathlib import Path

from langchain_community.document_loaders import (
    CSVLoader,
    DirectoryLoader,
    PyPDFLoader,
    TextLoader,
    UnstructuredExcelLoader,
    UnstructuredHTMLLoader,
    UnstructuredMarkdownLoader,
    UnstructuredPowerPointLoader,
    UnstructuredWordDocumentLoader,
    UnstructuredXMLLoader,
)
from langchain_core.documents import Document


class JSONLoader:
    """Simple loader for .json files."""

    def __init__(self, file_path: str, **kwargs) -> None:
        self.file_path = file_path

    def load(self) -> list[Document]:
        with open(self.file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        text = json.dumps(data, indent=2, ensure_ascii=False)
        return [Document(page_content=text, metadata={"source": self.file_path})]

    def lazy_load(self):
        yield from self.load()


class DocumentLoader:
    """Load documents from a directory, supporting multiple file formats."""

    LOADER_MAP = {
        # Text
        ".txt": (TextLoader, {"encoding": "utf-8"}),
        ".md": (UnstructuredMarkdownLoader, {}),
        ".log": (TextLoader, {"encoding": "utf-8"}),
        # Documents
        ".pdf": (PyPDFLoader, {}),
        ".docx": (UnstructuredWordDocumentLoader, {}),
        ".doc": (UnstructuredWordDocumentLoader, {}),
        ".pptx": (UnstructuredPowerPointLoader, {}),
        ".ppt": (UnstructuredPowerPointLoader, {}),
        # Data
        ".csv": (CSVLoader, {"encoding": "utf-8"}),
        ".xlsx": (UnstructuredExcelLoader, {}),
        ".xls": (UnstructuredExcelLoader, {}),
        ".json": (JSONLoader, {}),
        # Web
        ".html": (UnstructuredHTMLLoader, {}),
        ".htm": (UnstructuredHTMLLoader, {}),
        ".xml": (UnstructuredXMLLoader, {}),
        # Code
        ".py": (TextLoader, {"encoding": "utf-8"}),
        ".js": (TextLoader, {"encoding": "utf-8"}),
        ".ts": (TextLoader, {"encoding": "utf-8"}),
        ".java": (TextLoader, {"encoding": "utf-8"}),
        ".c": (TextLoader, {"encoding": "utf-8"}),
        ".cpp": (TextLoader, {"encoding": "utf-8"}),
        ".go": (TextLoader, {"encoding": "utf-8"}),
        ".rs": (TextLoader, {"encoding": "utf-8"}),
        ".sql": (TextLoader, {"encoding": "utf-8"}),
        ".yaml": (TextLoader, {"encoding": "utf-8"}),
        ".yml": (TextLoader, {"encoding": "utf-8"}),
        ".toml": (TextLoader, {"encoding": "utf-8"}),
        ".ini": (TextLoader, {"encoding": "utf-8"}),
        ".cfg": (TextLoader, {"encoding": "utf-8"}),
        ".env": (TextLoader, {"encoding": "utf-8"}),
        ".sh": (TextLoader, {"encoding": "utf-8"}),
        ".bat": (TextLoader, {"encoding": "utf-8"}),
        ".ps1": (TextLoader, {"encoding": "utf-8"}),
        ".r": (TextLoader, {"encoding": "utf-8"}),
        ".rb": (TextLoader, {"encoding": "utf-8"}),
        ".php": (TextLoader, {"encoding": "utf-8"}),
        ".swift": (TextLoader, {"encoding": "utf-8"}),
        ".kt": (TextLoader, {"encoding": "utf-8"}),
        ".scala": (TextLoader, {"encoding": "utf-8"}),
        ".dart": (TextLoader, {"encoding": "utf-8"}),
    }

    SUPPORTED_EXTENSIONS = list(LOADER_MAP.keys())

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
                loaded = dir_loader.load()
                if loaded:
                    print(f"  Loaded {len(loaded)} {ext} file(s)")
                    documents.extend(loaded)
            except Exception as e:
                print(f"Warning: Failed to load {ext} files: {e}")

        if not documents:
            print(f"No documents found in {self.source_dir}")
        else:
            print(f"Total: {len(documents)} document(s) loaded")

        return documents

    def load_file(self, file_path: str | Path) -> list[Document]:
        """Load a single file."""
        file_path = Path(file_path)
        ext = file_path.suffix.lower()

        if ext not in self.LOADER_MAP:
            raise ValueError(
                f"Unsupported file type: {ext}. "
                f"Supported: {self.SUPPORTED_EXTENSIONS}"
            )

        loader_cls, kwargs = self.LOADER_MAP[ext]
        loader = loader_cls(str(file_path), **kwargs)
        return loader.load()
