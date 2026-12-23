from pathlib import Path

from langchain_core.documents import Document

from paperpilot.ingestion.pdf_loader import load_pdf
from paperpilot.ingestion.text_loader import load_text


def load_document(file_path: str | Path) -> list[Document]:

    path = Path(file_path)
    extension = path.suffix.lower()

    if extension == ".pdf":
        return load_pdf(path)

    if extension in {".txt", ".md", ".markdown"}:
        return load_text(path)

    raise ValueError(f"Unsupported file format: {extension}")