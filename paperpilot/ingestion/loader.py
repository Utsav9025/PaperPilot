from pathlib import Path

from langchain_core.documents import Document

from paperpilot.ingestion.pdf_loader import load_pdf
from paperpilot.ingestion.text_loader import load_text
from paperpilot.ingestion.web_loader import load_webpage


def load_document(source: str | Path) -> list[Document]:

    if isinstance(source, str) and source.startswith(
        ("http://", "https://")
    ):
        return load_webpage(source)

    path = Path(source)
    extension = path.suffix.lower()

    if extension == ".pdf":
        return load_pdf(path)

    if extension in {".txt", ".md", ".markdown"}:
        return load_text(path)

    raise ValueError(f"Unsupported file format: {extension}")