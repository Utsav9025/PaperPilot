from pathlib import Path

from langchain_core.documents import Document


def load_text(file_path: str | Path) -> list[Document]:

    path = Path(file_path)

    if not path.is_file():
        raise FileNotFoundError(path)

    extension = path.suffix.lower()

    source_types = {
        ".txt": "text",
        ".md": "markdown",
        ".markdown": "markdown"
    }

    if extension not in source_types:
        raise ValueError(f"Unsupported text format: {extension}")

    text = path.read_text(encoding="utf-8-sig").strip()

    if not text:
        raise ValueError("Document is empty")

    return [
        Document(
            page_content=text,
            metadata={
                "source": str(path.resolve()),
                "file_name": path.name,
                "title": path.stem,
                "source_type": source_types[extension]
            }
        )
    ]