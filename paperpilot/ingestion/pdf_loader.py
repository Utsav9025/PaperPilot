from pathlib import Path

import pymupdf
from langchain_core.documents import Document


def load_pdf(file_path: str | Path) -> list[Document]:

    path = Path(file_path)

    if not path.is_file():
        raise FileNotFoundError(path)

    documents = []

    with pymupdf.open(path) as pdf:

        if pdf.needs_pass:
            raise ValueError("Password-protected PDF")

        title = (
            pdf.metadata.get("title") or path.stem
        )

        for page_number, page in enumerate(pdf, start=1):

            text = page.get_text("text").strip()

            if not text:
                continue

            document = Document(
                page_content=text,
                metadata={
                    "source": str(path.resolve()),
                    "file_name": path.name,
                    "title": title,
                    "page": page_number,
                    "source_type": "pdf"
                }
            )

            documents.append(document)

    if not documents:
        raise ValueError("No extractable text found in PDF")

    return documents