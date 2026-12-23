import pymupdf
import pytest

from paperpilot.ingestion.pdf_loader import load_pdf


def test_load_pdf(tmp_path):

    path = tmp_path / "sample.pdf"

    with pymupdf.open() as pdf:

        page = pdf.new_page()
        page.insert_text((72, 72), "Introduction to RAG")

        page = pdf.new_page()
        page.insert_text((72, 72), "Vector retrieval")

        pdf.save(path)

    documents = load_pdf(path)

    assert len(documents) == 2

    assert "Introduction to RAG" in documents[0].page_content

    assert documents[0].metadata["page"] == 1
    assert documents[1].metadata["page"] == 2

    assert documents[0].metadata["file_name"] == "sample.pdf"


def test_missing_pdf(tmp_path):

    with pytest.raises(FileNotFoundError):
        load_pdf(tmp_path / "missing.pdf")