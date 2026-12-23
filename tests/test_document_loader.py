import pymupdf
import pytest

from paperpilot.ingestion import load_document


@pytest.mark.parametrize(
    "extension, source_type",
    [
        (".txt", "text"),
        (".md", "markdown"),
        (".markdown", "markdown")
    ]
)
def test_text_document(tmp_path, extension, source_type):

    path = tmp_path / f"sample{extension}"

    path.write_text(
        "Introduction to Retrieval Augmented Generation",
        encoding="utf-8"
    )

    documents = load_document(path)

    assert len(documents) == 1
    assert "Retrieval Augmented Generation" in documents[0].page_content
    assert documents[0].metadata["source_type"] == source_type


def test_empty_document(tmp_path):

    path = tmp_path / "empty.txt"
    path.write_text("", encoding="utf-8")

    with pytest.raises(ValueError, match="Document is empty"):
        load_document(path)


def test_unsupported_format(tmp_path):

    path = tmp_path / "sample.csv"
    path.write_text("a,b,c", encoding="utf-8")

    with pytest.raises(ValueError, match="Unsupported file format"):
        load_document(path)


def test_pdf_dispatch(tmp_path):

    path = tmp_path / "sample.pdf"

    with pymupdf.open() as pdf:

        page = pdf.new_page()
        page.insert_text((72, 72), "PaperPilot PDF test")

        pdf.save(path)

    documents = load_document(path)

    assert len(documents) == 1
    assert documents[0].metadata["source_type"] == "pdf"
    assert documents[0].metadata["page"] == 1