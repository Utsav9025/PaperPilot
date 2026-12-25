from unittest.mock import Mock

import pymupdf
import pytest

from paperpilot.ingestion import load_arxiv, load_document


@pytest.mark.parametrize(
    "query",
    [
        "1706.03762",
        "https://arxiv.org/abs/1706.03762",
        "Attention Is All You Need"
    ]
)
def test_arxiv_loader(monkeypatch, query):

    api_response = Mock()

    api_response.content = b"""
    <feed xmlns="http://www.w3.org/2005/Atom">
        <entry>
            <id>https://arxiv.org/abs/1706.03762v1</id>
            <title>Attention Is All You Need</title>
        </entry>
    </feed>
    """

    with pymupdf.open() as pdf:

        page = pdf.new_page()

        page.insert_text(
            (72, 72),
            "Transformer architecture"
        )

        pdf_bytes = pdf.tobytes()

    pdf_response = Mock()
    pdf_response.content = pdf_bytes

    monkeypatch.setattr(
        "paperpilot.ingestion.arxiv_loader.requests.get",
        Mock(side_effect=[api_response, pdf_response])
    )

    if query == "Attention Is All You Need":
        documents = load_arxiv(query)
    else:
        documents = load_document(query)

    assert len(documents) == 1

    assert "Transformer architecture" in (
        documents[0].page_content
    )

    assert documents[0].metadata["arxiv_id"] == "1706.03762v1"

    assert documents[0].metadata["source_type"] == "arxiv"

    assert documents[0].metadata["page"] == 1

    assert documents[0].metadata["title"] == (
        "Attention Is All You Need"
    )


def test_paper_not_found(monkeypatch):

    response = Mock()

    response.content = b"""
    <feed xmlns="http://www.w3.org/2005/Atom">
    </feed>
    """

    monkeypatch.setattr(
        "paperpilot.ingestion.arxiv_loader.requests.get",
        Mock(return_value=response)
    )

    with pytest.raises(ValueError, match="No arXiv paper found"):
        load_arxiv("Nonexistent Research Paper")