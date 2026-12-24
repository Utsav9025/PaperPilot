from unittest.mock import Mock

import pytest

from paperpilot.ingestion import load_document
from paperpilot.ingestion.web_loader import load_webpage


def test_web_loader(monkeypatch):

    response = Mock()

    response.url = "https://example.com"

    response.text = """
        <html>
            <head>
                <title>Introduction to RAG</title>
            </head>
            <body>
                <p>RAG combines retrieval and generation.</p>
                <script>console.log("hello")</script>
            </body>
        </html>
    """

    monkeypatch.setattr(
        "paperpilot.ingestion.web_loader.requests.get",
        Mock(return_value=response)
    )

    documents = load_document("https://example.com")

    assert len(documents) == 1
    assert documents[0].metadata["source_type"] == "web"
    assert documents[0].metadata["title"] == "Introduction to RAG"
    assert "RAG combines retrieval" in documents[0].page_content
    assert "console.log" not in documents[0].page_content


def test_invalid_url():

    with pytest.raises(ValueError, match="Invalid web URL"):
        load_webpage("invalid-url")