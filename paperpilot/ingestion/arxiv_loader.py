import re
import xml.etree.ElementTree as ET

from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit

import requests

from langchain_core.documents import Document
from paperpilot.ingestion.pdf_loader import load_pdf


ARXIV_API = "https://export.arxiv.org/api/query"

ATOM_NS = {
    "atom": "http://www.w3.org/2005/Atom"
}

ARXIV_ID_PATTERN = re.compile(
    r"(?:\d{4}\.\d{4,5}|[a-zA-Z][\w.-]*/\d{7})(?:v\d+)?"
)


def extract_arxiv_id(source: str) -> str | None:

    source = source.strip()

    if source.startswith(("http://", "https://")):

        parsed = urlsplit(source)

        if parsed.hostname not in {
            "arxiv.org",
            "www.arxiv.org",
            "export.arxiv.org"
        }:
            return None

        path = parsed.path.strip("/")

        if path.startswith(("abs/", "pdf/")):
            source = path.split("/", 1)[1]
            source = source.removesuffix(".pdf")
        else:
            return None

    if ARXIV_ID_PATTERN.fullmatch(source):
        return source

    return None


def load_arxiv(query: str) -> list[Document]:

    query = query.strip()

    if not query:
        raise ValueError("arXiv query cannot be empty")

    arxiv_id = extract_arxiv_id(query)

    if arxiv_id:
        params = {"id_list": arxiv_id}
    else:
        if query.startswith(("http://", "https://")):
            raise ValueError("Invalid arXiv URL")

        title_query = query.replace('"', ' ')

        params = {
            "search_query": f'ti:"{title_query}"',
            "max_results": 1,
            "sortBy": "relevance"
        }

    response = requests.get(
        ARXIV_API,
        params=params,
        timeout=30
    )

    response.raise_for_status()

    root = ET.fromstring(response.content)

    entry = root.find("atom:entry", ATOM_NS)

    if entry is None:
        raise ValueError(f"No arXiv paper found: {query}")

    paper_url = entry.findtext(
        "atom:id",
        namespaces=ATOM_NS
    )

    arxiv_id = extract_arxiv_id(paper_url or "")

    if not arxiv_id:
        raise ValueError("Invalid arXiv search result")

    title = entry.findtext(
        "atom:title",
        default=arxiv_id,
        namespaces=ATOM_NS
    )

    title = " ".join(title.split())

    pdf_url = f"https://arxiv.org/pdf/{arxiv_id}"

    pdf_response = requests.get(
        pdf_url,
        timeout=60
    )

    pdf_response.raise_for_status()

    file_name = arxiv_id.replace("/", "_") + ".pdf"

    with TemporaryDirectory() as temp_dir:

        path = Path(temp_dir) / file_name

        path.write_bytes(pdf_response.content)

        documents = load_pdf(path)

    for document in documents:

        document.metadata.update({
            "source": f"https://arxiv.org/abs/{arxiv_id}",
            "source_type": "arxiv",
            "arxiv_id": arxiv_id,
            "title": title,
            "pdf_url": pdf_url,
            "file_name": file_name
        })

    return documents