import requests

from urllib.parse import urlsplit
from bs4 import BeautifulSoup
from langchain_core.documents import Document


def load_webpage(url: str) -> list[Document]:

    parsed = urlsplit(url)

    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError("Invalid web URL")

    response = requests.get(
        url,
        timeout=30,
        headers={"User-Agent": "PaperPilot/0.1"}
    )

    response.raise_for_status()

    soup = BeautifulSoup(response.text, "html.parser")

    title = (
        soup.title.get_text(strip=True)
        if soup.title
        else url
    )

    for element in soup(["script", "style", "nav", "footer"]):
        element.decompose()

    text = soup.get_text(separator="\n", strip=True)

    if not text:
        raise ValueError("No extractable text found")

    return [
        Document(
            page_content=text,
            metadata={
                "source": response.url,
                "title": title,
                "source_type": "web"
            }
        )
    ]