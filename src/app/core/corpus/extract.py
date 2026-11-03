"""HTML and PDF to readable text: one paragraph (or table row, cells joined by " | ") per line."""

import io
import logging
import re

from bs4 import BeautifulSoup
from bs4.element import NavigableString, Tag
from pypdf import PdfReader

# pypdf warns about fonts it reads well enough (it suggests fontTools); keep ingest output readable.
logging.getLogger("pypdf").setLevel(logging.ERROR)

# Not <form>: ASP.NET wraps whole pages in one.
_DROP = ["script", "style", "noscript", "nav", "header", "footer", "iframe", "svg"]
_BLOCKS = [
    "p", "div", "br", "tr", "li", "dt", "dd", "table", "section", "article", "blockquote", "pre",
    "h1", "h2", "h3", "h4", "h5", "h6", "ul", "ol",
]  # fmt: skip
# Where the document lives on a page, most specific first. RBI pages keep it in `table.tablebg`,
# inside a <main> that also holds menus and an archive tree.
_CONTENT = ["table.tablebg", "div.text1", "article", "main"]
_CELLS = re.compile(r"( ?\| ?)+")
# A PDF line that starts a new paragraph: a numbered or lettered item, or a bullet.
_ITEM = re.compile(r"^(\(?[0-9ivxlcdm]{1,4}[.)]|\(?[a-z][.)]|[•●▪◦*-] )", re.IGNORECASE)


def normalize_ws(text: str) -> str:
    return " ".join(text.split())


def extract_text(body: bytes, *, pdf: bool) -> str:
    return pdf_to_text(body) if pdf else html_to_text(body)


def html_to_text(html: bytes | str) -> str:
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup.find_all(_DROP):
        tag.decompose()
    root: Tag = soup.body or soup
    for selector in _CONTENT:
        if found := soup.select(selector):
            root = max(found, key=lambda n: len(n.get_text()))
            break
    for text in root.find_all(string=True):
        if type(text) is not NavigableString or text.find_parent("pre"):  # not comments
            continue
        text.replace_with(re.sub(r"\s+", " ", text))
    for cell in root.find_all(["td", "th"]):
        cell.insert_after(" | ")
    for block in root.find_all(_BLOCKS):
        block.insert_before("\n")
        block.insert_after("\n")
    return _lines(root.get_text())


def pdf_to_text(data: bytes) -> str:
    """Page text from pypdf, with wrapped lines joined back into paragraphs."""
    reader = PdfReader(io.BytesIO(data))
    paragraphs: list[str] = []
    current = ""
    for page in reader.pages:
        for raw in (page.extract_text() or "").splitlines():
            line = normalize_ws(raw)
            if not line:
                continue
            if current and (current.endswith((".", ":", ";")) or _ITEM.match(line)):
                paragraphs.append(current)
                current = line
            else:
                current = f"{current} {line}" if current else line
    if current:
        paragraphs.append(current)
    return "\n".join(paragraphs)


def _lines(text: str) -> str:
    lines = (_CELLS.sub(" | ", normalize_ws(line)).strip(" |") for line in text.splitlines())
    return "\n".join(line for line in lines if line)
