import re
import unicodedata
from io import BytesIO

from pypdf import PdfReader


def normalize_text(text: str) -> str:
    """Normalize Unicode and whitespace while keeping paragraph boundaries."""

    text = unicodedata.normalize("NFC", text).replace("\r\n", "\n").replace("\r", "\n")
    lines = [re.sub(r"[\t \v\f]+", " ", line).strip() for line in text.split("\n")]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def extract_pdf_pages(file_content: bytes) -> list[tuple[int, str]]:
    """Extract normalized text from each nonempty PDF page with its page number."""

    reader = PdfReader(BytesIO(file_content))
    pages: list[tuple[int, str]] = []

    for page_number, page in enumerate(reader.pages, start=1):
        page_text = normalize_text(page.extract_text() or "")
        if page_text:
            pages.append((page_number, page_text))

    return pages


def extract_text_from_pdf(file_content: bytes) -> str:
    """Extract text from all nonempty PDF pages."""

    return "\n".join(text for _, text in extract_pdf_pages(file_content))


def extract_text_from_txt(file_content: bytes) -> str:
    """Decode a UTF-8 TXT file, removing an optional byte-order mark."""

    return file_content.decode("utf-8-sig")


def extract_text(
    file_content: bytes,
    file_type: str,
) -> str:
    """Extract text based on the document type."""

    return "\n".join(text for _, text in extract_pages(file_content, file_type))


def extract_pages(file_content: bytes, file_type: str) -> list[tuple[int | None, str]]:
    """Extract normalized page text, retaining PDF page numbers when available."""

    if file_type == "pdf":
        return extract_pdf_pages(file_content)

    if file_type == "txt":
        return [(None, normalize_text(extract_text_from_txt(file_content)))]

    raise ValueError(f"Unsupported file type: {file_type}")
