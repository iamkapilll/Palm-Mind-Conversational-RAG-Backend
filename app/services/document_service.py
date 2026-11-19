from io import BytesIO

from pypdf import PdfReader


def extract_text_from_pdf(file_content: bytes) -> str:
    """Extract text from all pages of a PDF."""

    pdf_file = BytesIO(file_content)
    reader = PdfReader(pdf_file)

    pages: list[str] = []

    for page in reader.pages:
        page_text = page.extract_text()

        if page_text:
            pages.append(page_text)

    return "\n".join(pages)


def extract_text_from_txt(file_content: bytes) -> str:
    """Decode a UTF-8 TXT file, removing an optional byte-order mark."""

    return file_content.decode("utf-8-sig")


def extract_text(
    file_content: bytes,
    file_type: str,
) -> str:
    """Extract text based on the document type."""

    if file_type == "pdf":
        return extract_text_from_pdf(file_content)

    if file_type == "txt":
        return extract_text_from_txt(file_content)

    raise ValueError(f"Unsupported file type: {file_type}")
