"""Load PDF files and extract their text page by page."""

import hashlib
from pathlib import Path
from typing import TypedDict

import pymupdf


class PageText(TypedDict):
    """Text of a single page."""

    page_number: int
    text: str


class ExtractedDocument(TypedDict):
    """Text extracted from a whole PDF."""

    document_id: str
    document_name: str
    pages: list[PageText]
    total_pages: int


class InvalidPDFError(ValueError):
    """The file cannot be read as a PDF."""


class NoExtractableTextError(ValueError):
    """The PDF is readable but contains no text (for example, a scan)."""


def extract_pdf_text(pdf_path: str | Path) -> ExtractedDocument:
    """Extract text from a PDF, one entry per page.

    Args:
        pdf_path: Location of the PDF file.

    Returns:
        The document ID, filename, pages (numbered from 1) and page count.
        The ID is the SHA-256 hash of the file's bytes, so identical files
        share an ID whatever they are called. Blank pages are kept with
        empty text.

    Raises:
        FileNotFoundError: No file exists at ``pdf_path``.
        InvalidPDFError: The file is damaged, password-protected or not a PDF.
        NoExtractableTextError: No page contains any text.
    """
    path = Path(pdf_path)
    if not path.is_file():
        raise FileNotFoundError(f"PDF file not found: {path}")

    try:
        with pymupdf.open(path) as document:
            if not document.is_pdf:
                raise InvalidPDFError(f"Not a PDF file: {path.name}")
            if document.needs_pass:
                raise InvalidPDFError(f"PDF is password-protected: {path.name}")

            pages: list[PageText] = [
                {"page_number": number, "text": page.get_text().strip()}
                for number, page in enumerate(document, start=1)
            ]
    except pymupdf.FileDataError as error:
        # Also covers empty files (EmptyFileError is a subclass).
        raise InvalidPDFError(f"Invalid or damaged PDF: {path.name}") from error

    if not pages:
        raise InvalidPDFError(f"PDF has no readable pages: {path.name}")
    if not any(page["text"] for page in pages):
        raise NoExtractableTextError(
            f"No extractable text in {path.name}. "
            "It may be empty or a scanned document that needs OCR."
        )

    with path.open("rb") as file:
        document_id = hashlib.file_digest(file, "sha256").hexdigest()

    return {
        "document_id": document_id,
        "document_name": path.name,
        "pages": pages,
        "total_pages": len(pages),
    }
