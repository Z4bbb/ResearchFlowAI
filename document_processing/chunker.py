"""Split extracted PDF pages into overlapping, citable chunks."""

from typing import TypedDict

from document_processing.loader import ExtractedDocument


class Chunk(TypedDict):
    """A passage of text and the metadata needed to cite it."""

    document_name: str
    document_id: str
    page_number: int
    chunk_index: int
    text: str


def chunk_document(
    pages: ExtractedDocument,
    chunk_size: int = 1000,
    overlap: int = 200,
) -> list[Chunk]:
    """Split a document into overlapping chunks, one page at a time.

    Args:
        pages: The result of ``extract_pdf_text``.
        chunk_size: Maximum number of characters in a chunk.
        overlap: Characters shared by consecutive chunks of the same page.

    Returns:
        Chunks in reading order, indexed from 0 across the whole document.
        The list is empty if no page contains text.

    Raises:
        ValueError: ``chunk_size`` is not positive, ``overlap`` is
            negative or not smaller than ``chunk_size``, or ``document_id``
            is missing, blank or not a string.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0.")
    if not 0 <= overlap < chunk_size:
        raise ValueError("overlap must be at least 0 and less than chunk_size.")

    document_id = pages.get("document_id")
    if not isinstance(document_id, str) or not document_id.strip():
        raise ValueError(
            "document_id is missing or empty. "
            "Pass the result of extract_pdf_text."
        )

    chunks: list[Chunk] = []

    for page in pages["pages"]:
        for text in _split_text(page["text"], chunk_size, overlap):
            chunks.append(
                {
                    "document_name": pages["document_name"],
                    "document_id": document_id,
                    "page_number": page["page_number"],
                    "chunk_index": len(chunks),
                    "text": text,
                }
            )

    return chunks


def _split_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Cut text into windows of ``chunk_size`` that share ``overlap``."""
    pieces: list[str] = []
    step = chunk_size - overlap
    start = 0

    while start < len(text):
        piece = text[start : start + chunk_size]
        if piece.strip():
            pieces.append(piece)
        # Stop here, or the next window would only repeat the overlap.
        if start + chunk_size >= len(text):
            break
        start += step

    return pieces
