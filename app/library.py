"""Add uploaded PDFs to the library and list what is indexed.

This holds the interface's logic and does not import Streamlit. It reuses the
existing extraction, chunking, embedding and storage functions. Nothing here
calls DeepSeek or any other external API, and nothing is deleted or replaced.
"""

import hashlib
import re
import tempfile
from pathlib import Path
from typing import TypedDict

import pymupdf

from database.vector_store import (
    DEFAULT_DB_PATH,
    add_documents,
    get_document_chunks,
    list_documents,
)
from document_processing.chunker import chunk_document
from document_processing.embedder import embed_chunks
from document_processing.loader import extract_pdf_text

UPLOADS_DIR = Path(__file__).resolve().parent.parent / "uploads"
MAX_UPLOAD_BYTES = 20 * 1024 * 1024
MAX_NAME_LENGTH = 100  # Keeps the full path within Windows' usual limit.
RESERVED_NAMES = frozenset(
    ["CON", "PRN", "AUX", "NUL"]
    + [f"{port}{number}" for port in ("COM", "LPT") for number in range(1, 10)]
)


class IndexResult(TypedDict):
    """What happened to one upload."""

    status: str  # "indexed" or "duplicate".
    document_id: str
    document_name: str  # For a duplicate, the name already in the library.
    total_pages: int | None  # None for a duplicate.
    chunk_count: int
    pages_without_text: list[int]


class LibraryEntry(TypedDict):
    """One indexed document."""

    document_name: str
    document_id: str
    total_pages: int | None  # Known only if the PDF was uploaded here.
    pages_with_text: int
    chunk_count: int


def safe_filename(name: str) -> str:
    """Turn an uploaded filename into one that is safe to create.

    Folders are dropped, so the name can never point somewhere else.
    """
    base = re.split(r"[\\/]", name)[-1]
    base = re.sub(r'[<>:"|?*\x00-\x1f\x7f]', "_", base)
    stem = base[:-4] if base.lower().endswith(".pdf") else base
    stem = stem.strip(" .")[:MAX_NAME_LENGTH].rstrip(" .") or "document"
    if stem.split(".")[0].upper() in RESERVED_NAMES:
        stem = f"_{stem}"
    return f"{stem}.pdf"


def index_upload(
    name: str,
    data: bytes,
    db_path: str | Path = DEFAULT_DB_PATH,
    uploads_dir: str | Path = UPLOADS_DIR,
) -> IndexResult:
    """Validate, save and index one uploaded PDF.

    The PDF is saved as ``uploads/<document ID>/<name>``, only after its text
    has been read successfully. A document already in the library is left
    exactly as it is.

    Args:
        name: The filename the user's browser sent. It is not trusted.
        data: The file's bytes.
        db_path: Folder that holds the database.
        uploads_dir: Folder that holds uploaded PDFs.

    Raises:
        ValueError: The upload is empty, too large, not a usable PDF or has no
            extractable text.
        OSError: The file could not be saved.
        RuntimeError: The embedding model or database could not be used.
    """
    if not name.lower().endswith(".pdf"):
        raise ValueError("Only .pdf files are accepted.")
    if not data:
        raise ValueError("The file is empty.")
    if len(data) > MAX_UPLOAD_BYTES:
        limit = MAX_UPLOAD_BYTES // (1024 * 1024)
        raise ValueError(f"The file is larger than the {limit} MB limit.")
    # A PDF's header must appear near its start.
    if b"%PDF-" not in data[:1024]:
        raise ValueError("The file is not a PDF, whatever its name says.")

    # The same rule the loader uses for document IDs.
    document_id = hashlib.sha256(data).hexdigest()
    for stored in list_documents(db_path=db_path):
        if stored["document_id"] == document_id:
            return {
                "status": "duplicate",
                "document_id": document_id,
                "document_name": stored["document_name"],
                "total_pages": None,
                "chunk_count": stored["chunk_count"],
                "pages_without_text": [],
            }

    # Checked in memory first: on Windows, PyMuPDF can keep a damaged file
    # open, which would stop the temporary copy from being removed.
    try:
        with pymupdf.open(stream=data, filetype="pdf"):
            pass
    except pymupdf.FileDataError as error:
        raise ValueError("Invalid or damaged PDF.") from error

    filename = safe_filename(name)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        candidate = Path(folder) / filename
        candidate.write_bytes(data)
        document = extract_pdf_text(candidate)

    chunks = chunk_document(document)
    if not chunks:
        raise ValueError("No text could be taken from the PDF.")
    embedded = embed_chunks(chunks)

    # Saved before indexing, so an indexed upload always has its file.
    _save_new(Path(uploads_dir) / document_id / filename, data)
    add_documents(embedded, db_path=db_path)

    return {
        "status": "indexed",
        "document_id": document_id,
        "document_name": filename,
        "total_pages": document["total_pages"],
        "chunk_count": len(chunks),
        "pages_without_text": [
            page["page_number"]
            for page in document["pages"]
            if not page["text"]
        ],
    }


def library_entries(
    db_path: str | Path = DEFAULT_DB_PATH,
    uploads_dir: str | Path = UPLOADS_DIR,
) -> list[LibraryEntry]:
    """Describe every indexed document. Only reads."""
    entries: list[LibraryEntry] = []
    for document in list_documents(db_path=db_path):
        chunks = get_document_chunks(document["document_id"], db_path=db_path)
        entries.append(
            {
                "document_name": document["document_name"],
                "document_id": document["document_id"],
                "total_pages": _stored_page_count(
                    Path(uploads_dir) / document["document_id"]
                ),
                "pages_with_text": len({c["page_number"] for c in chunks}),
                "chunk_count": document["chunk_count"],
            }
        )
    return entries


def _save_new(path: Path, data: bytes) -> None:
    """Create the file without ever overwriting one."""
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("xb") as file:
            file.write(data)
    except FileExistsError:
        # Left by an earlier attempt that failed while indexing.
        if path.read_bytes() != data:
            raise OSError(
                f"A different or incomplete file already exists at {path}. "
                "It was not overwritten."
            ) from None


def _stored_page_count(folder: Path) -> int | None:
    """Page count of the uploaded PDF, if there is a readable one."""
    for path in sorted(folder.glob("*.pdf")):
        try:
            with pymupdf.open(path) as pdf:
                return pdf.page_count
        except (OSError, RuntimeError, pymupdf.FileDataError):
            return None  # Shown as unknown; the index is unaffected.
    return None
