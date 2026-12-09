"""Display logic for the Library page. Does not import Streamlit.

It turns what ``app.library`` returns into text and table rows, and runs one
upload without letting an expected error escape. Nothing here is invented:
every value shown comes from the stored index or the upload itself.
"""

from typing import TypedDict

from app import library
from app.messages import user_message
from app.library import IndexResult, LibraryEntry

MAX_MB = library.MAX_UPLOAD_BYTES // (1024 * 1024)
FILTER_THRESHOLD = 8  # Show a name filter once the library is this large.


class Outcome(TypedDict):
    """The result of one indexing attempt, ready to display."""

    kind: str  # "indexed", "duplicate" or "error".
    message: str  # Set for "error".
    result: IndexResult | None  # Set for "indexed" and "duplicate".


def format_size(size: int) -> str:
    """A file size people can read, such as ``1.4 MB``."""
    if size < 1024:
        return f"{size} B"
    if size < 1024 * 1024:
        return f"{size / 1024:.0f} KB"
    return f"{size / (1024 * 1024):.1f} MB"


def selection_problem(name: str, size: int) -> str | None:
    """Why a chosen file cannot be indexed, or None if it can.

    A quick check before indexing. ``index_upload`` repeats and extends it.
    """
    if not name.lower().endswith(".pdf"):
        return "Only .pdf files are accepted."
    if size == 0:
        return "The file is empty."
    if size > library.MAX_UPLOAD_BYTES:
        return (
            f"This file is {format_size(size)}, which is over the "
            f"{MAX_MB} MB limit."
        )
    return None


def submit(name: str, data: bytes) -> Outcome:
    """Index one upload. Expected failures become an ``error`` outcome."""
    try:
        result = library.index_upload(name, data)
    except (ValueError, OSError, RuntimeError) as error:
        return {"kind": "error", "message": user_message(str(error)), "result": None}
    kind = "duplicate" if result["status"] == "duplicate" else "indexed"
    return {"kind": kind, "message": "", "result": result}


def status_label(entry: LibraryEntry) -> str:
    """Words, not just colour: indexed, or indexed with missing text."""
    pages = entry["total_pages"]
    if pages and entry["pages_with_text"] < pages:
        return "Indexed (some pages have no text)"
    return "Indexed"


def table_rows(entries: list[LibraryEntry], query: str = "") -> list[dict]:
    """Rows for the table, sorted by name and optionally filtered by name."""
    needle = query.strip().lower()
    chosen = [
        e for e in entries if needle in e["document_name"].lower()
    ]
    chosen.sort(key=lambda e: e["document_name"].lower())
    return [
        {
            "Name": e["document_name"],
            "Status": status_label(e),
            "Pages": str(e["total_pages"]) if e["total_pages"] else "Unknown",
            "Pages with text": e["pages_with_text"],
            "Chunks": e["chunk_count"],
            "ID": e["document_id"][:8],
        }
        for e in chosen
    ]


def totals(entries: list[LibraryEntry]) -> tuple[int, int]:
    """Number of papers and of searchable chunks."""
    return len(entries), sum(e["chunk_count"] for e in entries)
