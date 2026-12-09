"""Run one PDF through the whole pipeline and try a search.

Usage (from the project root):
    .\\.venv\\Scripts\\python.exe scripts\\test_pipeline.py "C:\\path\\to\\paper.pdf"

This is a manual check, not a pytest test. It uses the real embedding model
and the real database in chroma_db/.
"""

import argparse
import sys
from pathlib import Path

# Let Python find the project packages when this file is run directly.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from database.vector_store import add_documents, search_documents
from document_processing.chunker import chunk_document
from document_processing.embedder import count_tokens, embed_chunks
from document_processing.loader import (
    InvalidPDFError,
    NoExtractableTextError,
    extract_pdf_text,
)

PREVIEW_LENGTH = 300


def ingest(pdf_path: Path) -> bool:
    """Load, chunk, embed and store a PDF, printing a summary.

    Returns False if there was nothing to store.
    """
    print("Loading PDF...")
    document = extract_pdf_text(pdf_path)
    print(f"  Document name:   {document['document_name']}")
    print(f"  Document ID:     {document['document_id']}")
    print(f"  Pages:           {document['total_pages']}")
    empty_pages = [p["page_number"] for p in document["pages"] if not p["text"]]
    if empty_pages:
        print(f"  Pages without text: {empty_pages}")

    chunks = chunk_document(document)
    print(f"  Chunks:          {len(chunks)}")
    if not chunks:
        print("No text to store.")
        return False

    print("Counting tokens (the first run downloads the model)...")
    reports = count_tokens(chunks)
    largest = max(report["token_count"] for report in reports)
    truncated = sum(report["is_truncated"] for report in reports)
    print(f"  Token limit:     {reports[0]['max_tokens']}")
    print(f"  Largest chunk:   {largest} tokens")
    print(f"  Truncated:       {truncated} of {len(reports)} chunks")

    print("Generating embeddings...")
    embedded = embed_chunks(chunks)
    print(f"  Dimensions:      {len(embedded[0]['embedding'])}")

    print("Storing in ChromaDB...")
    print(f"  Chunks saved:    {add_documents(embedded)}")
    return True


def search() -> None:
    """Ask for one query and print the closest stored passages."""
    query = input("\nSearch query: ").strip()
    if not query:
        print("No query entered, so no search was run.")
        return

    results = search_documents(query)
    if not results:
        print("No results.")
    for rank, result in enumerate(results, start=1):
        # Collapse line breaks so each preview is easy to read.
        text = " ".join(result["text"].split())
        preview = text[:PREVIEW_LENGTH]
        if len(text) > PREVIEW_LENGTH:
            preview += "..."
        print(
            f"\n{rank}. {result['document_name']}, "
            f"page {result['page_number']} "
            f"(chunk {result['chunk_index']}, "
            f"distance {result['distance']:.4f})"
        )
        print(f"   {preview}")


def main() -> int:
    """Run the pipeline. Returns 0 on success and 1 on a handled problem."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("pdf_path", type=Path, help="path to a PDF file")
    args = parser.parse_args()

    # PDF text can hold characters the terminal cannot show.
    sys.stdout.reconfigure(errors="replace")

    try:
        if not ingest(args.pdf_path):
            return 1
        search()
    except (
        FileNotFoundError,
        PermissionError,
        InvalidPDFError,
        NoExtractableTextError,
        RuntimeError,
    ) as error:
        print(f"Error: {error}")
        return 1
    except (KeyboardInterrupt, EOFError):
        print("\nCancelled.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
