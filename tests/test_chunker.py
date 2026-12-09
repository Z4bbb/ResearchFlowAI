"""Tests for document_processing.chunker."""

from pathlib import Path

import pymupdf
import pytest

from document_processing.chunker import chunk_document
from document_processing.loader import ExtractedDocument, extract_pdf_text

ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def make_document(*page_texts: str) -> ExtractedDocument:
    """Build loader-shaped data without needing a real PDF."""
    return {
        "document_id": "test-document-id",
        "document_name": "paper.pdf",
        "pages": [
            {"page_number": number, "text": text}
            for number, text in enumerate(page_texts, start=1)
        ],
        "total_pages": len(page_texts),
    }


def test_basic_chunking() -> None:
    chunks = chunk_document(make_document(ALPHABET), chunk_size=10, overlap=3)

    assert [chunk["text"] for chunk in chunks] == [
        "ABCDEFGHIJ",
        "HIJKLMNOPQ",
        "OPQRSTUVWX",
        "VWXYZ",
    ]
    assert all(chunk["document_name"] == "paper.pdf" for chunk in chunks)


def test_default_chunk_sizes_and_overlap() -> None:
    text = "".join(str(number % 10) for number in range(2500))

    chunks = chunk_document(make_document(text))

    assert [len(chunk["text"]) for chunk in chunks] == [1000, 1000, 900]
    for previous, current in zip(chunks, chunks[1:]):
        assert previous["text"][-200:] == current["text"][:200]


@pytest.mark.parametrize(
    ("length", "expected_sizes"),
    [(1, [1]), (9, [9]), (10, [10]), (11, [10, 4]), (17, [10, 10])],
)
def test_chunk_sizes_at_boundaries(
    length: int, expected_sizes: list[int]
) -> None:
    document = make_document(ALPHABET[:length])

    chunks = chunk_document(document, chunk_size=10, overlap=3)

    assert [len(chunk["text"]) for chunk in chunks] == expected_sizes


def test_zero_overlap() -> None:
    chunks = chunk_document(make_document(ALPHABET), chunk_size=10, overlap=0)

    assert "".join(chunk["text"] for chunk in chunks) == ALPHABET


def test_supplied_document_id_is_preserved_on_every_chunk() -> None:
    document = make_document(ALPHABET, ALPHABET)

    chunks = chunk_document(document, chunk_size=10, overlap=3)

    assert len(chunks) == 8
    assert {chunk["document_id"] for chunk in chunks} == {"test-document-id"}


def test_missing_document_id_is_rejected() -> None:
    document = make_document(ALPHABET)
    del document["document_id"]

    with pytest.raises(ValueError, match="document_id"):
        chunk_document(document)


@pytest.mark.parametrize("bad_id", [None, "", "   ", 123])
def test_unusable_document_id_is_rejected(bad_id: object) -> None:
    document = make_document()
    document["document_id"] = bad_id

    with pytest.raises(ValueError, match="document_id"):
        chunk_document(document)


def test_pages_are_preserved_and_never_combined() -> None:
    document = make_document("a" * 15, "b" * 5)

    chunks = chunk_document(document, chunk_size=10, overlap=3)

    assert [(chunk["page_number"], chunk["text"]) for chunk in chunks] == [
        (1, "a" * 10),
        (1, "a" * 8),
        (2, "b" * 5),
    ]


def test_indexes_increase_across_pages_and_skip_empty_pages() -> None:
    document = make_document("", ALPHABET, "   \n ", ALPHABET, "")

    chunks = chunk_document(document, chunk_size=10, overlap=3)

    assert [chunk["chunk_index"] for chunk in chunks] == list(range(8))
    assert [chunk["page_number"] for chunk in chunks] == [2] * 4 + [4] * 4


def test_whitespace_only_windows_are_skipped() -> None:
    document = make_document("start" + " " * 30 + "end")

    chunks = chunk_document(document, chunk_size=10, overlap=0)

    assert all(chunk["text"].strip() for chunk in chunks)
    assert [chunk["chunk_index"] for chunk in chunks] == [0, 1]


@pytest.mark.parametrize("page_texts", [(), ("",), ("", "  \n\t ")])
def test_document_without_text_gives_no_chunks(
    page_texts: tuple[str, ...],
) -> None:
    assert chunk_document(make_document(*page_texts)) == []


@pytest.mark.parametrize(
    ("chunk_size", "overlap"),
    [(0, 0), (-5, 0), (10, -1), (10, 10), (10, 11), (100, 200)],
)
def test_invalid_settings(chunk_size: int, overlap: int) -> None:
    with pytest.raises(ValueError):
        chunk_document(make_document(ALPHABET), chunk_size, overlap)


def test_works_with_real_loader_output(tmp_path: Path) -> None:
    path = tmp_path / "real.pdf"
    with pymupdf.open() as pdf:
        pdf.new_page().insert_text((72, 72), "First page")
        pdf.new_page()
        pdf.new_page().insert_text((72, 72), "Third page")
        pdf.save(path)

    document = extract_pdf_text(path)

    chunks = chunk_document(document)

    assert all(
        chunk["document_id"] == document["document_id"] for chunk in chunks
    )
    assert [
        (chunk["document_name"], chunk["page_number"], chunk["text"])
        for chunk in chunks
    ] == [("real.pdf", 1, "First page"), ("real.pdf", 3, "Third page")]
