"""Tests for document_processing.loader."""

import hashlib
from pathlib import Path

import pymupdf
import pytest

from document_processing.loader import (
    InvalidPDFError,
    NoExtractableTextError,
    extract_pdf_text,
)


def make_pdf(path: Path, page_texts: list[str]) -> Path:
    """Create a PDF with one page per string; empty strings give blank pages."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with pymupdf.open() as document:
        for text in page_texts:
            page = document.new_page()
            if text:
                page.insert_text((72, 72), text)
        document.save(path)
    return path


def test_extracts_multi_page_pdf(tmp_path: Path) -> None:
    pdf = make_pdf(tmp_path / "paper.pdf", ["First", "Second", "Third"])

    result = extract_pdf_text(pdf)

    assert result["document_name"] == "paper.pdf"
    assert result["total_pages"] == 3
    assert [page["text"] for page in result["pages"]] == [
        "First",
        "Second",
        "Third",
    ]


def test_page_numbers_start_at_one_and_keep_blank_pages(tmp_path: Path) -> None:
    pdf = make_pdf(tmp_path / "gaps.pdf", ["Intro", "", "Results"])

    pages = extract_pdf_text(pdf)["pages"]

    assert [page["page_number"] for page in pages] == [1, 2, 3]
    assert pages[1]["text"] == ""
    assert pages[2]["text"] == "Results"


def test_accepts_string_path(tmp_path: Path) -> None:
    pdf = make_pdf(tmp_path / "paper.pdf", ["Hello"])

    assert extract_pdf_text(str(pdf))["document_name"] == "paper.pdf"


def test_document_id_is_sha256_of_file_bytes(tmp_path: Path) -> None:
    pdf = make_pdf(tmp_path / "paper.pdf", ["Hello"])

    result = extract_pdf_text(pdf)

    assert result["document_id"] == hashlib.sha256(pdf.read_bytes()).hexdigest()


def test_same_file_gives_same_id_across_loads(tmp_path: Path) -> None:
    pdf = make_pdf(tmp_path / "paper.pdf", ["Hello"])

    ids = {extract_pdf_text(pdf)["document_id"] for _ in range(3)}

    assert len(ids) == 1


def test_identical_content_gives_same_id_despite_filename(
    tmp_path: Path,
) -> None:
    original = make_pdf(tmp_path / "original.pdf", ["Hello"])
    renamed = tmp_path / "renamed copy.pdf"
    renamed.write_bytes(original.read_bytes())

    first = extract_pdf_text(original)
    second = extract_pdf_text(renamed)

    assert first["document_id"] == second["document_id"]
    assert first["document_name"] == "original.pdf"
    assert second["document_name"] == "renamed copy.pdf"


def test_different_content_gives_different_ids(tmp_path: Path) -> None:
    first = make_pdf(tmp_path / "first" / "paper.pdf", ["Result: 5"])
    second = make_pdf(tmp_path / "second" / "paper.pdf", ["Result: 6"])

    assert (
        extract_pdf_text(first)["document_id"]
        != extract_pdf_text(second)["document_id"]
    )


def test_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        extract_pdf_text(tmp_path / "missing.pdf")


@pytest.mark.parametrize(
    ("filename", "content"),
    [
        ("corrupt.pdf", b"this is not a real PDF"),
        ("zero_bytes.pdf", b""),
        ("truncated.pdf", b"%PDF-1.7\n"),
        ("notes.txt", b"plain text, which PyMuPDF can also open"),
    ],
)
def test_invalid_file(tmp_path: Path, filename: str, content: bytes) -> None:
    path = tmp_path / filename
    path.write_bytes(content)

    with pytest.raises(InvalidPDFError):
        extract_pdf_text(path)


def test_password_protected_pdf(tmp_path: Path) -> None:
    path = tmp_path / "locked.pdf"
    with pymupdf.open() as document:
        document.new_page().insert_text((72, 72), "Secret")
        document.save(
            path,
            encryption=pymupdf.PDF_ENCRYPT_AES_256,
            owner_pw="test-owner",
            user_pw="test-user",
        )

    with pytest.raises(InvalidPDFError, match="password"):
        extract_pdf_text(path)


def test_blank_pdf(tmp_path: Path) -> None:
    pdf = make_pdf(tmp_path / "blank.pdf", ["", ""])

    with pytest.raises(NoExtractableTextError):
        extract_pdf_text(pdf)


def test_scanned_pdf_with_only_an_image(tmp_path: Path) -> None:
    path = tmp_path / "scan.pdf"
    image = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 50, 50), False)
    image.clear_with(128)
    with pymupdf.open() as document:
        page = document.new_page()
        page.insert_image(page.rect, pixmap=image)
        document.save(path)

    with pytest.raises(NoExtractableTextError):
        extract_pdf_text(path)
