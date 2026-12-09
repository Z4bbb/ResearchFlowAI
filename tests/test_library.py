"""Tests for app.library and the page, using temporary folders.

The embedding model is replaced by a fake. Streamlit is replaced by a stand-in,
so these do not show how the real page looks or behaves.
"""

import hashlib
import importlib
import sys
from contextlib import nullcontext
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pymupdf
import pytest

from app import library
from database.vector_store import list_documents


def make_pdf(*pages: str) -> bytes:
    with pymupdf.open() as pdf:
        for text in pages:
            page = pdf.new_page()
            if text:
                page.insert_text((72, 72), text)
        return pdf.tobytes()


@pytest.fixture(scope="module")
def db(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Shared, to limit open file handles. Each test uses its own text."""
    return tmp_path_factory.mktemp("library") / "chroma"


@pytest.fixture(autouse=True)
def fake_embeddings(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    calls: list[int] = []

    def embed(chunks: list[dict]) -> list[dict]:
        calls.append(len(chunks))
        return [{**c, "embedding": [1.0, 0.0, 0.0]} for c in chunks]

    monkeypatch.setattr(library, "embed_chunks", embed)
    return calls


@pytest.fixture
def uploads(tmp_path: Path) -> Path:
    return tmp_path / "uploads"


def stored_files(folder: Path) -> list[Path]:
    return [p for p in folder.rglob("*") if p.is_file()]


def entry(db: Path, uploads: Path, document_id: str) -> dict:
    [found] = [
        e for e in library.library_entries(db, uploads)
        if e["document_id"] == document_id
    ]
    return found


def test_upload_is_saved_indexed_and_listed(db: Path, uploads: Path) -> None:
    data = make_pdf("First page text.", "", "Third page text.")

    result = library.index_upload("My Paper.pdf", data, db, uploads)

    document_id = hashlib.sha256(data).hexdigest()
    assert result["status"] == "indexed"
    assert result["document_id"] == document_id
    assert result["total_pages"] == 3 and result["pages_without_text"] == [2]
    [saved] = stored_files(uploads)
    assert saved == uploads / document_id / "My Paper.pdf"
    assert saved.read_bytes() == data
    assert entry(db, uploads, document_id) == {
        "document_name": "My Paper.pdf",
        "document_id": document_id,
        "total_pages": 3,
        "pages_with_text": 2,
        "chunk_count": 2,
    }


def test_duplicate_changes_nothing(
    db: Path, uploads: Path, fake_embeddings: list[int]
) -> None:
    data = make_pdf("Duplicate me.")
    library.index_upload("original.pdf", data, db, uploads)

    again = library.index_upload("renamed.pdf", data, db, uploads)

    assert again["status"] == "duplicate"
    assert again["document_name"] == "original.pdf"
    assert len(fake_embeddings) == 1
    assert [p.name for p in stored_files(uploads)] == ["original.pdf"]


def test_same_name_with_other_content_does_not_overwrite(
    db: Path, uploads: Path
) -> None:
    first, second = make_pdf("Version one."), make_pdf("Version two.")

    library.index_upload("same.pdf", first, db, uploads)
    library.index_upload("same.pdf", second, db, uploads)

    assert sorted(p.read_bytes() for p in stored_files(uploads)) == sorted(
        [first, second]
    )


@pytest.mark.parametrize(
    ("name", "data", "message"),
    [
        ("notes.txt", b"%PDF-1.7", "Only .pdf"),
        ("empty.pdf", b"", "empty"),
        ("fake.pdf", b"just some text", "not a PDF"),
        ("broken.pdf", b"%PDF-1.7\nbroken", "damaged|no readable pages"),
        ("blank.pdf", make_pdf(""), "No extractable text"),
    ],
)
def test_bad_upload_saves_and_indexes_nothing(
    db: Path, uploads: Path, name: str, data: bytes, message: str
) -> None:
    before = list_documents(db_path=db)

    with pytest.raises(ValueError, match=message):
        library.index_upload(name, data, db, uploads)

    assert not uploads.exists()
    assert list_documents(db_path=db) == before


def test_too_large_upload(
    db: Path, uploads: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(library, "MAX_UPLOAD_BYTES", 10)

    with pytest.raises(ValueError, match="larger"):
        library.index_upload("big.pdf", make_pdf("x"), db, uploads)


def test_failed_indexing_can_be_retried(
    db: Path, uploads: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = make_pdf("Retry me.")
    real_add = library.add_documents

    def fail(*args: object, **kwargs: object) -> None:
        raise RuntimeError("database unavailable")

    monkeypatch.setattr(library, "add_documents", fail)
    with pytest.raises(RuntimeError):
        library.index_upload("retry.pdf", data, db, uploads)
    monkeypatch.setattr(library, "add_documents", real_add)

    assert library.index_upload("retry.pdf", data, db, uploads)["status"] == (
        "indexed"
    )
    assert len(stored_files(uploads)) == 1


def test_existing_different_file_is_not_overwritten(
    db: Path, uploads: Path
) -> None:
    data = make_pdf("Clash.")
    path = uploads / hashlib.sha256(data).hexdigest() / "clash.pdf"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"something else")

    with pytest.raises(OSError, match="not overwritten"):
        library.index_upload("clash.pdf", data, db, uploads)

    assert path.read_bytes() == b"something else"


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("paper.PDF", "paper.pdf"),
        ("../../evil.pdf", "evil.pdf"),
        ("C:\\Windows\\evil.pdf", "evil.pdf"),
        ('a<b>:"c|?*.pdf', "a_b___c___.pdf"),
        ("..pdf", "document.pdf"),
        ("CON.pdf", "_CON.pdf"),
        ("x" * 300 + ".pdf", "x" * library.MAX_NAME_LENGTH + ".pdf"),
    ],
)
def test_safe_filename(name: str, expected: str) -> None:
    assert library.safe_filename(name) == expected


def test_page_count_unknown_without_an_uploaded_file(
    db: Path, uploads: Path, tmp_path: Path
) -> None:
    data = make_pdf("Indexed elsewhere.")
    result = library.index_upload("else.pdf", data, db, tmp_path / "other")

    assert entry(db, uploads, result["document_id"])["total_pages"] is None


def test_page_lists_documents_and_reports_outcomes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    shown: list[tuple[str, object]] = []

    class Upload:
        name = "a_[x](http).pdf"

        def getvalue(self) -> bytes:
            return b""

    fake = ModuleType("streamlit")
    for call in ("set_page_config", "title", "caption", "subheader", "write",
                 "success", "info", "warning", "error", "dataframe", "markdown"):
        setattr(fake, call, lambda *a, _c=call, **k: shown.append((_c, a[:1])))
    fake.file_uploader = lambda *a, **k: Upload()
    fake.button = lambda *a, **k: True
    fake.spinner = lambda *a, **k: nullcontext()
    fake.container = lambda *a, **k: nullcontext()
    fake.column_config = SimpleNamespace(TextColumn=lambda **k: None)
    monkeypatch.setitem(sys.modules, "streamlit", fake)
    monkeypatch.delitem(sys.modules, "app.main", raising=False)
    monkeypatch.delitem(sys.modules, "app.ui", raising=False)
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.delitem(sys.modules, "app.pages.Library", raising=False)
    page = importlib.import_module("app.pages.Library")
    row = {"document_name": "d.pdf", "document_id": "id",
           "total_pages": None, "pages_with_text": 1, "chunk_count": 2}
    monkeypatch.setattr(page, "library_entries", lambda: [row])

    def refuse(name: str, data: bytes) -> None:
        raise ValueError("The file is empty.")

    monkeypatch.setattr(page, "index_upload", refuse)
    page.main()
    calls = dict(shown)

    assert calls["title"] == ("Library",)
    assert "empty" in calls["error"][0] and "success" not in calls
    assert calls["dataframe"][0][0]["Pages"] == "unknown"
    assert page.plain("[x](y)") == r"\[x\]\(y\)"
    sys.modules.pop("app.pages.Library", None)
    sys.modules.pop("app.main", None)
    sys.modules.pop("app.ui", None)  # Bound to the fake streamlit.
