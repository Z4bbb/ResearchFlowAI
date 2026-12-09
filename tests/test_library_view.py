"""Tests for the Library page logic and rendering.

Embeddings are faked and every folder is temporary, so the real library,
uploads and ChromaDB are never opened. Streamlit's AppTest renders the page;
it cannot operate the file chooser, so uploads are tested through
``library_view.submit``.
"""

from pathlib import Path

import pymupdf
import pytest
from streamlit.testing.v1 import AppTest

from app import library, library_view, questions, research

APP = Path(__file__).resolve().parents[1] / "app"


def make_pdf(*pages: str) -> bytes:
    with pymupdf.open() as pdf:
        for text in pages:
            page = pdf.new_page()
            if text:
                page.insert_text((72, 72), text)
        return pdf.tobytes()


def entry(name: str, pages: int | None = 3, with_text: int = 3) -> dict:
    return {
        "document_name": name,
        "document_id": f"{name.encode().hex():0<64}"[:64],
        "total_pages": pages,
        "pages_with_text": with_text,
        "chunk_count": 5,
    }


@pytest.fixture
def isolated(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> tuple[Path, Path]:
    """Fake embeddings, and temporary storage for index_upload."""
    db, uploads = tmp_path / "chroma", tmp_path / "uploads"
    monkeypatch.setattr(
        library, "embed_chunks",
        lambda chunks: [{**c, "embedding": [1.0, 0.0, 0.0]} for c in chunks],
    )
    original = library.index_upload
    monkeypatch.setattr(
        library, "index_upload",
        lambda name, data: original(name, data, db, uploads),
    )
    return db, uploads


# ---- Pure helpers --------------------------------------------------------

@pytest.mark.parametrize(
    ("size", "text"),
    [(0, "0 B"), (900, "900 B"), (2048, "2 KB"), (3 * 1024 * 1024, "3.0 MB")],
)
def test_format_size(size: int, text: str) -> None:
    assert library_view.format_size(size) == text


def test_selection_problem_cases() -> None:
    limit = library.MAX_UPLOAD_BYTES
    assert library_view.selection_problem("a.pdf", 10) is None
    assert "Only .pdf" in library_view.selection_problem("a.txt", 10)
    assert "empty" in library_view.selection_problem("a.pdf", 0)
    assert "20 MB limit" in library_view.selection_problem("a.pdf", limit + 1)
    assert library_view.selection_problem("a.pdf", limit) is None


def test_table_rows_use_only_stored_facts() -> None:
    rows = library_view.table_rows(
        [entry("b.pdf", None, 2), entry("A.pdf", 4, 3), entry("c.pdf", 3, 3)]
    )

    assert [r["Name"] for r in rows] == ["A.pdf", "b.pdf", "c.pdf"]
    assert rows[0]["Status"] == "Indexed (some pages have no text)"
    assert rows[1]["Pages"] == "Unknown"
    assert rows[1]["Status"] == "Indexed"  # Page count unknown: no claim.
    assert len(rows[0]["ID"]) == 8


def test_table_rows_filter_and_empty() -> None:
    entries = [entry("Alpha.pdf"), entry("beta.pdf")]

    assert [r["Name"] for r in library_view.table_rows(entries, " ALP ")] == [
        "Alpha.pdf"
    ]
    assert library_view.table_rows(entries, "zzz") == []
    assert library_view.table_rows([]) == []
    assert library_view.totals(entries) == (2, 10)
    assert library_view.totals([]) == (0, 0)


# ---- Uploading through submit (temporary storage) ----------------------

def test_submit_indexes_then_reports_duplicate(
    isolated: tuple[Path, Path],
) -> None:
    data = make_pdf("Street vendors and urban policy.")

    first = library_view.submit("paper.pdf", data)
    second = library_view.submit("renamed.pdf", data)

    assert first["kind"] == "indexed" and first["result"]["chunk_count"] >= 1
    assert second["kind"] == "duplicate"
    assert second["result"]["document_name"] == "paper.pdf"
    assert len(list(isolated[1].rglob("*.pdf"))) == 1  # Nothing duplicated.


@pytest.mark.parametrize(
    ("name", "data", "expected"),
    [
        ("a.txt", b"hello", "Only .pdf"),
        ("a.pdf", b"", "empty"),
        ("a.pdf", b"not a pdf at all", "not a PDF"),
        ("a.pdf", b"%PDF-1.4 broken", "damaged"),
        ("blank.pdf", make_pdf(""), "No extractable text"),
    ],
)
def test_submit_reports_invalid_files_as_errors(
    isolated: tuple[Path, Path], name: str, data: bytes, expected: str
) -> None:
    outcome = library_view.submit(name, data)

    assert outcome["kind"] == "error" and outcome["result"] is None
    assert expected in outcome["message"]
    assert not list(isolated[1].rglob("*.pdf"))


def test_submit_turns_storage_and_model_failures_into_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for error in (OSError("disk full"), RuntimeError("model missing")):
        def fail(name: str, data: bytes, _e: Exception = error) -> None:
            raise _e

        monkeypatch.setattr(library, "index_upload", fail)
        outcome = library_view.submit("a.pdf", b"x")
        assert outcome["kind"] == "error" and str(error) in outcome["message"]


# ---- Page rendering -------------------------------------------------------

def run_page(
    monkeypatch: pytest.MonkeyPatch,
    entries: list[dict],
    state: dict | None = None,
) -> AppTest:
    monkeypatch.setattr(library, "library_entries", lambda *a, **k: entries)
    monkeypatch.setattr(questions, "list_documents", lambda *a, **k: [])
    monkeypatch.setattr(research, "saved_analyses", lambda *a, **k: ([], 0))
    app = AppTest.from_file(str(APP / "main.py"), default_timeout=30)
    for key, value in (state or {}).items():
        app.session_state[key] = value
    app.run()
    assert not app.exception
    return app


def test_empty_library_shows_guidance_and_disabled_button(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = run_page(monkeypatch, [])

    assert any("Your library is empty" in m.value for m in app.markdown)
    assert not app.dataframe and not app.metric
    assert app.button[0].disabled  # Nothing chosen yet.


def test_single_document_shows_table_and_totals(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = run_page(monkeypatch, [entry("only.pdf", None, 2)])

    [frame] = app.dataframe
    assert list(frame.value["Name"]) == ["only.pdf"]
    assert list(frame.value["Pages"]) == ["Unknown"]
    assert [(m.label, m.value) for m in app.metric] == [
        ("Papers", "1"), ("Searchable chunks", "5"),
    ]
    assert not app.text_input  # No filter for a small library.


def test_many_documents_get_a_filter(monkeypatch: pytest.MonkeyPatch) -> None:
    entries = [entry(f"paper{n}.pdf") for n in range(10)]
    app = run_page(monkeypatch, entries)

    assert app.text_input[0].label == "Filter by name"
    app.text_input[0].set_value("paper7").run()
    assert list(app.dataframe[0].value["Name"]) == ["paper7.pdf"]
    app.text_input[0].set_value("nothing").run()
    assert any("No paper matches" in i.value for i in app.info)


def test_unreadable_library_is_an_error_not_a_crash(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def broken(*a: object, **k: object) -> None:
        raise RuntimeError("store locked")

    monkeypatch.setattr(library, "library_entries", broken)
    monkeypatch.setattr(questions, "list_documents", lambda *a, **k: [])
    app = AppTest.from_file(str(APP / "main.py"), default_timeout=30).run()

    assert not app.exception
    assert any("could not be read" in e.value for e in app.error)


def test_success_feedback_escapes_names_and_warns_about_blank_pages(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    outcome = {
        "kind": "indexed", "message": "",
        "result": {
            "status": "indexed", "document_id": "x", "document_name": "[a](b).pdf",
            "total_pages": 4, "chunk_count": 7, "pages_without_text": [2, 3],
        },
    }
    app = run_page(monkeypatch, [], {"lib_result": outcome})

    [success] = app.success
    assert "4 pages, 7 chunks" in success.value
    assert r"\[a\]\(b\)" in success.value  # Markdown in the name is neutral.
    assert "2, 3" in app.warning[0].value


def test_duplicate_feedback_says_nothing_changed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    outcome = {
        "kind": "duplicate", "message": "",
        "result": {
            "status": "duplicate", "document_id": "x", "document_name": "p.pdf",
            "total_pages": None, "chunk_count": 3, "pages_without_text": [],
        },
    }
    app = run_page(monkeypatch, [], {"lib_result": outcome})

    assert "nothing was changed" in app.info[0].value and not app.success
