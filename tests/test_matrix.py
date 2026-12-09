"""Tests for the Literature Review Matrix. No database or real API.

Stored passages are held in memory and the cache is in a temporary folder.
"""

import csv
import io
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from streamlit.testing.v1 import AppTest

from agent import rag, synthesis, verification
from app import matrix, questions

PAGE = str(
    Path(__file__).parent.parent
    / "app" / "pages" / "Literature_Review_Matrix.py"
)
A, B = "a" * 64, "b" * 64
SECTIONS = {
    "objective": "Study fees, rents [1].",
    "methodology": 'A "mixed" survey\nin two stages [1][2].',
    "population_or_sample": "50 teachers [2].",
    "key_findings": "Fees rose [1-2].",
    "stated_limitations": synthesis.NOT_STATED,
    "stated_future_research": synthesis.NOT_STATED,
    "authors_recommendations": "=HYPERLINK(1) is recommended [2].",
}


def chunk(document_id: str, index: int, text: str) -> dict:
    return {"document_id": document_id, "document_name": f"{document_id[0]}.pdf",
            "page_number": index + 3, "chunk_index": index, "text": text}


@pytest.fixture(autouse=True)
def store(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> SimpleNamespace:
    """In-memory passages, a temporary cache and a recording fake model."""

    def forbidden(*args: object, **kwargs: object) -> None:
        pytest.fail("A real client must not be created.")

    state = SimpleNamespace(
        chunks={
            i: [chunk(i, 0, "First passage."), chunk(i, 1, "Second one.")]
            for i in (A, B)
        },
        requests=[],
        fail=set(),
    )

    def create(**request: object) -> SimpleNamespace:
        state.requests.append(request)
        content = request["messages"][1]["content"]
        if any(f'"{i[0]}.pdf"' in content for i in state.fail):
            reply = "not json"
        else:
            reply = json.dumps(SECTIONS)
        message = SimpleNamespace(content=reply)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=message, finish_reason="stop")]
        )

    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )

    def chunks(document_id: str, db_path: object = None) -> list:
        return state.chunks.get(document_id, [])

    def documents(db_path: object = None) -> list:
        return [
            {"document_id": i, "document_name": c[0]["document_name"],
             "chunk_count": len(c)}
            for i, c in state.chunks.items()
        ]

    for module in (matrix, synthesis, verification):
        monkeypatch.setattr(module, "get_document_chunks", chunks)
    monkeypatch.setattr(questions, "list_documents", documents)
    monkeypatch.setattr(matrix, "load_dotenv", lambda path: False)
    monkeypatch.setattr(synthesis, "load_dotenv", lambda path: False)
    monkeypatch.setattr(synthesis, "_create_client", lambda: client)
    monkeypatch.setattr(rag, "OpenAI", forbidden)
    monkeypatch.setattr(matrix, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.delenv("DEEPSEEK_MODEL", raising=False)
    state.cache = tmp_path / "cache"
    return state


def cache_files(store: SimpleNamespace) -> list[Path]:
    return sorted(store.cache.rglob("*.json"))


def test_row_maps_each_section_to_its_column(store) -> None:
    summary = matrix.summarize_selected(A)["summary"]

    row = matrix.matrix_row(summary)

    assert list(row) == [
        "Document", "Research objective", "Methodology",
        "Population or sample", "Key findings", "Stated limitations",
        "Stated future research", "Recommendations",
    ]
    assert row["Document"] == "a.pdf"
    for key, heading in matrix.COLUMNS.items():
        assert row[heading] == SECTIONS[key]


def test_sources_keep_their_metadata(store) -> None:
    summary = matrix.summarize_selected(A)["summary"]

    first, second = matrix.cited_sources(summary)

    assert first == {
        "Reference": 1, "File": "a.pdf", "Page": 3, "Chunk index": 0,
        "Cited in": "Research objective, Methodology, Key findings",
    }
    assert (second["Page"], second["Chunk index"]) == (4, 1)
    assert "Recommendations" in second["Cited in"]
    assert matrix.citation_warnings(summary) == []


def test_summary_is_reused(store) -> None:
    first = matrix.summarize_selected(A)
    [saved] = cache_files(store)
    before = saved.read_bytes()

    again = matrix.summarize_selected(A)

    assert (first["from_cache"], again["from_cache"]) == (False, True)
    assert again["summary"] == first["summary"]
    assert len(store.requests) == 1 and saved.read_bytes() == before
    assert saved.parent.name == A


def test_another_document_id_is_not_given_the_summary(store) -> None:
    matrix.summarize_selected(A)
    changed = "c" * 64  # A changed PDF gets a new ID.
    store.chunks[changed] = [
        c | {"document_id": changed} for c in store.chunks[A]
    ]

    assert matrix.cached_summary(changed) is None


@pytest.mark.parametrize("change", ["text", "model", "prompt"])
def test_changes_invalidate_without_overwriting(
    store, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    matrix.summarize_selected(A)
    [old] = cache_files(store)
    before = old.read_bytes()
    if change == "text":
        store.chunks[A][0]["text"] = "Different passage."
    elif change == "model":
        monkeypatch.setenv("DEEPSEEK_MODEL", "another-model")
    else:
        monkeypatch.setattr(matrix, "SUMMARY_SYSTEM_PROMPT", "New prompt.")

    result = matrix.summarize_selected(A)

    assert result["from_cache"] is False and len(store.requests) == 2
    assert len(cache_files(store)) == 2 and old.read_bytes() == before


def test_damaged_cache_file_is_ignored(store) -> None:
    matrix.summarize_selected(A)
    [saved] = cache_files(store)
    saved.write_text("{broken", encoding="utf-8")

    assert matrix.summarize_selected(A)["from_cache"] is False
    assert saved.read_text(encoding="utf-8") == "{broken"


def test_failure_is_returned_and_not_cached(store) -> None:
    store.fail.add(A)

    bad, good = matrix.summarize_selected(A), matrix.summarize_selected(B)

    assert bad["summary"] is None and "unreadable" in bad["error"]
    assert good["summary"]["document_id"] == B
    assert [p.parent.name for p in cache_files(store)] == [B]


def test_unsaved_summary_is_still_returned(
    store, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(*args: object, **kwargs: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(matrix, "write_new_json", fail)

    result = matrix.summarize_selected(A)

    assert result["summary"] and "disk full" in result["warning"]


def test_csv_contents_and_escaping(store) -> None:
    summaries = [matrix.summarize_selected(i)["summary"] for i in (A, B)]
    summaries[0]["invalid_citations"] = ["[9]"]

    data = matrix.to_csv(summaries)

    assert data.startswith(b"\xef\xbb\xbf")
    rows = list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"), newline="")))
    assert [r["Document"] for r in rows] == ["a.pdf", "b.pdf"]
    row = rows[0]
    assert row["Research objective"] == "Study fees, rents [1]."
    assert row["Methodology"] == SECTIONS["methodology"]
    assert row["Stated limitations"] == synthesis.NOT_STATED
    assert row["Recommendations"] == "'" + SECTIONS["authors_recommendations"]
    assert row["Sources"].splitlines() == [
        "[1] a.pdf, page 3, chunk 0", "[2] a.pdf, page 4, chunk 1"
    ]
    assert row["Citation warnings"] == "Invalid citations: [9]"
    assert row["Document ID"] == A


def page() -> AppTest:
    return AppTest.from_file(PAGE, default_timeout=60).run()


def generate_button(app: AppTest):
    [button] = [b for b in app.button if b.label == "Generate matrix"]
    return button


def table(app: AppTest) -> str:
    [element] = app.get("html")
    return element.proto.body


def texts(elements) -> str:
    return " ".join(str(e.value) for e in elements)


def test_page_makes_no_request_until_the_button(store) -> None:
    app = page()
    app.multiselect[0].set_value([A, B]).run()

    assert store.requests == []
    assert "2 external AI request(s)" in texts(app.markdown)


def test_page_builds_a_matrix_and_does_not_repeat_requests(store) -> None:
    app = page()
    app.multiselect[0].set_value([A, B]).run()

    generate_button(app).click().run()
    app.run()  # An unrelated rerun.

    assert len(store.requests) == 2 and not app.exception
    assert table(app).count("<tr>") == 3  # Headings and two papers.
    assert '<th scope="col">Key findings</th>' in table(app)
    assert len(app.expander) == 2 and len(app.dataframe) == 2
    generate_button(app).click().run()
    assert len(store.requests) == 2
    assert "2 reused, 0 newly generated" in texts(app.caption)


def test_page_keeps_good_rows_when_one_paper_fails(store) -> None:
    store.fail.add(A)
    app = page()
    app.multiselect[0].set_value([A, B]).run()

    generate_button(app).click().run()

    assert "a.pdf" in app.error[0].value.replace("\\", "")
    assert table(app).count("<tr>") == 2 and not app.exception


def test_table_does_not_render_untrusted_markup(
    store, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(
        SECTIONS, "objective", '<img src="http://x.invalid/a.png"> [1]'
    )
    app = page()
    app.multiselect[0].set_value([A]).run()

    generate_button(app).click().run()

    assert "<img" not in table(app) and "&lt;img" in table(app)


def test_page_with_nothing_selected(store) -> None:
    app = page()

    assert generate_button(app).disabled  # Cannot be pressed without a paper.
    assert "Select at least one paper" in texts(app.caption)
    assert store.requests == []


def test_page_with_an_empty_library(store) -> None:
    store.chunks.clear()

    app = page()

    assert any("No papers to compare yet" in m.value for m in app.markdown)
    assert not app.button
