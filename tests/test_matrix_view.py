"""Tests for the redesigned Literature Review Matrix presentation.

Reuses the in-memory papers and fake model from ``test_matrix``. No real
model, database or network.
"""

import csv
import io

import pytest
from streamlit.testing.v1 import AppTest

from agent import synthesis
from app import matrix, matrix_view
from tests.test_matrix import (  # noqa: F401  (store is a fixture)
    A, B, PAGE, SECTIONS, generate_button, page, store, table, texts,
)


def generate(app, ids):
    app.multiselect[0].set_value(ids).run()
    return generate_button(app).click().run()


# ---- Table building ---------------------------------------------------------

def test_short_text_is_not_folded_and_citations_are_marked() -> None:
    html = matrix_view.cell("Fees rose [1, 2].")

    assert "<details" not in html
    assert '<span class="cite">[1, 2]</span>' in html


def test_missing_value_is_marked_not_blank() -> None:
    assert 'class="missing"' in matrix_view.cell(synthesis.NOT_STATED)


def test_long_text_folds_without_losing_any_text() -> None:
    text = " ".join(f"word{n}" for n in range(200)) + " end [3]."

    html = matrix_view.cell(text)

    assert "<details><summary>Show more</summary>" in html
    visible = html.replace("<details><summary>Show more</summary>", " ")
    for word in ("word0", "word199", "end"):
        assert word in visible


def test_split_never_breaks_inside_a_citation() -> None:
    text = "x" * 270 + " [12, 13, 14] " + "tail " * 30

    head, rest = matrix_view.split_preview(text)

    assert head.count("[") == head.count("]")
    assert (head + " " + rest).split() == text.split()


def test_unbreakable_long_text_is_left_whole() -> None:
    assert matrix_view.split_preview("x" * 500) == ("x" * 500, "")


def test_markup_is_escaped_in_head_and_folded_part() -> None:
    evil = "<img src=x onerror=alert(1)> " + "a " * 300 + "<script>1</script>"

    html = matrix_view.table_html([{"Document": "<b>n</b>", "Col": evil}])

    assert "<img" not in html and "<script" not in html and "<b>" not in html
    assert "&lt;img" in html and "&lt;script&gt;" in html


def test_table_is_accessible() -> None:
    html = matrix_view.table_html([{"Document": "a.pdf", "Col": "x"}])

    assert '<th scope="col">Document</th>' in html
    assert "<caption" in html and 'tabindex="0"' in html


def test_counts() -> None:
    results = [
        {"summary": {"x": 1}, "from_cache": True},
        {"summary": {"x": 1}, "from_cache": False},
        {"summary": None, "from_cache": False},
    ]

    assert matrix_view.counts(results) == {
        "total": 3, "done": 2, "reused": 1, "new": 1, "failed": 1,
    }


# ---- Page -------------------------------------------------------------------

def test_empty_selection_shows_guidance(store) -> None:
    app = page()

    assert generate_button(app).disabled
    assert "0 of 2 paper(s) selected" in texts(app.caption)
    assert any("No matrix yet" in m.value for m in app.markdown)
    assert not app.get("html") and store.requests == []


def test_one_paper_layout(store) -> None:
    app = generate(page(), [A])

    assert table(app).count("<tr>") == 2 and len(app.expander) == 1
    assert "1 paper(s): 0 reused, 1 newly generated" in texts(app.caption)
    assert "ready to export: 1 paper(s)" in texts(app.success)


def test_multiple_papers_and_request_estimate(store) -> None:
    app = page()
    app.multiselect[0].set_value([A, B]).run()
    assert "2 external AI request(s)" in texts(app.markdown)
    assert "0 paper(s) already have a saved summary" in texts(app.markdown)

    generate_button(app).click().run()
    assert table(app).count("<tr>") == 3 and len(store.requests) == 2
    assert "2 external AI request(s)" not in texts(app.error)
    app.run()
    assert "0 external AI request(s)" in texts(app.markdown)
    assert "2 paper(s) already have a saved summary" in texts(app.markdown)


def test_missing_fields_are_marked_in_table_and_details(store) -> None:
    app = generate(page(), [A])

    assert table(app).count('class="missing"') == 2  # Two sections not stated.
    details = texts(app.caption)
    assert details.count("Not stated in the paper.") == 2
    assert "Missing" not in texts(app.error)  # Not stated is not a failure.


def test_long_content_folds_in_the_page_but_stays_whole_in_details(
    store, monkeypatch: pytest.MonkeyPatch
) -> None:
    long_text = " ".join(f"finding{n}" for n in range(150)) + " [1]."
    monkeypatch.setitem(SECTIONS, "key_findings", long_text)

    app = generate(page(), [A])

    assert "<summary>Show more</summary>" in table(app)
    assert long_text in texts(app.text)  # Full text, as plain text.


def test_citation_details_and_sources(store) -> None:
    app = generate(page(), [A])

    [frame] = app.dataframe
    assert set(frame.value["Reference"]) == {1, 2}
    assert list(frame.value.columns) == [
        "Reference", "File", "Page", "Chunk index", "Cited in"
    ]


def test_partial_failure_keeps_good_rows_and_says_so(store) -> None:
    store.fail.add(A)

    app = generate(page(), [A, B])

    assert "a.pdf" in app.error[0].value.replace("\\", "")
    assert "1 of 2 paper(s) could not be summarized" in texts(app.warning)
    assert table(app).count("<tr>") == 2 and not app.exception


def test_total_failure_says_there_is_no_matrix(store) -> None:
    store.fail.update({A, B})

    app = generate(page(), [A, B])

    assert "No paper could be summarized" in texts(app.warning)
    assert not app.get("html") and not app.exception


def test_stale_matrix_is_flagged_when_selection_changes(store) -> None:
    app = generate(page(), [A])
    assert "have changed" not in texts(app.warning)

    app.multiselect[0].set_value([A, B]).run()

    assert "have changed" in texts(app.warning)
    assert len(store.requests) == 1  # Nothing was regenerated.


def test_selection_is_restored_after_another_page(store) -> None:
    app = AppTest.from_file(PAGE, default_timeout=60)
    app.session_state["saved_mx_papers"] = [B, "gone" * 16]

    app.run()

    assert app.multiselect[0].value == [B]


def test_damaged_matrix_data_gives_a_message(store) -> None:
    app = page()
    app.session_state["matrix"] = [{"document_id": A, "summary": {"x": 1}}]
    app.session_state["matrix_for"] = []

    app.run()

    assert not app.exception
    assert "cannot be shown" in texts(app.error)


def test_csv_export_is_unchanged_and_protected(store) -> None:
    summaries = [matrix.summarize_selected(i)["summary"] for i in (A, B)]

    rows = list(csv.DictReader(io.StringIO(
        matrix.to_csv(summaries).decode("utf-8-sig"), newline=""
    )))

    assert rows[0]["Recommendations"].startswith("'=HYPERLINK")
    assert rows[0]["Sources"].startswith("[1] a.pdf")


def test_page_shows_export_controls_and_protection_note(store) -> None:
    app = generate(page(), [A, B])

    assert "ready to export" in texts(app.success)
    assert "never runs them as formulas" in texts(app.caption)
    assert any(
        "Download CSV" in str(e.proto) for e in app.get("download_button")
    )
