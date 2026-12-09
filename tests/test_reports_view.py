"""Tests for the redesigned Reports page. No database, network or real model.

Reports are written by the fake analysis workflow into a temporary folder.
"""

import json

import pytest

from app import analysis_views
from tests.test_insights import A, B, GAP, store, texts  # noqa: F401
from tests.test_research_analysis import asked, reports, run  # noqa: F401


def saved(store) -> dict:  # noqa: F811
    return json.loads(next(store.folder.glob("insights_*.json")).read_text())


def snapshot(store) -> dict:  # noqa: F811
    return {p.name: p.read_bytes() for p in store.folder.iterdir()}


def test_report_is_organized_into_sections(store, asked) -> None:  # noqa: F811
    run()

    app = reports()

    assert [h.value for h in app.header] == [
        "Summary", "Key findings", "Relationships", "Research gaps", "Sources",
    ]
    assert "1 saved comparison(s)" in texts(app.caption)
    assert "Saved " in texts(app.caption) and "a.pdf, b.pdf" in texts(
        app.caption
    )
    assert "P1 finding [1]" in texts(app.markdown)
    labels = [e.label for e in app.expander]
    assert "Themes (1)" in labels and "Agreements (1)" in labels
    assert not app.exception


def test_gaps_keep_authors_and_model_apart_in_a_report(
    store, asked  # noqa: F811
) -> None:
    run()

    app = reports()

    assert f'"{GAP}"' in texts(app.caption)
    assert "Model suggestion: " in texts(app.markdown)
    assert "did not state" in texts(app.caption)
    assert "NOT A GAP" not in texts(app.markdown)


def test_sources_list_only_cited_references_with_pages(
    store, asked  # noqa: F811
) -> None:
    run()
    data = saved(store)

    app = reports()

    [frame] = app.dataframe
    rows = frame.value
    assert list(rows.columns) == [
        "Reference", "Paper", "Page", "Chunk index", "Cited in"
    ]
    cited = {
        r for item in analysis_views.synthesis_items(data)
        for e in item["evidence"] for r in e["references"]
    }
    assert set(rows["Reference"]) == cited
    assert len(rows) < len(data["synthesis"]["sources"]) or cited == {
        s["reference"] for s in data["synthesis"]["sources"]
    }
    assert "Passage text is not saved" in texts(app.caption)


def test_export_and_load_controls_are_present(store, asked) -> None:  # noqa: F811
    run()

    app = reports()

    assert any(
        "Download as JSON" in str(e.proto) for e in app.get("download_button")
    )
    assert [b.label for b in app.button] == ["Load into Research Analysis"]


def test_viewing_reports_changes_nothing_and_sends_nothing(
    store, asked  # noqa: F811
) -> None:
    run()
    before, sent = snapshot(store), len(store.requests)

    app = reports()
    app.selectbox[0].set_value(0).run()

    assert snapshot(store) == before and len(store.requests) == sent


def test_long_question_and_content_do_not_break_the_page(
    store, asked  # noqa: F811
) -> None:
    run()
    data = saved(store)
    data["question"] = "Why do informal payments differ? " * 40
    data["synthesis"]["themes"][0]["description"] = "Long theme. " * 120
    (store.folder / "insights_20990101-000000-000000.json").write_text(
        json.dumps(data), encoding="utf-8"
    )

    app = reports()

    assert not app.exception
    assert "Why do informal payments differ?" in texts(app.markdown)
    assert "Long theme." in texts(app.markdown)
    assert len(app.selectbox[0].options) == 2


@pytest.mark.parametrize(
    "damage",
    [
        lambda d: d["synthesis"]["papers"][0].pop("findings"),
        lambda d: d["synthesis"].pop("sources"),
        lambda d: d["synthesis"]["themes"][0].pop("statements"),
        lambda d: d["synthesis"].pop("evidence"),
    ],
)
def test_damaged_report_is_explained_and_left_untouched(
    store, asked, damage  # noqa: F811
) -> None:
    run()
    data = saved(store)
    damage(data)
    broken = store.folder / "insights_20990101-000000-000000.json"
    broken.write_text(json.dumps(data), encoding="utf-8")
    before = broken.read_bytes()

    app = reports()

    assert not app.exception
    assert "cannot be shown" in texts(app.error)
    assert broken.read_bytes() == before
    assert not app.header  # Nothing half-drawn.


def test_unreadable_files_are_reported_not_changed(
    store, asked  # noqa: F811
) -> None:
    run()
    junk = store.folder / "insights_20200101-000000-000000.json"
    junk.write_text("{", encoding="utf-8")

    app = reports()

    assert "1 saved file(s) could not be read" in texts(app.warning)
    assert junk.read_text() == "{"
