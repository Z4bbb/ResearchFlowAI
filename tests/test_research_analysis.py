"""Tests for the single Analyze Research workflow, Reports and the shell.

Uses the in-memory papers and fake model from ``test_insights`` and a fake
answer function. No database or real API.
"""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from streamlit.testing.v1 import AppTest

from agent import cross_synthesis, rag
from app import insights, library, questions, research
from tests.test_insights import (  # noqa: F401  (store is a fixture)
    A,
    B,
    C,
    PAGE,
    kinds,
    page,
    press,
    section,
    store,
    texts,
)

APP = Path(PAGE).parents[1]
REPORTS = str(APP / "pages" / "Reports.py")


@pytest.fixture
def asked(store, monkeypatch: pytest.MonkeyPatch) -> list:  # noqa: F811
    """Replace the RAG answer, recording each question and selection."""
    calls: list = []

    def answer(question: str, **kwargs: object) -> dict:
        calls.append((question, kwargs["document_ids"]))
        return {"answer": "Fees rose [1].", "invalid_citations": [],
                "sources": [{"reference": 1, "document_id": A,
                             "document_name": "a.pdf", "page_number": 1,
                             "distance": 0.2}]}

    monkeypatch.setattr(questions, "answer_question", answer)
    return calls


def ready(question: str = "Why?", ids: tuple = (A, B)) -> AppTest:
    app = page()
    app.multiselect[0].set_value(list(ids)).run()
    app.text_area[0].input(question).run()
    return app


def run(app: AppTest | None = None) -> AppTest:
    return press(app or ready(), "Analyze Research")


def test_there_is_one_action(store, asked) -> None:
    app = ready()
    app.run()

    labels = [b.label for b in app.button]
    assert labels == ["Select all papers", "Analyze Research"]
    assert store.requests == [] and asked == []


def test_one_press_answers_and_compares(store, asked) -> None:
    app = run()

    assert asked == [("Why?", [A, B])]
    assert kinds(store) == ["summary", "summary", "synthesis"]
    assert app.text[0].value == "Fees rose [1]."


def test_reruns_sections_and_repeat_presses_send_nothing(store, asked) -> None:
    app = run()
    sent = len(store.requests)

    app.run()
    for name in ("Key Findings", "Relationships", "Research Gaps", "Sources",
                 "Answer"):
        section(app, name)
        assert not app.exception
    press(app, "Analyze Research")

    assert len(asked) == 1 and len(store.requests) == sent


def test_run_again_asks_again(store, asked) -> None:
    app = run()
    app.checkbox(key="ra_again").set_value(True).run()

    press(app, "Analyze Research")

    assert len(asked) == 2 and kinds(store).count("synthesis") == 2


def test_saved_comparison_is_reused_in_a_new_session(store, asked) -> None:
    run()

    app = run()

    assert kinds(store).count("synthesis") == 1
    assert "Reused the comparison" in texts(app.info)


def test_saved_comparison_needs_current_summaries(store, asked) -> None:
    run()
    assert research.saved_comparison("Why?", [A, B])

    assert research.saved_comparison("Other?", [A, B]) is None
    assert research.saved_comparison("Why?", [A, C]) is None
    store.chunks[A][0]["text"] = "Different text."
    assert research.saved_comparison("Why?", [A, B]) is None


def test_sections_show_their_content(store, asked) -> None:
    app = run()

    section(app, "Key Findings")
    assert "P1 finding" in texts(app.markdown)
    assert "Informal payments" not in texts(app.markdown)  # In Relationships.
    section(app, "Relationships")
    assert "Informal payments" in texts(app.markdown)
    assert "Both report payments" in texts(app.markdown)
    assert "BROAD THEME" not in texts(app.markdown)
    assert "BAD CONFLICT" not in texts(app.markdown)
    section(app, "Research Gaps")
    headings = texts(app.subheader)
    assert "Author-stated gaps" in headings and "Suggested" in headings
    assert "did not state" in texts(app.caption)
    section(app, "Sources")
    assert "First passage of a." in texts(app.text)


def test_answer_failure_stops_before_comparing(
    store, asked, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(question: str, **kwargs: object) -> dict:
        raise rag.RAGError("The request timed out.")

    monkeypatch.setattr(questions, "answer_question", fail)

    app = run()

    assert "timed out" in texts(app.error) and store.requests == []


def test_no_relevant_passages_skips_the_comparison(
    store, asked, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(questions, "answer_question", lambda q, **k: {
        "answer": rag.NO_SOURCES_ANSWER, "sources": [],
        "invalid_citations": []})

    app = run()

    assert store.requests == [] and "not compared" in texts(app.info)


@pytest.mark.parametrize(
    ("finish", "bad", "said"),
    [("stop", '{"papers": []}}, "x": 1}', "failed validation"),
     ("length", '{"papers": [', "cut off at the length limit")],
)
def test_bad_synthesis_is_not_presented(
    store, asked, monkeypatch: pytest.MonkeyPatch, finish: str, bad: str,
    said: str,
) -> None:
    real = cross_synthesis._create_client()

    def create(**request: object) -> SimpleNamespace:
        response = real.chat.completions.create(**request)
        if "themes" in request["messages"][0]["content"].lower():
            response.choices[0].message.content = bad
            response.choices[0].finish_reason = finish
        return response

    fake = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    monkeypatch.setattr(cross_synthesis, "_create_client", lambda: fake)

    app = run()

    assert app.text[0].value == "Fees rose [1]."  # The answer survives.
    assert "did not succeed" in texts(app.error)
    section(app, "Key Findings")
    assert said in texts(app.error) and "synthesis_raw_" in texts(app.error)
    assert "Informal payments" not in texts(app.markdown)
    [raw] = store.folder.glob("synthesis_raw_*.json")
    assert json.loads(raw.read_text())["choices"][0]["finish_reason"] == finish
    assert not list(store.folder.glob("insights_*.json"))


def test_changed_inputs_are_pointed_out(store, asked) -> None:
    app = run()

    app.multiselect[0].set_value([A, B, C]).run()

    assert "have changed" in texts(app.warning)
    assert kinds(store).count("synthesis") == 1


def test_inputs_come_back_after_another_page(store, asked) -> None:
    app = AppTest.from_file(PAGE, default_timeout=90)
    app.session_state["saved_ra_papers"] = [A, B, "gone" * 16]
    app.session_state["saved_ra_question"] = "Why?"

    app.run()

    assert app.multiselect[0].value == [A, B]
    assert app.text_area[0].value == "Why?" and store.requests == []


def reports() -> AppTest:
    return AppTest.from_file(REPORTS, default_timeout=90).run()


def test_reports_are_empty_until_something_is_saved(store) -> None:
    app = reports()

    assert any("No saved reports yet" in m.value for m in app.markdown)
    assert not app.selectbox


def test_reports_list_load_and_skip_broken_files(store, asked) -> None:
    run()
    (store.folder / "insights_20200101-000000-000000.json").write_text("{")
    sent = len(store.requests)

    app = reports()
    press(app, "Load into Research Analysis")

    assert "could not be read" in texts(app.warning)
    assert "Why?" in texts(app.markdown)
    assert app.session_state["insights"]["question"] == "Why?"
    assert app.session_state["saved_ra_papers"] == [A, B]
    assert len(store.requests) == sent and not app.exception


def test_export_matches_the_graph(store, asked) -> None:
    analysis = run().session_state["insights"]

    data = json.loads(insights.export_json(analysis))

    assert data["relationship_map"] == insights.build_graph(analysis)
    assert data["research_question"] == "Why?"


def test_shell_opens_the_library(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(library, "library_entries", lambda: [])

    app = AppTest.from_file(str(APP / "main.py"), default_timeout=90).run()

    assert not app.exception and app.title[0].value == "Library"
    assert any("Your library is empty" in m.value for m in app.markdown)


def test_pages() -> None:
    names = sorted(p.name for p in (APP / "pages").glob("*.py"))

    assert names == ["Library.py", "Literature_Review_Matrix.py",
                     "Reports.py", "Research_Analysis.py"]
