"""Tests for the redesigned Research Analysis workspace.

Reuses the in-memory papers and fake model from ``test_insights``. No real
model, database or network.
"""

import pytest

from app import graph_view, insights, questions
from tests.test_insights import (  # noqa: F401  (store is a fixture)
    A, B, C, GAP, QUESTION, analyzed, kinds, page, press, section, store,
    texts,
)
from tests.test_research_analysis import asked, ready, run  # noqa: F401


def analyze_button(app):
    [button] = [b for b in app.button if b.label == "Analyze Research"]
    return button


# ---- Configuration -------------------------------------------------------

def test_button_is_disabled_until_a_paper_is_chosen(store) -> None:
    app = page()

    assert analyze_button(app).disabled
    assert "Select at least one paper" in texts(app.caption)
    assert "0 of 3 paper(s) selected" in texts(app.caption)
    app.multiselect[0].set_value([A]).run()
    assert not analyze_button(app).disabled
    assert "1 of 3 paper(s) selected" in texts(app.caption)
    assert store.requests == []


def test_blank_question_is_refused_without_a_request(store, asked) -> None:
    app = page()
    app.multiselect[0].set_value([A, B]).run()

    press(app, "Analyze Research")

    assert "Type a research question" in texts(app.error)
    assert asked == [] and store.requests == []


def test_results_name_the_question_and_papers(store, asked) -> None:
    app = run()

    assert "Question: Why? | 2 paper(s)" in texts(app.caption)
    assert "AI from passages" in texts(app.caption)  # Generated, not source.
    assert app.text[0].value == "Fees rose [1]."


# ---- Answer ---------------------------------------------------------------

def test_no_passages_is_explained_not_blank(
    store, monkeypatch: pytest.MonkeyPatch
) -> None:
    from agent import rag

    monkeypatch.setattr(questions, "answer_question", lambda q, **k: {
        "answer": rag.NO_SOURCES_ANSWER, "sources": [],
        "invalid_citations": []})

    app = run()

    assert "no evidence to cite" in texts(app.info)


# ---- Key findings, relationships, gaps -------------------------------------

def test_key_findings_are_grouped_by_paper_with_references(
    store, asked
) -> None:
    app = run()
    section(app, "Key Findings")

    markdown = texts(app.markdown)
    assert "a.pdf" in markdown and "P1 finding [1]" in markdown
    assert "b.pdf" in markdown and "P2 finding [3]" in markdown
    assert "needs review" in markdown
    assert "not verified" in texts(app.caption)


def test_relationships_list_only_accepted_items(store, asked) -> None:
    app = run()
    section(app, "Relationships")

    assert "1 themes · 1 agreements accepted" in texts(app.caption)
    labels = [e.label for e in app.expander]
    assert "Themes (1)" in labels and "Agreements (1)" in labels
    assert "Differences (0)" in labels and "Conflicts (0)" in labels
    assert "BAD CONFLICT" not in texts(app.markdown)  # Rejected item.


def test_no_relationship_is_stated_honestly(store, asked) -> None:
    for key in ("themes", "agreements", "differences", "conflicts"):
        store.reply[key] = []
    app = run()
    section(app, "Relationships")

    assert "does not show that none exists" in texts(app.info)
    assert not app.exception
    graph = insights.build_graph(app.session_state["insights"])
    relation = {"theme", "agreement", "difference", "conflict"}
    assert not [e for e in graph["edges"] if e["type"] in relation]
    assert not [n for n in graph["nodes"] if n["type"] == "theme"]


def test_graph_has_no_node_or_edge_without_a_synthesis_item(
    store, asked
) -> None:
    analysis = run().session_state["insights"]
    synthesis = analysis["synthesis"]

    graph = insights.build_graph(analysis)

    nodes = [n for n in graph["nodes"] if n["type"] != "paper"]
    expected = (
        sum(len(p["findings"]) for p in synthesis["papers"])
        + len(synthesis["themes"]) + len(synthesis["author_stated_gaps"])
        + len(synthesis["research_directions"])
    )
    assert len(nodes) == expected
    assert sum(n["type"] == "paper" for n in graph["nodes"]) == len(
        synthesis["summaries"]
    )


def test_figures_survive_an_empty_graph() -> None:
    figure = graph_view.relationship_map({"nodes": [], "edges": []})

    assert len(figure.data) == 0
    assert len(graph_view.theme_heatmap([], [], []).data) == 1


def test_gaps_keep_authors_and_model_apart(store, asked) -> None:
    app = run()
    section(app, "Research Gaps")

    captions = texts(app.caption)
    assert f'"{GAP}"' in captions  # The authors' own words, inline.
    assert "did not state" in captions
    markdown = texts(app.markdown)
    assert "Model suggestion: " in markdown and QUESTION[:30] in markdown
    assert "NOT A GAP" not in markdown


def test_no_gaps_say_evidence_may_be_insufficient(store, asked) -> None:
    store.reply["author_stated_gaps"] = []
    store.reply["research_directions"] = []
    app = run()
    section(app, "Research Gaps")

    assert "No research gap or direction was accepted" in texts(app.info)


def test_insufficient_evidence_is_prominent(store, asked) -> None:
    store.reply["evidence"]["status"] = "insufficient"
    app = run()
    section(app, "Key Findings")

    assert "Insufficient evidence" in texts(app.warning)


# ---- Sources and damaged data ------------------------------------------------

def test_sources_explain_separate_numbering(store, asked) -> None:
    app = run()
    section(app, "Sources")

    assert "separately" in texts(app.caption)
    assert "First passage of a." in texts(app.text)


@pytest.mark.parametrize(
    "broken",
    [{"question": "Q", "papers": [], "synthesis": {}, "error": ""},
     {"question": "Q", "synthesis": None},
     {"papers": "x"}],
)
def test_damaged_results_give_a_message_not_a_crash(
    store, broken: dict
) -> None:
    app = page()
    app.session_state["insights"] = broken
    app.run()
    section(app, "Key Findings")

    assert not app.exception
    assert "cannot be shown" in texts(app.error)


def test_nothing_is_sent_by_viewing_results(store, asked) -> None:
    app = run()
    sent = len(store.requests)
    for name in ("Answer", "Key Findings", "Relationships", "Research Gaps",
                 "Sources"):
        section(app, name)

    assert len(store.requests) == sent and kinds(store).count("check") == 0
