"""Tests for cross-paper analysis in Research Analysis. No database or real API.

Stored passages are held in memory, results go to a temporary folder and a
fake model returns made-up summaries, synthesis and verdicts.
"""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from streamlit.testing.v1 import AppTest

from agent import checker, cross_synthesis, rag, synthesis, verification
from app import graph_view, insights, matrix, questions

PAGE = str(
    Path(__file__).parent.parent / "app" / "pages" / "Research_Analysis.py"
)
A, B, C = "a" * 64, "b" * 64, "c" * 64
OVERLAP = (
    "In each setting people pay officials outside the formal rules in order "
    "to keep working without interruption."
)
QUESTION = (
    "Do weekly informal payments differ between licensed and unlicensed "
    "street vendors?"
)
GAP = "A limitation of our study is the small sample."


def statement(paper: str, reference: int) -> dict:
    return {"paper": paper, "context": f"{paper} people",
            "statement": f"{paper} statement", "references": [reference]}


def group(description: str) -> dict:
    return {
        "description": description,
        "shared_question": "The same question?",
        "shared_concept": "informal payments to officials",
        "overlap_explanation": OVERLAP,
        "statements": [statement("P1", 1), statement("P2", 3)],
    }


def paper_block(key: str, reference: int, addresses: str = "directly") -> dict:
    return {"paper": key, "addresses": addresses, "explanation": "Why.",
            "references": [reference],
            "findings": [{"statement": f"{key} finding",
                          "references": [reference]}]}


def reply() -> dict:
    """P1 and P2 are related; P3 (references 5 and 6) stands alone."""
    broad = group("BROAD THEME") | {"shared_concept": "government policy"}
    bad_conflict = group("BAD CONFLICT") | {
        "statements": [statement("P1", 1), statement("P2", 99)]
    }
    block = {"explanation": "Why.", "references": [1]}
    return {
        "papers": [paper_block("P1", 1), paper_block("P2", 3),
                   paper_block("P3", 5, "no")],
        "comparison": block | {"status": "agreement_found"},
        "evidence": block | {"status": "partial"},
        "themes": [group("Informal payments"), broad],
        "agreements": [group("Both report payments")],
        "differences": [],
        "conflicts": [bad_conflict],
        "author_stated_gaps": [
            {"paper": "P1", "gap_type": "limitation", "gap": "Small sample",
             "reference": 2, "quote": GAP, "why_explicit": "Says so."},
            {"paper": "P2", "gap_type": "limitation", "gap": "NOT A GAP",
             "reference": 4, "quote": "Second passage of b.",
             "why_explicit": "No."},
        ],
        "research_directions": [
            {"question": QUESTION, "rationale": "Follows from the finding.",
             "basis": [{"paper": "P1", "finding": "Fees", "references": [1]}]}
        ],
    }


@pytest.fixture(autouse=True)
def store(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> SimpleNamespace:
    def forbidden(*args: object, **kwargs: object) -> None:
        pytest.fail("A real client must not be created.")

    state = SimpleNamespace(
        chunks={
            i: [
                {"document_id": i, "document_name": f"{i[0]}.pdf",
                 "page_number": n + 1, "chunk_index": n, "text": text}
                for n, text in enumerate([
                    f"First passage of {i[0]}.",
                    GAP if i == A else f"Second passage of {i[0]}.",
                ])
            ]
            for i in (A, B, C)
        },
        requests=[],
        reply=reply(),
        methods={"a": "A field survey was used [1].",
                 "b": "The author interviewed vendors [1].",
                 "c": synthesis.NOT_STATED},
        fail_synthesis=False,
    )

    def create(**request: object) -> SimpleNamespace:
        system, content = (m["content"] for m in request["messages"])
        if system == synthesis.SUMMARY_SYSTEM_PROMPT:
            kind = "summary"
            name = next(n for n in "abc" if f'"{n}.pdf"' in content)
            sections = {k: synthesis.NOT_STATED for k in synthesis.SECTIONS}
            sections["methodology"] = state.methods[name]
            answer = json.dumps(sections)
        elif system == checker.CHECK_SYSTEM_PROMPT:
            kind = "check"
            items = json.loads(content.split("\n", 1)[1])["items"]
            answer = json.dumps({"results": [
                {"id": i["id"], "verdict": "partly_supported",
                 "explanation": "Part is missing.", "quote": ""}
                for i in items
            ]})
        else:
            kind = "synthesis"
            answer = (
                "broken" if state.fail_synthesis else json.dumps(state.reply)
            )
        state.requests.append((kind, request))
        message = SimpleNamespace(content=answer)
        return SimpleNamespace(
            model="fake",
            choices=[SimpleNamespace(message=message, finish_reason="stop")],
        )

    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )

    def chunks(document_id: str, db_path: object = None) -> list:
        return state.chunks.get(document_id, [])

    def documents(db_path: object = None) -> list:
        return [
            {"document_id": i, "document_name": f"{i[0]}.pdf",
             "chunk_count": len(c)}
            for i, c in state.chunks.items()
        ]

    for module in (insights, matrix, synthesis, verification):
        monkeypatch.setattr(module, "get_document_chunks", chunks)
    monkeypatch.setattr(questions, "list_documents", documents)
    monkeypatch.setattr(questions, "answer_question", lambda q, **k: {
        "answer": "Fees rose [1].", "invalid_citations": [],
        "sources": [{"reference": 1, "document_id": A,
                     "document_name": "a.pdf", "page_number": 1,
                     "distance": 0.2}],
    })
    for module in (matrix, synthesis, cross_synthesis, checker):
        monkeypatch.setattr(module, "load_dotenv", lambda *a: False)
    for module in (synthesis, cross_synthesis, checker):
        monkeypatch.setattr(module, "_create_client", lambda: client)
    monkeypatch.setattr(rag, "OpenAI", forbidden)
    monkeypatch.setattr(matrix, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(insights, "INSIGHTS_DIR", tmp_path / "insights")
    monkeypatch.delenv("DEEPSEEK_MODEL", raising=False)
    state.folder = tmp_path / "insights"
    return state


def run(ids: tuple = (A, B, C)) -> dict:
    results = [matrix.summarize_selected(i) for i in ids]
    names = {i: f"{i[0]}.pdf" for i in ids}
    return insights.analyze("Q?", results, names)


def kinds(store: SimpleNamespace) -> list[str]:
    return [kind for kind, _ in store.requests]


def edges(graph: dict, kind: str) -> list[tuple[str, str]]:
    return [(e["source"], e["target"]) for e in graph["edges"]
            if e["type"] == kind]


@pytest.mark.parametrize(
    ("question", "ids", "message"),
    [(" ", [A, B], "question"), ("Q?", [A], "two"), ("Q?", [A, A], "two"),
     ("Q?", [], "two"), ("Q?", [A, "z" * 64], "no longer")],
)
def test_bad_selection(question: str, ids: list, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        insights.check_selection(question, ids)


def test_too_much_text_is_refused_before_sending(store) -> None:
    store.chunks[A][0]["text"] = "x" * 100_001

    with pytest.raises(ValueError, match="Select fewer"):
        insights.check_selection("Q?", [A, B])


def test_cached_summaries_are_reused(store) -> None:
    matrix.summarize_selected(A)

    run((A, B))

    assert kinds(store) == ["summary", "summary", "synthesis"]
    assert len(list(store.folder.glob("synthesis_raw_*.json"))) == 1


def test_references_run_in_one_sequence() -> None:
    analysis = run()

    sources = analysis["synthesis"]["sources"]
    assert [s["reference"] for s in sources] == [1, 2, 3, 4, 5, 6]
    # The cached summaries keep their own numbering.
    assert matrix.cached_summary(B)["sources"][0]["reference"] == 1


def test_graph_nodes_and_edges() -> None:
    graph = insights.build_graph(run())

    assert {n["id"]: n["type"] for n in graph["nodes"]} == {
        "P1": "paper", "P2": "paper", "P3": "paper", "P1-F1": "finding",
        "P2-F1": "finding", "P3-F1": "finding", "T1": "theme", "G1": "gap",
        "D1": "direction",
    }
    assert edges(graph, "theme") == [("P1", "T1"), ("P2", "T1")]
    assert edges(graph, "agreement") == [("P1", "P2")]
    assert edges(graph, "gap") == [("P1", "G1")]
    assert edges(graph, "direction") == [("P1", "D1")]
    assert len(edges(graph, "reports")) == 3
    assert edges(graph, "conflict") == edges(graph, "difference") == []


def test_rejected_items_are_not_in_the_graph() -> None:
    analysis = run()
    text = json.dumps(insights.build_graph(analysis))

    assert len(analysis["synthesis"]["rejected"]) == 3
    for rejected in ("BROAD THEME", "BAD CONFLICT", "NOT A GAP"):
        assert rejected not in text


def test_unconnected_paper_is_its_own_cluster() -> None:
    graph = insights.build_graph(run())

    groups = sorted(insights.clusters(graph), key=len)

    assert [sorted(g) for g in groups][0] == ["P3", "P3-F1"]
    assert len(groups) == 2
    positions = insights.layout(graph)
    assert set(positions) == {n["id"] for n in graph["nodes"]}
    assert len(set(positions.values())) == len(positions)
    # The theme is off the line joining its papers, which shows agreement.
    assert positions["P1"][1] == pytest.approx(positions["P2"][1])
    assert positions["T1"][1] - positions["P1"][1] > 1


def test_sources_map_to_the_right_paper_and_passage() -> None:
    analysis = run()
    graph = insights.build_graph(analysis)
    [theme] = [n for n in graph["nodes"] if n["id"] == "T1"]

    rows = insights.source_rows(analysis, theme["evidence"])

    assert rows == [
        {"Reference": 1, "Paper": "a.pdf", "Page": 1, "Chunk index": 0,
         "Passage": "First passage of a."},
        {"Reference": 3, "Paper": "b.pdf", "Page": 1, "Chunk index": 0,
         "Passage": "First passage of b."},
    ]


def test_heatmap(store) -> None:
    themes, papers, values = insights.heatmap(run())

    assert themes == ["T1. Informal payments"]
    assert papers == ["a.pdf", "b.pdf", "c.pdf"] and values == [[1, 1, 0]]
    store.reply["themes"] = []
    assert insights.heatmap(run()) == ([], [], [])


def test_timeline_needs_recorded_years() -> None:
    analysis = run()
    assert insights.publication_years(analysis) == []

    analysis["papers"][0]["publication_year"] = 2011

    assert insights.publication_years(analysis) == [("a.pdf", 2011)]


def test_methods_are_not_guessed() -> None:
    rows = insights.methodologies(run())

    assert [r["Methods"] for r in rows] == [
        ["Survey or questionnaire"], ["Interviews"], [insights.UNKNOWN]
    ]
    assert insights.method_counts(rows)[insights.UNKNOWN] == 1


@pytest.mark.parametrize(
    "text", ["Purposive sampling was used.", "No survey was carried out."]
)
def test_unrecognised_or_negated_method(store, text: str) -> None:
    store.methods["a"] = text

    rows = insights.methodologies(run((A, C)))

    assert rows[0]["Methods"] == [insights.UNCLASSIFIED]
    assert insights.method_counts(rows) == {}


def test_evidence_check_uses_the_existing_checker(store) -> None:
    analysis = run()
    assert insights.pending_check_requests(analysis["synthesis"]) == 1

    report = insights.check_evidence(analysis["synthesis"])
    graph = insights.build_graph(analysis, report)

    kind, request = store.requests[-1]
    assert kind == "check"
    assert request["extra_body"] == {"thinking": {"type": "enabled"}}
    findings = [n for n in graph["nodes"] if n["type"] == "finding"]
    assert [f["check"]["verdict"] for f in findings] == ["partly_supported"] * 3
    assert all(f["check"]["needs_review"] for f in findings)


def test_unchecked_findings_stay_in_the_graph() -> None:
    graph = insights.build_graph(run())

    findings = [n for n in graph["nodes"] if n["type"] == "finding"]
    assert len(findings) == 3 and all(f["check"] is None for f in findings)


def test_export() -> None:
    analysis = run()

    before = json.loads(insights.export_json(analysis))
    after = json.loads(insights.export_json(
        analysis, insights.check_evidence(analysis["synthesis"])
    ))

    for key in ("research_question", "selected_papers", "themes", "agreements",
                "differences", "conflicts", "author_stated_gaps",
                "suggested_research_directions", "relationship_map",
                "sources"):
        assert key in before
    assert before["needs_review"] is True
    assert before["evidence_check"] == {"status": "not checked", "results": []}
    assert [t["description"] for t in before["themes"]] == [
        "Informal payments"
    ]
    assert after["evidence_check"]["status"] == "checked"
    assert after["evidence_check"]["results"][0]["needs_review"] is True


def test_synthesis_error_is_returned_and_exportable(store) -> None:
    store.fail_synthesis = True

    analysis = run()

    assert analysis["synthesis"] is None and "unreadable" in analysis["error"]
    assert insights.build_graph(analysis) == {"nodes": [], "edges": []}
    assert json.loads(insights.export_json(analysis))["themes"] == []


def test_one_failed_summary_leaves_that_paper_out(store) -> None:
    results = [matrix.summarize_selected(i) for i in (A, B)]
    results.append({"document_id": C, "summary": None, "from_cache": False,
                    "error": "timed out", "warning": ""})
    store.reply["papers"] = store.reply["papers"][:2]

    analysis = insights.analyze("Q?", results, {A: "a.pdf", B: "b.pdf"})

    assert len(analysis["synthesis"]["summaries"]) == 2
    assert analysis["papers"][2]["error"] == "timed out"


def test_figure_carries_ids_and_escapes_text(store) -> None:
    store.reply["themes"][0]["description"] = "<a href=x>link</a>"
    graph = insights.build_graph(run())

    figure = graph_view.relationship_map(graph)

    ids = {i for t in figure.data for i in (t.customdata or [])}
    assert ids == {i["id"] for i in graph["nodes"] + graph["edges"]}
    shown = " ".join(
        str(value)
        for t in figure.data
        for value in [*(t.text or []), *(t.hovertext or [])]
    )
    assert "<a href" not in shown and "&lt;a href" in shown


def page() -> AppTest:
    return AppTest.from_file(PAGE, default_timeout=90).run()


def texts(elements) -> str:
    return " ".join(str(e.value) for e in elements).replace("\\", "")


def press(app: AppTest, label: str) -> AppTest:
    [button] = [b for b in app.button if b.label == label]
    return button.click().run()


def analyzed(ids: tuple = (A, B, C)) -> AppTest:
    app = page()
    app.multiselect[0].set_value(list(ids)).run()
    app.text_area[0].input("Q?").run()
    return press(app, "Analyze Research")


def section(app: AppTest, name: str) -> AppTest:
    app.session_state["ra_section"] = name
    return app.run()


def test_page_sends_nothing_until_analyze(store) -> None:
    app = page()
    app.multiselect[0].set_value([A, B]).run()

    assert store.requests == []
    assert "Up to 4 external AI request(s)" in texts(app.caption)
    assert app.text_area[0].value == ""


def test_page_analyzes_once_then_checks_on_request(store) -> None:
    app = analyzed()
    app.run()

    assert not app.exception
    assert kinds(store) == ["summary"] * 3 + ["synthesis"]
    section(app, "Key Findings")
    assert "No finding has been checked" in texts(app.info)
    section(app, "Relationships")
    assert "Separate clusters: 2" in texts(app.markdown)
    assert "cannot be generated" in texts(app.info)
    app.selectbox(key="insights_item").set_value("P1-F1").run()
    assert "Evidence not checked" in texts(app.info)
    assert "First passage of a." in texts(app.text)

    section(app, "Key Findings")
    press(app, "Check Evidence")

    assert kinds(store).count("check") == 1 and not app.exception
    assert list(app.dataframe[0].value["Verdict"]) == (
        ["partly_supported"] * 3
    )
    section(app, "Relationships")
    app.selectbox(key="insights_item").set_value("P1-F1").run()
    assert "partly_supported" in texts(app.warning)
    assert kinds(store).count("check") == 1
    assert len(list(store.folder.glob("insights_*.json"))) == 1
    assert len(list(store.folder.glob("finding_check_*.json"))) == 1


def test_one_paper_is_answered_but_not_compared(store) -> None:
    app = analyzed((A,))

    assert app.text[0].value == "Fees rose [1]." and store.requests == []
    section(app, "Key Findings")
    assert "two or more" in texts(app.info)


def test_page_with_an_empty_library(store) -> None:
    store.chunks.clear()

    app = page()

    assert "No papers are indexed" in texts(app.info) and not app.button


def test_page_shows_processing_errors(store) -> None:
    store.fail_synthesis = True

    app = analyzed()

    assert "unreadable" in texts(app.error) and not app.exception
