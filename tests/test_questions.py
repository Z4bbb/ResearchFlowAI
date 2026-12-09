"""Tests for asking questions: the logic and the Research Analysis page. No database or real API.

The page runs in Streamlit's own test harness, without a browser.
"""

from pathlib import Path
from types import SimpleNamespace

import pytest
from streamlit.testing.v1 import AppTest

from agent import rag
from app import matrix, questions

PAGE = str(
    Path(__file__).parent.parent / "app" / "pages" / "Research_Analysis.py"
)
DOCUMENTS = [
    {"document_id": "a" * 64, "document_name": "alpha.pdf", "chunk_count": 3},
    {"document_id": "b" * 64, "document_name": "beta.pdf", "chunk_count": 4},
]
A, B = (d["document_id"] for d in DOCUMENTS)


def source(reference: int, name: str = "alpha.pdf") -> dict:
    return {"reference": reference, "document_id": A, "document_name": name,
            "page_number": reference + 1, "distance": 0.25}


def result(**changes: object) -> dict:
    return {
        "answer": "Fees rose [2].",
        "sources": [source(1), source(2, "beta.pdf")],
        "invalid_citations": [],
    } | changes


@pytest.fixture(autouse=True)
def isolate(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """Replace the library and the backend, and forbid a real client."""

    def forbidden(*args: object, **kwargs: object) -> None:
        pytest.fail("A real client must not be created.")

    state = SimpleNamespace(
        documents=list(DOCUMENTS), calls=[], top_k=[], reply=result()
    )

    def answer(question: str, **kwargs: object) -> dict:
        state.calls.append((question, kwargs["document_ids"]))
        state.top_k.append(kwargs.get("top_k"))
        if isinstance(state.reply, Exception):
            raise state.reply
        return state.reply

    monkeypatch.setattr(rag, "OpenAI", forbidden)
    monkeypatch.setattr(rag, "load_dotenv", lambda path: False)
    monkeypatch.setattr(questions, "list_documents", lambda: state.documents)
    monkeypatch.setattr(questions, "answer_question", answer)
    # The page counts saved summaries; keep it off the real database.
    monkeypatch.setattr(matrix, "cached_summary", lambda i: None)
    return state


def page() -> AppTest:
    """The page with comparison off: these tests cover answers only."""
    app = AppTest.from_file(PAGE, default_timeout=60)
    app.session_state["saved_ra_compare"] = False
    return app.run()


def press(app: AppTest, label: str) -> AppTest:
    [button] = [b for b in app.button if b.label == label]
    return button.click().run()


def submit(app: AppTest, question: str = "What changed?") -> AppTest:
    app.text_area[0].input(question)
    return press(app, "Analyze Research")


def everything() -> AppTest:
    """The page with all papers selected."""
    return press(page(), "Select all papers")


def texts(elements) -> str:
    return " ".join(str(e.value) for e in elements)


def test_nothing_is_asked_before_the_button(isolate) -> None:
    app = page()
    app.text_area[0].input("What changed?").run()

    assert app.multiselect[0].value == []
    assert isolate.calls == []


def test_all_papers(isolate) -> None:
    app = submit(everything(), "  What changed?  ")

    assert isolate.calls == [("What changed?", [A, B])]
    assert isolate.top_k == [questions.ALL_PAPERS_TOP_K]
    assert [t.value for t in app.text] == ["Fees rose [2]."]
    cited, uncited = (d.value for d in app.dataframe)
    assert cited.to_dict("records") == [
        {"Ref": "[2]", "Document": "beta.pdf", "Page": 3, "Distance": 0.25}
    ]
    assert list(uncited["Ref"]) == ["[1]"]
    assert not app.exception


@pytest.mark.parametrize(
    ("chosen", "sent", "top_k"),
    [([B], [B], None), ([A, B], [A, B], questions.ALL_PAPERS_TOP_K)],
)
def test_selected_papers(
    isolate, chosen: list, sent: list, top_k: int | None
) -> None:
    app = page()
    app.multiselect[0].set_value(chosen).run()

    submit(app)

    assert isolate.calls == [("What changed?", sent)]
    assert isolate.top_k == [top_k]  # None keeps the backend's default.


def test_no_paper_selected(isolate) -> None:
    app = page()
    app.text_area[0].input("What changed?").run()

    [button] = [b for b in app.button if b.label == "Analyze Research"]
    assert button.disabled  # Cannot be pressed without a paper.
    assert "Select at least one paper" in texts(app.caption)
    assert isolate.calls == []


def test_blank_question(isolate) -> None:
    app = submit(everything(), "   ")

    assert isolate.calls == [] and "question first" in texts(app.error)


def test_empty_library(isolate) -> None:
    isolate.documents = []

    app = page()

    assert "No papers are indexed" in texts(app.info)
    assert not app.button and isolate.calls == []


def test_rerun_keeps_the_answer_without_asking_again(isolate) -> None:
    app = submit(everything())

    app.text_area[0].input("Another, not yet asked").run()
    app.multiselect[0].set_value([A]).run()

    assert len(isolate.calls) == 1
    assert app.text[0].value == "Fees rose [2]."
    assert "What changed?" in texts(app.caption)


@pytest.mark.parametrize(
    "error",
    [rag.RAGError("DeepSeek's rate limit was reached."),
     RuntimeError("Could not load the embedding model."),
     ValueError("Unknown document ID(s)")],
)
def test_errors_are_shown_and_old_answer_removed(
    isolate, error: Exception
) -> None:
    app = submit(everything())
    isolate.reply = error

    submit(app, "Second?")

    assert app.error and not app.text and not app.exception


def test_warnings_for_citations_and_missing_papers(isolate) -> None:
    isolate.reply = result(
        answer="No numbers.",
        invalid_citations=[9],
        documents_without_passages=[
            {"document_id": B, "document_name": "beta.pdf"}
        ],
    )

    app = submit(everything())

    shown = texts(app.warning)
    assert "beta" in shown and "match no source" in shown
    assert "cites no source" in shown


def test_unanswered_result_has_no_source_table(isolate) -> None:
    isolate.reply = result(answer=rag.NO_SOURCES_ANSWER, sources=[])

    app = submit(everything())

    assert app.text[0].value == rag.NO_SOURCES_ANSWER
    assert not app.dataframe


def test_repeated_filenames_are_told_apart() -> None:
    labels = questions.paper_labels(
        [d | {"document_name": "same.pdf"} for d in DOCUMENTS]
    )

    assert labels == {A: "same.pdf (aaaaaaaa)", B: "same.pdf (bbbbbbbb)"}


def real_backend(
    monkeypatch: pytest.MonkeyPatch, chunks: dict[str, list[float]]
) -> list[dict]:
    """Use the real answer_question over fake stored chunks.

    ``chunks`` maps a document ID to its passages' distances. Returns the
    passages sent to the fake model.
    """
    documents = [d for d in DOCUMENTS if d["document_id"] in chunks]

    def search(query: str, top_k: int, document_id: str) -> list[dict]:
        found = [
            {"text": f"{document_id[0]} passage {i}",
             "document_id": document_id,
             "document_name": f"{document_id[0]}.pdf", "page_number": i + 1,
             "chunk_index": i, "distance": distance}
            for i, distance in enumerate(chunks[document_id])
        ]
        return sorted(found, key=lambda p: p["distance"])[:top_k]

    monkeypatch.setattr(questions, "answer_question", rag.answer_question)
    monkeypatch.setattr(questions, "list_documents", lambda: documents)
    monkeypatch.setattr(rag, "list_documents", lambda: documents)
    monkeypatch.setattr(rag, "search_documents", search)
    return documents


def fake_client(requests: list, text: str) -> SimpleNamespace:
    def create(**request: object) -> SimpleNamespace:
        requests.append(request)
        message = SimpleNamespace(content=text)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=message, finish_reason="stop")]
        )

    return SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )


def test_all_papers_are_each_represented(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Every passage of A is closer than any of B; B has only two.
    real_backend(
        monkeypatch,
        {A: [0.5, 0.1, 0.3, 0.2, 0.4, 0.6], B: [0.9, 0.8]},
    )
    requests: list[dict] = []

    answer = questions.ask("Findings?", client=fake_client(requests, "None."))

    sources = answer["uncited"]
    assert [s["reference"] for s in sources] == [1, 2, 3, 4, 5, 6]
    assert [s["document_id"] for s in sources] == [A] * 4 + [B] * 2
    assert [s["document_name"] for s in sources] == ["a.pdf"] * 4 + [
        "b.pdf"
    ] * 2
    # Closest first within each paper, with metadata kept.
    assert [s["distance"] for s in sources] == [0.1, 0.2, 0.3, 0.4, 0.8, 0.9]
    assert [s["page_number"] for s in sources] == [2, 4, 3, 5, 2, 1]
    content = requests[0]["messages"][1]["content"]
    assert len(requests) == 1
    assert content.count(" passage ") == 6  # Nothing repeated.
    assert answer["searched"] == [] and not answer["papers_without_passages"]


def test_citations_with_the_real_backend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_backend(monkeypatch, {A: [0.1], B: [0.2]})

    answer = questions.ask(
        "Fees?", client=fake_client([], "Rose [2], also [7].")
    )

    assert [s["document_id"] for s in answer["cited"]] == [B]
    assert answer["invalid_citations"] == [7]


def test_empty_library_does_not_reach_the_backend(isolate) -> None:
    isolate.documents = []

    with pytest.raises(ValueError, match="library is empty"):
        questions.ask("Findings?")

    assert isolate.calls == []
