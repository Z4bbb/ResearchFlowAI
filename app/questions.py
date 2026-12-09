"""Logic for asking questions about indexed papers. No Streamlit code.

Retrieval and answering are done by ``agent.rag.answer_question``, which sends
the question and the retrieved passages to DeepSeek.
"""

from typing import TypedDict

from openai import OpenAI

from agent.rag import Source, _find_invalid_citations, answer_question
from database.vector_store import DocumentSummary, list_documents

# Passages from each paper when all are searched. Passages are at most 1,000
# characters, so the text sent grows by up to 4,000 characters per paper.
ALL_PAPERS_TOP_K = 4


class Answer(TypedDict):
    """An answer arranged for display."""

    question: str
    searched: list[str]  # Names of the chosen papers; empty means all.
    answer: str
    cited: list[Source]  # Passages the answer cites by number.
    uncited: list[Source]  # Given to the model but not cited.
    invalid_citations: list[int]
    papers_without_passages: list[str]


def paper_labels(documents: list[DocumentSummary]) -> dict[str, str]:
    """A name for each document ID, kept distinct when filenames repeat."""
    names = [d["document_name"] for d in documents]
    return {
        d["document_id"]: (
            d["document_name"]
            if names.count(d["document_name"]) == 1
            else f"{d['document_name']} ({d['document_id'][:8]})"
        )
        for d in documents
    }


def ask(
    question: str,
    selected_ids: list[str] | None = None,
    client: OpenAI | None = None,
) -> Answer:
    """Answer a question from all papers, or from the selected ones.

    Papers are always searched one at a time, so that none is crowded out.
    Searching all takes ``ALL_PAPERS_TOP_K`` passages from each; choosing
    every paper is the same as searching all.

    Args:
        question: What the user wants to know.
        selected_ids: Document IDs to search, or ``None`` for all.
        client: Passed to ``answer_question``; for tests.

    Raises:
        ValueError: The question is blank, no paper is selected or a paper
            is no longer indexed.
        RuntimeError: Searching or the DeepSeek request failed.
    """
    if not question.strip():
        raise ValueError("Type a question first.")
    if selected_ids is not None and not selected_ids:
        raise ValueError("Select at least one paper, or search all papers.")

    labels = paper_labels(list_documents())
    if not labels:
        raise ValueError("The library is empty. Add a PDF first.")
    if selected_ids is not None and set(selected_ids) == set(labels):
        selected_ids = None

    if selected_ids is None:
        retrieval = {"document_ids": list(labels), "top_k": ALL_PAPERS_TOP_K}
    else:
        retrieval = {"document_ids": selected_ids}
    result = answer_question(question.strip(), client=client, **retrieval)

    # With no sources allowed, every cited number is returned. This reuses
    # the backend's rule for what counts as a citation.
    cited = set(_find_invalid_citations(result["answer"], 0))
    return {
        "question": question.strip(),
        "searched": [labels.get(i, i) for i in selected_ids or []],
        "answer": result["answer"],
        "cited": [s for s in result["sources"] if s["reference"] in cited],
        "uncited": [
            s for s in result["sources"] if s["reference"] not in cited
        ],
        "invalid_citations": result["invalid_citations"],
        "papers_without_passages": [
            d["document_name"]
            for d in result.get("documents_without_passages", [])
        ],
    }
