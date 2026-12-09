"""Decide what Analyze Research needs to run, and find saved results.

No Streamlit code and no requests: only reading.
"""

import json
from pathlib import Path

from app import insights, matrix


def saved_analyses(folder: Path | None = None) -> tuple[list[dict], int]:
    """Successful comparisons on disk, newest first.

    Returns:
        Entries with ``path``, ``saved_at`` and ``analysis``, and how many
        files could not be read.
    """
    folder = insights.INSIGHTS_DIR if folder is None else folder
    entries, unreadable = [], 0
    for path in sorted(folder.glob("insights_*.json"), reverse=True):
        try:
            analysis = json.loads(path.read_text(encoding="utf-8"))
            if not (
                isinstance(analysis["question"], str)
                and analysis["synthesis"]["summaries"]
                and all(p["document_id"] and p["document_name"]
                        for p in analysis["papers"])
            ):
                raise ValueError("incomplete")
        except (OSError, ValueError, KeyError, TypeError):
            unreadable += 1
            continue
        # insights_YYYYMMDD-HHMMSS-ffffff.json
        stamp = path.stem.removeprefix("insights_")
        saved_at = (
            f"{stamp[:4]}-{stamp[4:6]}-{stamp[6:8]} "
            f"{stamp[9:11]}:{stamp[11:13]}"
        )
        entries.append(
            {"path": path, "saved_at": saved_at, "analysis": analysis}
        )
    return entries, unreadable


def saved_comparison(question: str, document_ids: list[str]) -> dict | None:
    """A saved comparison that still fits this question and these papers.

    Every paper's summary must still be the current one, so a comparison made
    from other text is never reused.
    """
    for entry in saved_analyses()[0]:
        analysis = entry["analysis"]
        papers = analysis["papers"]
        if (
            analysis["question"] == question
            and sorted(p["document_id"] for p in papers)
            == sorted(document_ids)
            and all(
                p["summary"]
                and p["summary"] == matrix.cached_summary(p["document_id"])
                for p in papers
            )
        ):
            return entry
    return None


def request_estimate(
    question: str, document_ids: list[str], compare: bool
) -> str:
    """Say what pressing Analyze Research may send."""
    if not document_ids:
        return "Select at least one paper."
    if len(document_ids) < 2 or not compare:
        reason = (
            "Comparison needs two or more papers."
            if len(document_ids) < 2
            else "Comparison is switched off."
        )
        return f"Up to 1 external AI request (the answer). {reason}"
    if question and saved_comparison(question, document_ids):
        return (
            "Up to 1 external AI request (the answer). A saved comparison for "
            "these inputs will be reused."
        )
    missing = sum(matrix.cached_summary(i) is None for i in document_ids)
    return (
        f"Up to {missing + 2} external AI request(s): the answer, {missing} "
        "paper summary(ies) not yet saved, and one comparison."
    )
