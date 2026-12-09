"""Check each finding in a cross-paper synthesis report against its citations.

The evidence is the stored text of the indexed PDFs. The saved summaries are
used only to map reference numbers to stored chunks; their text is never sent.
The findings and their passages go to the DeepSeek API, through the same checker
as summary sentences. A verdict is a model's opinion about support in the
source. It is not proof that the source is right.

Only each paper's findings are covered, not comparison explanations, themes or
research directions.
"""

from pathlib import Path
from typing import TypedDict

from openai import OpenAI

from agent.checker import run_checks
from agent.synthesis import _remove_overlap
from agent.verification import (
    VERDICT_SCOPE,
    SentenceCheck,
    _gather_evidence,
    _validate_sources,
)
from database.vector_store import DEFAULT_DB_PATH

SECTION_LABEL = "Finding about one paper"


class FindingCheck(SentenceCheck):
    """A sentence check for one finding. ``sentence`` is the finding as is."""

    finding_id: str  # For example "P2-F1": second paper, first finding.
    document_id: str
    document_name: str
    flagged: bool  # Anything not judged "supported", including unchecked.


class FindingReport(TypedDict):
    """Check results, kept apart from the synthesis report."""

    question: str
    checks: list[FindingCheck]
    complete: bool
    verdict_scope: str
    thinking: bool
    errors: list[str]


def prepare_findings(
    synthesis: dict, db_path: str | Path = DEFAULT_DB_PATH
) -> list[FindingCheck]:
    """Attach each finding's passages. No model is called.

    A finding with no citation, or with any citation that is not a passage of
    its own paper, is marked ``needs_context`` by code and is not to be sent.
    The synthesis report is not changed.

    Raises:
        ValueError: The report is malformed or does not match the database.
    """
    try:
        papers = {}
        for number, summary in enumerate(synthesis["summaries"], start=1):
            chunks, by_reference = _validate_sources(summary, db_path)
            citable = {
                reference
                for reference, text in zip(by_reference, _remove_overlap(chunks))
                if text.strip()
            }
            papers[summary["document_id"]] = (
                f"P{number}",
                summary["document_name"],
                by_reference,
                citable,
            )

        checks: list[FindingCheck] = []
        seen: set[str] = set()
        for paper in synthesis["papers"]:
            document_id = paper["document_id"]
            if document_id not in papers or document_id in seen:
                raise ValueError("A paper entry is unknown or repeated.")
            seen.add(document_id)
            key, name, by_reference, citable = papers[document_id]

            for number, finding in enumerate(paper["findings"], start=1):
                statement = finding["statement"]
                references = list(finding["references"])
                if not isinstance(statement, str) or not all(
                    type(r) is int for r in references
                ):
                    raise ValueError("A finding is malformed.")

                invalid = [r for r in references if r not in citable]
                usable = bool(references) and not invalid
                cited, context = _gather_evidence(
                    references if usable else [], by_reference
                )
                if usable:
                    explanation = "Not yet checked against its evidence."
                elif invalid:
                    explanation = "A citation is not a passage of this paper."
                else:
                    explanation = "The finding has no citation."

                checks.append(
                    {
                        "finding_id": f"{key}-F{number}",
                        "document_id": document_id,
                        "document_name": name,
                        "section": SECTION_LABEL,
                        "sentence": statement,
                        "previous_sentence": "",
                        "references": references,
                        "invalid_references": [str(r) for r in invalid],
                        "verdict": None if usable else "needs_context",
                        "explanation": explanation,
                        "checked_by": "not_checked" if usable else "code",
                        "quote": "",
                        "quote_verified": False,
                        "needs_review": True,
                        "flagged": True,
                        "cited_evidence": cited,
                        "context_evidence": context,
                    }
                )
    except (KeyError, TypeError) as error:
        raise ValueError(
            f"The synthesis report is missing or has a malformed field: {error}"
        ) from None
    return checks


def check_findings(
    synthesis: dict,
    client: OpenAI | None = None,
    db_path: str | Path = DEFAULT_DB_PATH,
    thinking: bool = False,
) -> FindingReport:
    """Check every finding in a synthesis report.

    Every finding appears in the result with its original text and citations,
    and every check keeps ``needs_review``.

    Args:
        synthesis: A synthesis report, as saved by ``run_synthesis``.
        client: An OpenAI-compatible client. One is created from ``.env``
            if omitted.
        db_path: Folder that holds the database.
        thinking: Use DeepSeek's thinking mode. Slower and costs more.

    Raises:
        ValueError: The report is malformed or does not match the database.
        RAGError: The API key is missing.
    """
    checks = prepare_findings(synthesis, db_path=db_path)
    pending = {
        c["finding_id"]: c for c in checks if c["checked_by"] == "not_checked"
    }
    errors = run_checks(pending, client, thinking)

    for check in checks:
        check["flagged"] = check["verdict"] != "supported"

    return {
        "question": synthesis.get("question", ""),
        "checks": checks,
        "complete": all(c["checked_by"] != "not_checked" for c in checks),
        "verdict_scope": VERDICT_SCOPE,
        "thinking": thinking,
        "errors": errors,
    }
