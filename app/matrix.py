"""Logic for the Literature Review Matrix. No Streamlit code.

Summaries come from ``agent.synthesis.summarize_document``, which sends a
paper's whole stored text to DeepSeek. Each one is saved under
``data/summary_cache/`` and reused, so that it is requested only once.
"""

import csv
import hashlib
import io
import json
import os
from pathlib import Path
from typing import TypedDict

from dotenv import load_dotenv
from openai import OpenAI

from agent.cross_synthesis import write_new_json
from agent.rag import DEFAULT_MODEL, ENV_PATH
from agent.synthesis import (
    NOT_STATED,
    SECTIONS,
    SUMMARY_SYSTEM_PROMPT,
    PaperSummary,
    _is_not_stated,
    summarize_document,
)
from agent.verification import _sentence_citations, _validate_sources
from database.vector_store import DEFAULT_DB_PATH, get_document_chunks

CACHE_DIR = Path(__file__).resolve().parent.parent / "data" / "summary_cache"
COLUMNS = {  # PaperSummary section -> column heading.
    "objective": "Research objective",
    "methodology": "Methodology",
    "population_or_sample": "Population or sample",
    "key_findings": "Key findings",
    "stated_limitations": "Stated limitations",
    "stated_future_research": "Stated future research",
    "authors_recommendations": "Recommendations",
}
assert set(COLUMNS) == set(SECTIONS)


class PaperResult(TypedDict):
    """One selected paper: its summary, or why there is none."""

    document_id: str
    summary: PaperSummary | None
    from_cache: bool
    error: str  # Empty unless there is no summary.
    warning: str  # For example, the summary could not be saved.


def fingerprint(document_id: str, db_path: str | Path = DEFAULT_DB_PATH) -> str:
    """Identify everything a summary was made from.

    It changes if the stored passages, the summary prompt or the model do.

    Raises:
        ValueError: The document is not indexed.
    """
    chunks = get_document_chunks(document_id, db_path=db_path)
    if not chunks:
        raise ValueError("This paper is no longer indexed.")
    load_dotenv(ENV_PATH)  # The model's name may be set there.
    made_from = [
        document_id,
        os.getenv("DEEPSEEK_MODEL") or DEFAULT_MODEL,
        SUMMARY_SYSTEM_PROMPT,
        [
            [c["chunk_index"], c["page_number"], c["document_name"], c["text"]]
            for c in chunks
        ],
    ]
    return hashlib.sha256(json.dumps(made_from).encode("utf-8")).hexdigest()


def cached_summary(
    document_id: str,
    db_path: str | Path = DEFAULT_DB_PATH,
    cache_dir: str | Path | None = None,
) -> PaperSummary | None:
    """Return a saved summary that still matches the paper, if there is one."""
    key = fingerprint(document_id, db_path)
    folder = Path(cache_dir or CACHE_DIR) / document_id
    for path in sorted(folder.glob(f"summary_{key[:16]}_*.json"), reverse=True):
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
            summary = record["summary"]
            if (
                record["fingerprint"] != key
                or summary["document_id"] != document_id
                or not isinstance(summary["invalid_citations"], list)
                or not isinstance(summary["uncited_sections"], list)
            ):
                continue
            _validate_sources(summary, db_path)
        except (OSError, ValueError, KeyError, TypeError):
            continue  # Damaged or out of date: ignored, never overwritten.
        return summary
    return None


def summarize_selected(
    document_id: str,
    client: OpenAI | None = None,
    db_path: str | Path = DEFAULT_DB_PATH,
    cache_dir: str | Path | None = None,
) -> PaperResult:
    """Reuse or generate one paper's summary. Failures are returned.

    References are numbered from 1 within each paper.
    """
    result: PaperResult = {
        "document_id": document_id,
        "summary": None,
        "from_cache": False,
        "error": "",
        "warning": "",
    }
    try:
        saved = cached_summary(document_id, db_path, cache_dir)
        if saved is not None:
            return result | {"summary": saved, "from_cache": True}
        key = fingerprint(document_id, db_path)
        summary = summarize_document(
            document_id, client=client, db_path=db_path
        )
    except (OSError, ValueError, RuntimeError) as error:
        return result | {"error": str(error)}

    try:
        write_new_json(
            Path(cache_dir or CACHE_DIR) / document_id,
            f"summary_{key[:16]}",
            {"fingerprint": key, "summary": summary},
        )
    except (OSError, ValueError) as error:
        result["warning"] = f"The summary was not saved for reuse: {error}"
    return result | {"summary": summary}


def matrix_row(summary: PaperSummary) -> dict[str, str]:
    """One paper's row. Citation numbers stay in the text."""
    return {"Document": summary["document_name"]} | {
        heading: (
            NOT_STATED
            if _is_not_stated(summary["sections"][key])
            else summary["sections"][key]
        )
        for key, heading in COLUMNS.items()
    }


def cited_sources(summary: PaperSummary) -> list[dict]:
    """The sources the summary cites, with the columns citing each."""
    sources = {s["reference"]: s for s in summary["sources"]}
    cited_in: dict[int, list[str]] = {}
    for key, heading in COLUMNS.items():
        references, _ = _sentence_citations(
            summary["sections"][key], set(sources)
        )
        for reference in references:
            cited_in.setdefault(reference, []).append(heading)
    return [
        {
            "Reference": reference,
            "File": sources[reference]["document_name"],
            "Page": sources[reference]["page_number"],
            "Chunk index": sources[reference]["chunk_index"],
            "Cited in": ", ".join(cited_in[reference]),
        }
        for reference in sorted(cited_in)
    ]


def citation_warnings(summary: PaperSummary) -> list[str]:
    """Problems the summarizer found with citations."""
    warnings = []
    if summary["invalid_citations"]:
        listed = ", ".join(summary["invalid_citations"])
        warnings.append(f"Invalid citations: {listed}")
    if summary["uncited_sections"]:
        listed = ", ".join(COLUMNS[k] for k in summary["uncited_sections"])
        warnings.append(f"Statements without a valid citation in: {listed}")
    return warnings


def to_csv(summaries: list[PaperSummary]) -> bytes:
    """The matrix with its sources, one row per paper.

    Encoded with a byte-order mark so that Excel reads it as UTF-8.
    """
    headings = [
        "Document",
        *COLUMNS.values(),
        "Sources",
        "Citation warnings",
        "Document ID",
    ]
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=headings)
    writer.writeheader()
    for summary in summaries:
        row = matrix_row(summary) | {
            "Sources": "\n".join(
                f"[{s['Reference']}] {s['File']}, page {s['Page']}, "
                f"chunk {s['Chunk index']}"
                for s in cited_sources(summary)
            ),
            "Citation warnings": "\n".join(citation_warnings(summary)),
            "Document ID": summary["document_id"],
        }
        writer.writerow({k: _safe_cell(v) for k, v in row.items()})
    return output.getvalue().encode("utf-8-sig")


def _safe_cell(value: str) -> str:
    """Stop a spreadsheet running untrusted text as a formula."""
    if value.startswith(("=", "+", "-", "@", "\t", "\r")):
        return f"'{value}"
    return value
