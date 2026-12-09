"""Logic for Research Insights. No Streamlit or plotting code.

It reuses cached paper summaries (``app.matrix``), the cross-paper synthesis
(``agent.cross_synthesis``) and the finding checker (``agent.finding_checker``).
Nothing is added to what those return: every graph node and relationship is a
validated synthesis item. None of it is verified.
"""

import json
import math
import re
from copy import deepcopy
from itertools import combinations
from pathlib import Path
from typing import TypedDict

from openai import OpenAI

from agent.checker import BATCH_SIZE
from agent.cross_synthesis import (
    MAX_TOTAL_CHARACTERS,
    CrossSynthesis,
    synthesize,
    write_new_json,
)
from agent.finding_checker import check_findings, prepare_findings
from agent.synthesis import NOT_STATED, SECTIONS, _is_not_stated, _remove_overlap
from app.matrix import PaperResult
from database.vector_store import DEFAULT_DB_PATH, get_document_chunks

# New files only. Kept apart from the evaluation data in data/synthesis/.
INSIGHTS_DIR = Path(__file__).resolve().parent.parent / "data" / "insights"
DEFAULT_QUESTION = (
    "What themes, agreements, differences, and research gaps exist across "
    "these papers?"
)
UNKNOWN = "Not stated or no summary"
UNCLASSIFIED = "Stated, but names no listed method"
# A method is counted only when the summary names it.
METHODS = {
    "Survey or questionnaire": r"\bsurveys?\b|\bquestionnaires?\b",
    "Interviews": r"\binterview(s|ed|ing)?\b",
    "Case study": r"\bcase[- ]stud(y|ies)\b",
    "Experiment": r"\bexperiment(s|al)?\b",
    "Observation": r"\bobservations?\b|\bobserved\b",
    "Literature review": r"\bliterature review\b|\breview of (the )?literature\b",
}
# Synthesis group -> (relationship type, how it reads).
PAIR_RELATIONS = {
    "agreements": ("agreement", "Supports (agreement)"),
    "differences": ("difference", "Differs from"),
    "conflicts": ("conflict", "Contradicts"),
}


class Analysis(TypedDict):
    """One run of Research Insights."""

    question: str
    papers: list[dict]  # document_id, document_name, summary, error
    synthesis: CrossSynthesis | None
    error: str  # Why there is no synthesis.


def check_selection(
    question: str,
    document_ids: list[str],
    db_path: str | Path = DEFAULT_DB_PATH,
) -> None:
    """Reject, before anything is sent, what synthesis would refuse.

    Raises:
        ValueError: Blank question, fewer than two papers, an unknown paper
            or too much text.
    """
    if not question.strip():
        raise ValueError("Type a research question first.")
    if len(set(document_ids)) < 2:
        raise ValueError("Select at least two papers.")
    length = 0
    for document_id in set(document_ids):
        chunks = get_document_chunks(document_id, db_path=db_path)
        if not chunks:
            raise ValueError("A selected paper is no longer indexed.")
        length += sum(len(text) for text in _remove_overlap(chunks))
    if length > MAX_TOTAL_CHARACTERS:
        raise ValueError(
            f"The selected papers have {length:,} characters, over the limit "
            f"of {MAX_TOTAL_CHARACTERS:,}. Select fewer. Nothing was sent."
        )


def numbered_for_synthesis(summaries: list[dict]) -> list[dict]:
    """Copies whose reference numbers run in one sequence across papers.

    Synthesis uses only a summary's source numbers. Section text, whose
    citations use the old numbers, is blanked in these copies.
    """
    copies = []
    offset = 0
    for summary in summaries:
        copy = deepcopy(summary)
        for source in copy["sources"]:
            source["reference"] += offset
        copy["sections"] = {key: NOT_STATED for key in SECTIONS}
        copy["invalid_citations"], copy["uncited_sections"] = [], []
        offset += len(copy["sources"])
        copies.append(copy)
    return copies


def analyze(
    question: str,
    results: list[PaperResult],
    names: dict[str, str],
    client: OpenAI | None = None,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> Analysis:
    """Compare the papers that have a summary, with one request.

    A paper whose summary failed is left out and reported. Errors are
    returned, not raised.
    """
    analysis: Analysis = {
        "question": question.strip(),
        "papers": [
            {
                "document_id": r["document_id"],
                "document_name": names.get(r["document_id"], r["document_id"]),
                "summary": r["summary"],
                "error": r["error"],
            }
            for r in results
        ],
        "synthesis": None,
        "error": "",
    }
    summaries = [r["summary"] for r in results if r["summary"]]
    if len(summaries) < 2:
        analysis["error"] = (
            "Fewer than two papers have a summary, so nothing was compared."
        )
        return analysis
    before = set(INSIGHTS_DIR.glob("synthesis_raw_*.json"))
    try:
        analysis["synthesis"] = synthesize(
            question,
            numbered_for_synthesis(summaries),
            client=client,
            db_path=db_path,
            raw_dir=INSIGHTS_DIR,
        )
    except (OSError, ValueError, RuntimeError) as error:
        analysis["error"] = str(error)
        new = set(INSIGHTS_DIR.glob("synthesis_raw_*.json")) - before
        if new:
            analysis["error"] = _explain_failure(max(new), str(error))
        record = getattr(error, "record", None)
        if record is not None:  # The only copy of a reply that was not saved.
            analysis["error"] += "\n" + json.dumps(record)
    return analysis


def _explain_failure(raw_file: Path, error: str) -> str:
    """Say why a reply that did arrive was not used."""
    try:
        record = json.loads(raw_file.read_text(encoding="utf-8"))
        finished = record["choices"][0]["finish_reason"]
    except (OSError, ValueError, KeyError, IndexError, TypeError):
        finished = None
    cause = {
        "length": "The reply was cut off at the length limit.",
        "stop": "The AI service finished the reply, but it failed validation.",
    }.get(finished, "The reply failed validation.")
    return (
        f"No comparison result is shown. {cause} {error} The raw reply is "
        f"saved as {raw_file.name} in data/insights."
    )


def pending_check_requests(
    synthesis: CrossSynthesis, db_path: str | Path = DEFAULT_DB_PATH
) -> int:
    """How many requests checking the findings would make."""
    checks = prepare_findings(synthesis, db_path=db_path)
    pending = sum(c["checked_by"] == "not_checked" for c in checks)
    return math.ceil(pending / BATCH_SIZE)


def check_evidence(
    synthesis: CrossSynthesis,
    client: OpenAI | None = None,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> dict:
    """Run the existing finding checker, with thinking mode.

    Thinking mode is used because an earlier known error was caught only
    with it on.
    """
    return check_findings(
        synthesis, client=client, db_path=db_path, thinking=True
    )


def save(data: object, prefix: str) -> Path:
    """Keep a result in a new file."""
    return write_new_json(INSIGHTS_DIR, prefix, data)


def build_graph(
    analysis: Analysis, report: dict | None = None
) -> dict[str, list[dict]]:
    """Turn the validated synthesis items into nodes and relationships.

    Rejected items are never read. Each node and edge carries ``evidence``:
    which paper, and which reference numbers.
    """
    synthesis = analysis["synthesis"]
    if synthesis is None:
        return {"nodes": [], "edges": []}
    names = {p["document_id"]: p["document_name"] for p in analysis["papers"]}
    checks = {c["finding_id"]: c for c in report["checks"]} if report else {}
    nodes: list[dict] = []
    edges: list[dict] = []

    def evidence(document_id: str, references: list[int], text: str) -> dict:
        return {
            "document_id": document_id,
            "paper": names[document_id],
            "references": list(references),
            "text": text,
        }

    def node(node_id: str, kind: str, label: str, **extra: object) -> None:
        nodes.append(
            {"id": node_id, "type": kind, "label": label, "details": [],
             "evidence": []} | extra
        )

    def edge(source: str, target: str, kind: str, label: str,
             **extra: object) -> None:
        edges.append(
            {"id": f"E{len(edges) + 1}", "source": source, "target": target,
             "type": kind, "label": label, "details": [],
             "evidence": []} | extra
        )

    # P1, P2... in the same order the synthesis and checker use.
    included = [s["document_id"] for s in synthesis["summaries"]]
    keys = {document_id: f"P{n}" for n, document_id in enumerate(included, 1)}
    relevance = {p["document_id"]: p for p in synthesis["papers"]}
    for document_id in included:
        paper = relevance.get(document_id)
        key = keys[document_id]
        node(
            key, "paper", names[document_id],
            document_id=document_id,
            details=[
                f"Relevance to the question: {paper['addresses']}. "
                f"{paper['explanation']}"
            ] if paper else ["The model's entry for this paper was rejected."],
            evidence=[
                evidence(document_id, paper["references"], "Relevance")
            ] if paper else [],
        )
        findings = paper["findings"] if paper else []
        for number, finding in enumerate(findings, start=1):
            finding_id = f"{key}-F{number}"
            item = evidence(
                document_id, finding["references"], finding["statement"]
            )
            node(
                finding_id, "finding", finding["statement"],
                evidence=[item], check=checks.get(finding_id),
            )
            edge(key, finding_id, "reports", "Reports", evidence=[item])

    for number, theme in enumerate(synthesis["themes"], start=1):
        theme_id = f"T{number}"
        details = [
            f"Shared concept: {theme.get('shared_concept', '')}",
            f"Why it overlaps: {theme.get('overlap_explanation', '')}",
        ]
        items = [
            evidence(s["document_id"], s["references"],
                     f"{s['context']}: {s['statement']}")
            for s in theme["statements"]
        ]
        node(theme_id, "theme", theme["description"], details=details,
             evidence=items)
        for document_id in dict.fromkeys(i["document_id"] for i in items):
            edge(
                keys[document_id], theme_id, "theme", "Shares a theme",
                details=details,
                evidence=[i for i in items if i["document_id"] == document_id],
            )

    for group, (kind, label) in PAIR_RELATIONS.items():
        for item in synthesis[group]:
            statements = [
                evidence(s["document_id"], s["references"],
                         f"{s['context']}: {s['statement']}")
                for s in item["statements"]
            ]
            papers = dict.fromkeys(s["document_id"] for s in statements)
            for first, second in combinations(papers, 2):
                edge(
                    keys[first], keys[second], kind, label,
                    details=[
                        item["description"],
                        f"Shared question: {item.get('shared_question', '')}",
                    ],
                    evidence=[
                        s for s in statements
                        if s["document_id"] in (first, second)
                    ],
                )

    for number, gap in enumerate(synthesis["author_stated_gaps"], start=1):
        gap_id = f"G{number}"
        item = evidence(
            gap["document_id"], [gap["reference"]], f"\"{gap['quote']}\""
        )
        node(
            gap_id, "gap", gap["gap"], evidence=[item],
            details=[f"Author-stated {gap['gap_type']}", gap["why_explicit"]],
        )
        edge(keys[gap["document_id"]], gap_id, "gap",
             "Relates to a research gap (author-stated)", evidence=[item])

    directions = synthesis["research_directions"]
    for number, direction in enumerate(directions, start=1):
        direction_id = f"D{number}"
        items = [
            evidence(b["document_id"], b["references"], b["finding"])
            for b in direction["basis"]
        ]
        details = [
            "Suggested by the model, not stated by the authors.",
            direction["rationale"],
        ]
        node(direction_id, "direction", direction["question"],
             details=details, evidence=items)
        for document_id in dict.fromkeys(i["document_id"] for i in items):
            edge(
                keys[document_id], direction_id, "direction",
                "Basis for a suggested direction", details=details,
                evidence=[i for i in items if i["document_id"] == document_id],
            )

    return {"nodes": nodes, "edges": edges}


def clusters(graph: dict) -> list[list[str]]:
    """Group node IDs that are joined by relationships."""
    parent = {n["id"]: n["id"] for n in graph["nodes"]}

    def root(node_id: str) -> str:
        while parent[node_id] != node_id:
            node_id = parent[node_id]
        return node_id

    for edge in graph["edges"]:
        parent[root(edge["source"])] = root(edge["target"])
    found: dict[str, list[str]] = {}
    for node_id in parent:
        found.setdefault(root(node_id), []).append(node_id)
    return list(found.values())


def layout(graph: dict) -> dict[str, tuple[float, float]]:
    """Place each cluster apart, with other nodes around their papers.

    The positions carry no meaning beyond what is joined.
    """
    kinds = {n["id"]: n["type"] for n in graph["nodes"]}
    neighbours: dict[str, list[str]] = {node_id: [] for node_id in kinds}
    for edge in graph["edges"]:
        neighbours[edge["source"]].append(edge["target"])
        neighbours[edge["target"]].append(edge["source"])

    positions: dict[str, tuple[float, float]] = {}
    left = 0.0
    for cluster in clusters(graph):
        papers = [i for i in cluster if kinds[i] == "paper"]
        radius = 0.0 if len(papers) == 1 else 2.0 + 0.6 * len(papers)
        centre = left + radius + 2.0
        for number, paper in enumerate(papers):
            angle = math.pi + 2 * math.pi * number / len(papers)
            positions[paper] = (
                centre + radius * math.cos(angle),
                radius * math.sin(angle),
            )
        own: dict[str, list[str]] = {}
        shared = []
        for node_id in cluster:
            if kinds[node_id] == "paper":
                continue
            linked = list(dict.fromkeys(neighbours[node_id]))
            if len(linked) == 1:
                own.setdefault(linked[0], []).append(node_id)
            else:
                shared.append((node_id, linked))
        # A paper's own nodes fan out away from the cluster's centre.
        for paper, children in own.items():
            x, y = positions[paper]
            outward = math.atan2(y, x - centre) if radius else -math.pi / 2
            spread = math.pi * (1.1 if radius else 2)
            for number, child in enumerate(children):
                angle = outward + spread * (
                    (number + 0.5) / len(children) - 0.5
                )
                positions[child] = (
                    x + 1.6 * math.cos(angle), y + 1.6 * math.sin(angle)
                )
        for number, (node_id, linked) in enumerate(shared):
            x = sum(positions[i][0] for i in linked) / len(linked)
            y = sum(positions[i][1] for i in linked) / len(linked)
            # Above or below, never on the line between two papers, which
            # would hide one relationship behind another.
            step = (number // 2 + 1) * (-1 if number % 2 else 1)
            positions[node_id] = (x + 0.2 * step, y + 1.4 * step)
        left = centre + radius + 2.0
    return positions


def heatmap(analysis: Analysis) -> tuple[list[str], list[str], list[list[int]]]:
    """Theme names, paper names and 1 where the theme cites that paper."""
    synthesis = analysis["synthesis"]
    if synthesis is None or not synthesis["themes"]:
        return [], [], []
    names = {p["document_id"]: p["document_name"] for p in analysis["papers"]}
    papers = [s["document_id"] for s in synthesis["summaries"]]
    values = [
        [
            int(any(s["document_id"] == p for s in theme["statements"]))
            for p in papers
        ]
        for theme in synthesis["themes"]
    ]
    themes = [
        f"T{n}. {theme['description']}"
        for n, theme in enumerate(synthesis["themes"], start=1)
    ]
    return themes, [names[p] for p in papers], values


def publication_years(analysis: Analysis) -> list[tuple[str, int]]:
    """Papers with a recorded publication year.

    The project does not extract one yet, so this is normally empty. Years
    are never guessed from filenames, file dates or citation text.
    """
    return [
        (p["document_name"], p["publication_year"])
        for p in analysis["papers"]
        if type(p.get("publication_year")) is int
    ]


def methodologies(analysis: Analysis) -> list[dict]:
    """The methods each paper's summary names."""
    rows = []
    for paper in analysis["papers"]:
        summary = paper["summary"]
        text = summary["sections"]["methodology"] if summary else ""
        if not text or _is_not_stated(text):
            found, text = [UNKNOWN], text or NOT_STATED
        else:
            # Skip sentences that say something was not done.
            stated = " ".join(
                sentence
                for sentence in re.split(r"(?<=[.!?\]])\s+", text)
                if not re.search(r"\b(no|not|without)\b", sentence, re.I)
            )
            found = [
                name for name, pattern in METHODS.items()
                if re.search(pattern, stated, re.IGNORECASE)
            ] or [UNCLASSIFIED]
        rows.append(
            {"Paper": paper["document_name"], "Methods": found,
             "Summary says": text}
        )
    return rows


def method_counts(rows: list[dict]) -> dict[str, int]:
    """Papers per method. Empty unless two papers can be classified."""
    known = [r for r in rows if r["Methods"][0] not in (UNKNOWN, UNCLASSIFIED)]
    if len(known) < 2:
        return {}
    counts: dict[str, int] = {}
    for row in rows:
        for method in row["Methods"]:
            counts[method] = counts.get(method, 0) + 1
    return counts


def source_rows(
    analysis: Analysis,
    evidence: list[dict],
    db_path: str | Path = DEFAULT_DB_PATH,
) -> list[dict]:
    """Look up each cited reference and its stored passage text."""
    synthesis = analysis["synthesis"]
    sources = {s["reference"]: s for s in synthesis["sources"]}
    names = {p["document_id"]: p["document_name"] for p in analysis["papers"]}
    passages: dict[str, dict[int, str]] = {}
    rows, seen = [], set()
    for item in evidence:
        for reference in item["references"]:
            source = sources.get(reference)
            if source is None or reference in seen:
                continue
            seen.add(reference)
            document_id = source["document_id"]
            if document_id not in passages:
                passages[document_id] = {
                    c["chunk_index"]: c["text"]
                    for c in get_document_chunks(document_id, db_path=db_path)
                }
            rows.append(
                {
                    "Reference": reference,
                    "Paper": names[document_id],
                    "Page": source["page_number"],
                    "Chunk index": source["chunk_index"],
                    "Passage": passages[document_id].get(
                        source["chunk_index"], "(no longer indexed)"
                    ),
                }
            )
    return rows


def export_json(analysis: Analysis, report: dict | None = None) -> bytes:
    """The analysis as structured JSON. Passage text is not included."""
    synthesis = analysis["synthesis"] or {}
    methods = {r["Paper"]: r["Methods"] for r in methodologies(analysis)}
    check = {"status": "not checked", "results": []}
    if report:
        keys = (
            "finding_id", "document_id", "sentence", "references", "verdict",
            "explanation", "checked_by", "quote", "quote_verified", "flagged",
            "needs_review",
        )
        check = {
            "status": "checked" if report["complete"] else "incomplete",
            "note": "A model's opinion on source support, not proof.",
            "errors": report["errors"],
            "results": [
                {key: result[key] for key in keys}
                for result in report["checks"]
            ],
        }
    data = {
        "research_question": analysis["question"],
        "needs_review": True,
        "error": analysis["error"],
        "selected_papers": [
            {
                "document_id": p["document_id"],
                "document_name": p["document_name"],
                "included": bool(synthesis) and p["summary"] is not None,
                "summary_error": p["error"],
                "methods_named_in_summary": methods[p["document_name"]],
            }
            for p in analysis["papers"]
        ],
        "paper_findings": synthesis.get("papers", []),
        "comparison": synthesis.get("comparison"),
        "evidence_assessment": synthesis.get("evidence"),
        "themes": synthesis.get("themes", []),
        "agreements": synthesis.get("agreements", []),
        "differences": synthesis.get("differences", []),
        "conflicts": synthesis.get("conflicts", []),
        "author_stated_gaps": synthesis.get("author_stated_gaps", []),
        "suggested_research_directions": synthesis.get(
            "research_directions", []
        ),
        "rejected_not_accepted": synthesis.get("rejected", []),
        "notes": synthesis.get("notes", []),
        "sources": synthesis.get("sources", []),
        "relationship_map": build_graph(analysis, report),
        "evidence_check": check,
    }
    return json.dumps(data, ensure_ascii=False, indent=2).encode("utf-8")
