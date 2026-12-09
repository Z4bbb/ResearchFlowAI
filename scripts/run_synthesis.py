"""Compare the two papers whose summaries are saved under data/eval/.

Without --send nothing leaves this computer. With --send, the question and
both papers' text go to the DeepSeek API in one request, and the result is
saved under data/synthesis/ in two new files: the unchecked reply
(synthesis_raw_*.json) and the checked report (synthesis_report_*.json).

    python -m scripts.run_synthesis
    python -m scripts.run_synthesis --send
"""

import argparse
import json
import sys
from pathlib import Path

from agent.cross_synthesis import (
    OUTPUT_DIR,
    CrossSynthesis,
    RawSaveError,
    _load_papers,
    synthesize,
    write_new_json,
)
from agent.rag import RAGError
from database.vector_store import DEFAULT_DB_PATH

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
SUMMARY_FILES = (
    "summary_teachers_privatization.json",
    "summary_street_vendors.json",
)
DEFAULT_QUESTION = (
    "What do these papers say about government regulation of economic "
    "activity?"
)
WARNING = (
    "Nothing below is verified. Citations show where to look, not that the "
    "claim is supported. The saved street-vendor summary has known errors."
)
COMPARISON_MEANINGS = {
    "agreement_found": "Agreement found",
    "no_agreement_found": "No agreement found (the papers are comparable)",
    "not_comparable": "Not comparable (different questions or populations)",
    "insufficient_evidence": "Insufficient evidence to compare",
    "not_assessed": "Not assessed (see notes)",
}


def render(result: CrossSynthesis) -> str:
    """Format a concise report. Full summaries stay in the saved file only."""
    sources = {s["reference"]: s for s in result["sources"]}
    names = {s["document_id"]: s["document_name"] for s in result["sources"]}
    used: set[int] = set()

    def cite(references: list[int]) -> str:
        used.update(references)
        return " ".join(
            f"[{n}, p.{sources[n]['page_number']}]" for n in references
        ) or "(no citation)"

    comparison, evidence = result["comparison"], result["evidence"]
    lines = [
        WARNING,
        "\n1. QUESTION AND COMPARISON",
        f"  Question: {result['question']}",
        f"  {COMPARISON_MEANINGS[comparison['status']]}",
        f"  {comparison['explanation']} {cite(comparison['references'])}",
        "\n2. RELEVANCE OF EACH PAPER",
    ]
    for paper in result["papers"]:
        lines.append(
            f"  {paper['document_name']}: {paper['addresses']}. "
            f"{paper['explanation']} {cite(paper['references'])}"
        )
        lines += [
            f"    - {f['statement']} {cite(f['references'])}"
            for f in paper["findings"]
        ]

    def add_groups(group: str) -> None:
        if not result[group]:
            lines.append("  None listed.")
        for item in result[group]:
            lines.append(f"  * {item['description']}")
            for key, label in (
                ("shared_concept", "Shared concept"),
                ("overlap_explanation", "Why it overlaps"),
                ("shared_question", "Shared question"),
            ):
                if key in item:
                    lines.append(f"    {label}: {item[key]}")
            lines.extend(
                f"      {names[s['document_id']]} ({s['context']}): "
                f"{s['statement']} {cite(s['references'])}"
                for s in item["statements"]
            )

    lines.append("\n3. THEMES")
    add_groups("themes")
    lines.append("\n4. AGREEMENTS, DIFFERENCES AND CONFLICTS")
    for group in ("agreements", "differences", "conflicts"):
        lines.append(f" {group.capitalize()}")
        add_groups(group)

    lines.append(
        "\n5. AUTHOR-STATED LIMITATIONS AND FUTURE RESEARCH "
        "(quote found; framing needs review)"
    )
    for gap in result["author_stated_gaps"]:
        lines += [
            f"  * {gap['gap_type']} | {names[gap['document_id']]}: "
            f"{gap['gap']}",
            f"    \"{gap['quote']}\" {cite([gap['reference']])}",
            f"    Why explicit (model's view): {gap['why_explicit']}",
        ]
    if not result["author_stated_gaps"]:
        lines.append("  None listed.")

    lines.append(
        "\n6. SUGGESTED RESEARCH DIRECTIONS (not stated by the authors)"
    )
    for direction in result["research_directions"]:
        lines += [
            f"  * {direction['question']}",
            f"    Follows because: {direction['rationale']}",
        ]
        lines += [
            f"      {names[b['document_id']]}: {b['finding']} "
            f"{cite(b['references'])}"
            for b in direction["basis"]
        ]
    if not result["research_directions"]:
        lines.append("  None listed.")

    lines += [
        "\n7. EVIDENCE LIMITATIONS AND SOURCES",
        f"  Evidence for the question: {evidence['status']}. "
        f"{evidence['explanation']} {cite(evidence['references'])}",
        "  Only the selected papers were considered. Code checks form and "
        "citation numbers, not truth.",
    ]
    lines += [f"  NOTE: {note}" for note in result["notes"]]
    lines.append(f"  Rejected by code checks: {len(result['rejected'])}")
    for entry in result["rejected"]:
        original = json.dumps(entry["item"], ensure_ascii=False)
        lines.append(f"    {entry['category']}: {entry['reason']}")
        lines.append(f"      NOT ACCEPTED, as the model sent it: {original}")
    lines.append("  Sources cited above:")
    lines += [
        f"    [{n}] {sources[n]['document_name']}, p.{sources[n]['page_number']}"
        for n in sorted(used)
    ]
    if result["raw_response_file"]:
        lines.append(f"\nRaw reply: {result['raw_response_file']}")
    return "\n".join(lines)


def save(result: CrossSynthesis, folder: Path = OUTPUT_DIR) -> Path:
    """Write the checked report to a new file."""
    return write_new_json(folder, "synthesis_report", result)


def main() -> None:
    """Check the inputs, and send them only when asked."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--question", default=DEFAULT_QUESTION)
    parser.add_argument("--send", action="store_true")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    try:
        summaries = [
            json.loads(
                (DATA_DIR / "eval" / name).read_text(encoding="utf-8")
            )
            for name in SUMMARY_FILES
        ]
        if not args.send:
            papers = _load_papers(summaries, db_path=DEFAULT_DB_PATH)
            for paper in papers.values():
                size = sum(len(p["text"]) for p in paper["passages"])
                print(
                    f"{paper['summary']['document_name']}: "
                    f"{len(paper['passages'])} passages, {size:,} characters"
                )
            print(f"Question: {args.question}")
            print("Dry run: nothing was sent. Add --send to make one request.")
            return
        result = synthesize(args.question, summaries)
    except RawSaveError as error:
        if error.record is not None:
            # The only copy left, so show it.
            print("UNSAVED RAW REPLY:\n" + json.dumps(error.record, indent=2))
        sys.exit(f"Error: {error}")
    except (OSError, ValueError, RAGError) as error:
        sys.exit(f"Error: {error}")

    try:
        path = save(result)  # Save first, so a display problem loses nothing.
    except (OSError, ValueError) as error:
        sys.exit(
            f"Error: the report was not saved: {error}\nThe raw reply is in "
            f"{result['raw_response_file']}"
        )
    print(render(result))
    print(f"\nSaved: {path}")


if __name__ == "__main__":
    main()
