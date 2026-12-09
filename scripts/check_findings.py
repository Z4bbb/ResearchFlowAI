"""Check the findings in a saved synthesis report against the indexed PDFs.

Without --send nothing leaves this computer. With --send, each finding and its
cited and neighbouring passages go to the DeepSeek API. The result is saved in a
new file beside the report (finding_check_*.json). The report is only read.

    python -m scripts.check_findings data/synthesis/synthesis_report_X.json
    python -m scripts.check_findings REPORT --send --thinking
"""

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

from agent.checker import BATCH_SIZE
from agent.cross_synthesis import write_new_json
from agent.finding_checker import FindingReport, check_findings, prepare_findings
from agent.rag import RAGError
from database.vector_store import DEFAULT_DB_PATH

WARNING = (
    "Verdicts are a model's opinion on whether the cited passages say it. They "
    "are not proof, and do not show that the paper or its numbers are right. "
    "Review every finding."
)


def render(result: FindingReport) -> str:
    """List every finding with its verdict, flagged or not."""
    lines = [WARNING]
    for check in result["checks"]:
        mark = "FLAGGED" if check["flagged"] else "not flagged"
        lines += [
            f"\n{check['finding_id']} {check['document_name']} "
            f"{check['references']}",
            f"  {check['sentence']}",
            f"  {mark}: {check['verdict'] or 'not checked'} "
            f"(by {check['checked_by']})",
            f"  {check['explanation']}",
        ]
        if check["quote"]:
            found = "found" if check["quote_verified"] else "NOT FOUND"
            lines.append(
                f"  Quote ({found} in cited passages): {check['quote']}"
            )
    flagged = sum(check["flagged"] for check in result["checks"])
    lines.append(f"\nFlagged: {flagged} of {len(result['checks'])} findings")
    lines += [f"ERROR: {error}" for error in result["errors"]]
    if not result["complete"]:
        lines.append("INCOMPLETE: some findings were not checked.")
    return "\n".join(lines)


def main(argv: list[str] | None = None, db_path: Path = DEFAULT_DB_PATH) -> None:
    """Prepare the findings, and send them only when asked."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--send", action="store_true")
    parser.add_argument("--thinking", action="store_true")
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    try:
        content = args.report.read_bytes()
        synthesis = json.loads(content.decode("utf-8"))
        if not args.send:
            checks = prepare_findings(synthesis, db_path=db_path)
            pending = [c for c in checks if c["checked_by"] == "not_checked"]
            for check in checks:
                print(
                    f"{check['finding_id']} {check['references']} "
                    f"{check['checked_by']}: {check['sentence']}"
                )
            print(
                f"{len(checks)} findings, {len(pending)} to send in "
                f"{math.ceil(len(pending) / BATCH_SIZE)} request(s).\n"
                "Dry run: nothing was sent. Add --send to check them."
            )
            return
        result = check_findings(
            synthesis, db_path=db_path, thinking=args.thinking
        )
    except (OSError, ValueError, RAGError) as error:
        sys.exit(f"Error: {error}")

    record = {
        "synthesis_file": args.report.name,
        "synthesis_sha256": hashlib.sha256(content).hexdigest(),
        **result,
    }
    try:
        path = write_new_json(args.report.parent, "finding_check", record)
    except (OSError, ValueError) as error:
        print(render(result))
        sys.exit(f"Error: the results were not saved: {error}")
    print(render(result))
    print(f"\nSaved: {path}")


if __name__ == "__main__":
    main()
