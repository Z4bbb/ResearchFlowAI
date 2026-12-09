"""Run the evidence checker on a saved summary and score it against labels.

This makes real DeepSeek requests. Each run is saved to a new file under
data/eval/; nothing is overwritten.

    python -m scripts.evaluate_checker --runs 3 [--thinking]
"""

import argparse
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

from agent.checker import BATCH_SIZE, check_summary
from agent.verification import EvidenceReport

EVAL_DIR = Path(__file__).resolve().parent.parent / "data" / "eval"
SUMMARY_FILE = "summary_street_vendors.json"
ERRORS_FILE = "labels_street_vendors.json"
CONTROLS_FILE = "labels_street_vendors_controls.json"


def score(report: EvidenceReport, errors: dict, controls: dict) -> dict:
    """Compare a report with the two label files."""
    checks = {check["sentence"]: check for check in report["checks"]}

    def item(label_id: str, sentence: str) -> dict:
        check = checks[sentence]
        return {
            "id": label_id,
            "sentence": sentence,
            "verdict": check["verdict"],
            "quote_verified": check["quote_verified"],
            "explanation": check["explanation"],
        }

    known, unscored = [], []
    for label in errors["labels"]:
        scored = (
            label["scoring"] == "should_flag"
            and label["error_present_in_current_summary"]
        )
        for current in label["current_summary_sentences"]:
            entry = item(f"E{label['id']}", current["sentence"])
            (known if scored else unscored).append(entry)

    correct = []
    for control in controls["correct_controls"]:
        entry = item(control["id"], control["sentence"])
        if control.get("arithmetic_checked") is False:
            entry["note"] = "Source support only; arithmetic not checked."
        correct.append(entry)

    return {
        "known_errors": len(known),
        "known_errors_flagged": sum(
            e["verdict"] not in (None, "supported") for e in known
        ),
        "known_errors_unchecked": sum(e["verdict"] is None for e in known),
        "controls": len(correct),
        "controls_accepted": sum(
            c["verdict"] == "supported" for c in correct
        ),
        "controls_flagged": sum(
            c["verdict"] not in (None, "supported") for c in correct
        ),
        "controls_unchecked": sum(c["verdict"] is None for c in correct),
        "sentences": len(report["checks"]),
        "sentences_unchecked": sum(
            c["checked_by"] == "not_checked" for c in report["checks"]
        ),
        "known_error_items": known,
        "control_items": correct,
        "unscored_items": unscored,
    }


def main() -> None:
    """Check the saved summary, save each run and print the results."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--thinking", action="store_true")
    args = parser.parse_args()
    mode = "thinking-on" if args.thinking else "thinking-off"
    sys.stdout.reconfigure(encoding="utf-8")

    summary_bytes = (EVAL_DIR / SUMMARY_FILE).read_bytes()
    summary = json.loads(summary_bytes)
    errors, controls = (
        json.loads((EVAL_DIR / name).read_text(encoding="utf-8"))
        for name in (ERRORS_FILE, CONTROLS_FILE)
    )
    # Labels only mean something for the exact summary they were written for.
    digest = hashlib.sha256(summary_bytes).hexdigest()
    for labels in (errors, controls):
        if labels["summary_sha256"] != digest:
            sys.exit("A label file was written for a different summary.")

    for run in range(1, args.runs + 1):
        report = check_summary(summary, thinking=args.thinking)
        result = score(report, errors, controls)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        path = EVAL_DIR / f"checker_run_{stamp}_{mode}_{run}.json"
        saved = {
            "summary_sha256": digest,
            "settings": {"thinking": args.thinking, "batch_size": BATCH_SIZE},
            "labels_human_confirmed": (
                errors["human_confirmed"] and controls["human_confirmed"]
            ),
            "score": result,
            "report": report,
        }
        with path.open("x", encoding="utf-8") as file:  # Never overwrites.
            json.dump(saved, file, ensure_ascii=False, indent=2)

        print(f"\n===== Run {run}: {path.name}")
        for key, value in result.items():
            if not key.endswith("_items"):
                print(f"{key}: {value}")
        for group in ("known_error_items", "control_items", "unscored_items"):
            print(f"-- {group}")
            for entry in result[group]:
                print(
                    f"{entry['id']} | {entry['verdict']} | quote verified: "
                    f"{entry['quote_verified']} | {entry['explanation']}"
                )
        print("errors:", report["errors"])


if __name__ == "__main__":
    main()
