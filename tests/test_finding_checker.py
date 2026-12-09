"""Tests for agent.finding_checker, with a fake model and a temporary database.

They test what is sent and how replies are recorded. A fake model cannot show
whether the real one judges a finding correctly.
"""

import json
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import httpx2
import openai
import pytest

from agent import checker, rag
from agent.finding_checker import check_findings, prepare_findings
from database.vector_store import add_documents
from scripts import check_findings as script

# Small made-up copies of the shapes in the two real papers.
TEXTS = {
    "vendors": [  # References 1-4.
        "Mohammad mia knows that he is in a non-hawking zone.",
        "Paan sellers: the licences were last issued in 1992.",
        "None of these people are aware of the hawking zones.",
        "A new scheme has been pending for over a year.",
    ],
    "teachers": [  # References 5-7.
        "The teachers want amendments before privatization.",
        "Accountability will be increased in private institutions.",
        "Unrelated closing text about the journal.",
    ],
}
ZONES = "All vendors are unaware of the hawking zones."  # Overgeneralised.
EXPECTS = "Teachers expected privatization to increase accountability."
PENDING = "A new scheme has been pending for over a year."  # Supported.
AMEND = "Teachers want amendments before privatization."  # Supported.


@pytest.fixture(autouse=True)
def isolate(monkeypatch: pytest.MonkeyPatch) -> None:
    """Never read .env, build a real client or see real credentials."""

    def forbidden(*args: object, **kwargs: object) -> None:
        pytest.fail("A real client must not be created.")

    monkeypatch.setattr(checker, "load_dotenv", lambda *a, **k: None)
    monkeypatch.setattr(rag, "OpenAI", forbidden)
    for name in ("DEEPSEEK_API_KEY", "DEEPSEEK_BASE_URL", "DEEPSEEK_MODEL"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture(scope="module")
def db(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """One read-only database for the file, to limit open file handles."""
    path = tmp_path_factory.mktemp("findings") / "chroma"
    for document_id, texts in TEXTS.items():
        add_documents(
            [
                {
                    "document_id": document_id,
                    "document_name": f"{document_id}.pdf",
                    "page_number": 1,
                    "chunk_index": index,
                    "text": text,
                    "embedding": [1.0, 0.0, 0.0],
                }
                for index, text in enumerate(texts)
            ],
            db_path=path,
        )
    return path


def finding(statement: str, *references: int) -> dict:
    return {"statement": statement, "references": list(references)}


def make_synthesis(vendors: list | None = None) -> dict:
    summaries, start = [], 1
    for document_id, texts in TEXTS.items():
        summaries.append(
            {
                "document_id": document_id,
                "document_name": f"{document_id}.pdf",
                "sections": {
                    key: "SUMMARY TEXT, NOT EVIDENCE"
                    for key in checker.SECTIONS
                },
                "sources": [
                    {
                        "reference": start + index,
                        "document_id": document_id,
                        "document_name": f"{document_id}.pdf",
                        "page_number": 1,
                        "chunk_index": index,
                    }
                    for index in range(len(texts))
                ],
            }
        )
        start += len(texts)
    if vendors is None:
        vendors = [finding(ZONES, 3), finding(PENDING, 4)]
    return {
        "question": "Q?",
        "summaries": summaries,
        "papers": [
            {"document_id": "vendors", "findings": vendors},
            {
                "document_id": "teachers",
                "findings": [finding(EXPECTS, 6), finding(AMEND, 5)],
            },
        ],
    }


def answer(verdicts: dict[str, str]) -> str:
    return json.dumps(
        {
            "results": [
                {"id": key, "verdict": value, "explanation": "Because.",
                 "quote": ""}
                for key, value in verdicts.items()
            ]
        }
    )


ALL = {
    "P1-F1": "partly_supported",
    "P1-F2": "supported",
    "P2-F1": "not_supported",
    "P2-F2": "supported",
}


class FakeClient:
    def __init__(self, *replies: object) -> None:
        self.replies = list(replies)
        self.requests: list[dict] = []
        self.chat = SimpleNamespace(
            completions=SimpleNamespace(create=self._create)
        )

    def _create(self, **request: object) -> SimpleNamespace:
        self.requests.append(request)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        message = SimpleNamespace(content=reply)
        choice = SimpleNamespace(message=message, finish_reason="stop")
        return SimpleNamespace(choices=[choice])

    def items(self) -> dict[str, dict]:
        content = self.requests[0]["messages"][1]["content"]
        data = json.loads(content.split("\n", 1)[1])
        return {item["id"]: item for item in data["items"]}


def references(passages: list[dict]) -> list[int]:
    return [passage["reference"] for passage in passages]


def test_verdicts_flag_problems_and_not_positive_controls(db: Path) -> None:
    report = check_findings(
        make_synthesis(), client=FakeClient(answer(ALL)), db_path=db
    )

    assert {c["finding_id"]: c["flagged"] for c in report["checks"]} == {
        "P1-F1": True,
        "P1-F2": False,
        "P2-F1": True,
        "P2-F2": False,
    }
    assert all(c["needs_review"] for c in report["checks"])
    assert report["complete"] is True and report["errors"] == []
    assert report["verdict_scope"] == "source_support_only"


@pytest.mark.parametrize(
    "verdict", ["partly_supported", "not_supported", "needs_context"]
)
def test_every_doubtful_verdict_is_flagged(db: Path, verdict: str) -> None:
    client = FakeClient(answer(ALL | {"P1-F2": verdict}))

    report = check_findings(make_synthesis(), client=client, db_path=db)

    assert report["checks"][1]["flagged"] is True


def test_findings_are_kept_and_the_report_is_not_changed(db: Path) -> None:
    synthesis = make_synthesis()
    original = deepcopy(synthesis)

    report = check_findings(
        synthesis, client=FakeClient(answer(ALL)), db_path=db
    )

    assert synthesis == original
    assert [(c["sentence"], c["references"]) for c in report["checks"]] == [
        (ZONES, [3]),
        (PENDING, [4]),
        (EXPECTS, [6]),
        (AMEND, [5]),
    ]


def test_request_holds_stored_passages_not_summaries(db: Path) -> None:
    client = FakeClient(answer(ALL))

    check_findings(make_synthesis(), client=client, db_path=db)

    zones = client.items()["P1-F1"]
    assert zones["sentence"] == ZONES
    assert zones["section"] == "Finding about one paper"
    assert references(zones["cited_passages"]) == [3]
    assert references(zones["context_passages"]) == [2, 4]
    assert zones["cited_passages"][0]["text"] == TEXTS["vendors"][2]
    # Context never crosses into the other paper.
    expects = client.items()["P2-F1"]
    assert references(expects["context_passages"]) == [5, 7]
    assert "SUMMARY TEXT" not in json.dumps(client.requests[0]["messages"])


@pytest.mark.parametrize("bad", [[], [99], [5], [3, 5]])
def test_unusable_citations_are_flagged_and_not_sent(
    db: Path, bad: list
) -> None:
    synthesis = make_synthesis(vendors=[finding(ZONES, *bad)])
    client = FakeClient(answer({"P2-F1": "supported", "P2-F2": "supported"}))

    report = check_findings(synthesis, client=client, db_path=db)

    first = report["checks"][0]
    assert first["references"] == bad and first["sentence"] == ZONES
    assert (first["verdict"], first["checked_by"]) == ("needs_context", "code")
    assert first["flagged"] is True and first["cited_evidence"] == []
    assert list(client.items()) == ["P2-F1", "P2-F2"]


@pytest.mark.parametrize(
    "reply",
    [
        "not json",
        answer({"P9-F9": "supported"}),
        openai.APITimeoutError(httpx2.Request("POST", "https://test")),
    ],
)
def test_unchecked_findings_stay_flagged(db: Path, reply: object) -> None:
    report = check_findings(
        make_synthesis(), client=FakeClient(reply), db_path=db
    )

    assert [c["verdict"] for c in report["checks"]] == [None] * 4
    assert all(c["flagged"] for c in report["checks"])
    assert report["complete"] is False and report["errors"]


@pytest.mark.parametrize(
    "damage",
    [
        lambda s: s.pop("papers"),
        lambda s: s["papers"][0].update(document_id="other"),
        lambda s: s["papers"].append(s["papers"][0]),
        lambda s: s["papers"][0]["findings"][0].update(references=["3"]),
        lambda s: s["summaries"][0]["sources"][0].update(page_number=2),
    ],
)
def test_malformed_or_mismatched_report_is_refused(db: Path, damage) -> None:
    synthesis = make_synthesis()
    damage(synthesis)

    with pytest.raises(ValueError):
        prepare_findings(synthesis, db_path=db)


def test_script_dry_run_sends_and_saves_nothing(
    db: Path, tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    path = tmp_path / "synthesis_report_x.json"
    path.write_text(json.dumps(make_synthesis()), encoding="utf-8")

    script.main([str(path)], db_path=db)

    assert "4 to send in 1 request(s)" in capsys.readouterr().out
    assert list(tmp_path.glob("finding_check_*")) == []


def test_script_saves_a_new_file_and_leaves_the_report(
    db: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture,
) -> None:
    path = tmp_path / "synthesis_report_x.json"
    path.write_text(json.dumps(make_synthesis()), encoding="utf-8")
    before = path.read_bytes()
    monkeypatch.setattr(
        checker, "_create_client", lambda: FakeClient(answer(ALL))
    )

    script.main([str(path), "--send"], db_path=db)
    script.main([str(path), "--send"], db_path=db)

    assert path.read_bytes() == before
    saved = list(tmp_path.glob("finding_check_*.json"))
    assert len(saved) == 2
    record = json.loads(saved[0].read_text(encoding="utf-8"))
    assert record["synthesis_file"] == path.name
    assert len(record["synthesis_sha256"]) == 64
    assert "Flagged: 2 of 4 findings" in capsys.readouterr().out
