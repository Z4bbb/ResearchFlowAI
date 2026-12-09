"""Tests for agent.checker, with a fake model and temporary databases."""

import json
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import httpx2
import openai
import pytest

from agent import checker, rag
from agent.checker import BATCH_SIZE, check_summary
from agent.synthesis import NOT_STATED, SECTIONS, PaperSummary
from database.vector_store import add_documents, get_document_chunks
from scripts.evaluate_checker import score

TEXTS = [
    "Context before the claim.",
    "The vendor said ‘my file was lost’ in 1992.",
    "Context after the claim.",
]


@pytest.fixture(autouse=True)
def isolate(monkeypatch: pytest.MonkeyPatch) -> None:
    """Never read .env, build a real client or see real credentials."""

    def forbidden(*args: object, **kwargs: object) -> None:
        pytest.fail("A real client must not be created.")

    monkeypatch.setattr(checker, "load_dotenv", lambda *a, **k: None)
    monkeypatch.setattr(rag, "OpenAI", forbidden)
    for name in ("DEEPSEEK_API_KEY", "DEEPSEEK_BASE_URL", "DEEPSEEK_MODEL"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def db(tmp_path: Path) -> Path:
    path = tmp_path / "chroma"
    add_documents(
        [
            {
                "document_id": "paper",
                "document_name": "paper.pdf",
                "page_number": 1,
                "chunk_index": index,
                "text": text,
                "embedding": [1.0, 0.0, 0.0],
            }
            for index, text in enumerate(TEXTS)
        ],
        db_path=path,
    )
    return path


def make_summary(db: Path, count: int = 2, extra: str = "") -> PaperSummary:
    text = " ".join(f"Claim number {n} [2]." for n in range(1, count + 1))
    return {
        "document_id": "paper",
        "document_name": "paper.pdf",
        "sections": {key: NOT_STATED for key in SECTIONS}
        | {"key_findings": f"{text} {extra}".strip()},
        "sources": [
            {
                "reference": number,
                "document_id": "paper",
                "document_name": "paper.pdf",
                "page_number": 1,
                "chunk_index": chunk["chunk_index"],
            }
            for number, chunk in enumerate(
                get_document_chunks("paper", db_path=db), start=1
            )
        ],
        "invalid_citations": [],
        "uncited_sections": [],
    }


def result(item_id: str, **changes: object) -> dict:
    return {
        "id": item_id,
        "verdict": "supported",
        "explanation": "Because.",
        "quote": "said 'my file was lost'",
    } | changes


def answer_all(items: list[dict]) -> str:
    return json.dumps({"results": [result(i["id"]) for i in items]})


class FakeClient:
    """Records requests. Each reply is text, an error or a function."""

    def __init__(self, *replies: object, finish_reason: str = "stop") -> None:
        self.replies = list(replies)
        self.finish_reason = finish_reason
        self.requests: list[dict] = []
        self.chat = SimpleNamespace(
            completions=SimpleNamespace(create=self._create)
        )

    def _create(self, **request: object) -> SimpleNamespace:
        self.requests.append(request)
        reply = self.replies.pop(0) if self.replies else answer_all
        if isinstance(reply, Exception):
            raise reply
        if callable(reply):
            reply = reply(self.items(-1))
        message = SimpleNamespace(content=reply)
        choice = SimpleNamespace(
            message=message, finish_reason=self.finish_reason
        )
        return SimpleNamespace(choices=[choice])

    def items(self, index: int) -> list[dict]:
        content = self.requests[index]["messages"][1]["content"]
        return json.loads(content.split("\n", 1)[1])["items"]


def verdicts(report: dict) -> list[str | None]:
    return [check["verdict"] for check in report["checks"]]


def test_supported_with_verified_quote_still_needs_review(
    db: Path,
) -> None:
    client = FakeClient()

    report = check_summary(make_summary(db), client=client, db_path=db)

    assert verdicts(report) == ["supported", "supported"]
    for check in report["checks"]:
        assert check["checked_by"] == "model"
        assert check["quote_verified"] is True
        assert check["needs_review"] is True
        assert check["explanation"] == "Because."
        assert check["quote"]
    assert report["complete"] is True and report["errors"] == []
    assert report["verdict_scope"] == "source_support_only"
    assert client.requests[0]["response_format"] == {"type": "json_object"}


@pytest.mark.parametrize(
    "verdict",
    ["supported", "partly_supported", "not_supported", "needs_context"],
)
def test_every_model_verdict_needs_review(db: Path, verdict: str) -> None:
    reply = json.dumps({"results": [result("s1", verdict=verdict)]})

    report = check_summary(
        make_summary(db, count=1), client=FakeClient(reply), db_path=db
    )

    [check] = report["checks"]
    assert check["verdict"] == verdict
    assert check["quote_verified"] is True
    assert check["needs_review"] is True


@pytest.mark.parametrize(
    ("options", "mode"),
    [
        ({}, "disabled"),
        ({"thinking": False}, "disabled"),
        ({"thinking": True}, "enabled"),
    ],
)
def test_thinking_setting(db: Path, options: dict, mode: str) -> None:
    client = FakeClient()

    check_summary(
        make_summary(db, count=BATCH_SIZE + 1),
        client=client,
        db_path=db,
        **options,
    )

    assert [r["extra_body"] for r in client.requests] == [
        {"thinking": {"type": mode}}
    ] * 2


def test_thinking_changes_nothing_else_in_the_request(db: Path) -> None:
    off, on = FakeClient(), FakeClient()

    check_summary(make_summary(db), client=off, db_path=db)
    check_summary(make_summary(db), client=on, db_path=db, thinking=True)

    [first], [second] = off.requests, on.requests
    first.pop("extra_body")
    second.pop("extra_body")
    assert first == second


def test_request_keeps_cited_and_context_apart(db: Path) -> None:
    client = FakeClient()

    check_summary(make_summary(db), client=client, db_path=db)

    first, second = client.items(0)
    assert [p["reference"] for p in first["cited_passages"]] == [2]
    assert [p["reference"] for p in first["context_passages"]] == [1, 3]
    assert second["previous_sentence"] == first["sentence"]
    system = client.requests[0]["messages"][0]["content"]
    assert "json" in system.lower() and "untrusted" in system


def test_sentences_are_batched(db: Path) -> None:
    client = FakeClient()

    report = check_summary(
        make_summary(db, count=BATCH_SIZE * 2 + 1), client=client, db_path=db
    )

    sizes = [len(client.items(n)) for n in range(len(client.requests))]
    assert sizes == [BATCH_SIZE, BATCH_SIZE, 1]
    assert report["complete"] is True


def test_uncited_sentences_are_not_sent(db: Path) -> None:
    client = FakeClient()

    report = check_summary(
        make_summary(db, count=1, extra="No citation here."),
        client=client,
        db_path=db,
    )

    assert len(client.items(0)) == 1
    assert report["checks"][1]["verdict"] == "needs_context"
    assert report["checks"][1]["checked_by"] == "code"


def test_nothing_to_send_makes_no_request(db: Path) -> None:
    client = FakeClient()

    check_summary(make_summary(db, count=0), client=client, db_path=db)

    assert client.requests == []


@pytest.mark.parametrize(
    "quote",
    ["Context before the claim.", "Words that are nowhere at all.", ""],
)
def test_unverified_quote_keeps_verdict_but_needs_review(
    db: Path, quote: str
) -> None:
    reply = json.dumps({"results": [result("s1", quote=quote)]})

    report = check_summary(
        make_summary(db, count=1), client=FakeClient(reply), db_path=db
    )

    [check] = report["checks"]
    assert check["verdict"] == "supported"
    assert check["quote_verified"] is False
    assert check["needs_review"] is True


@pytest.mark.parametrize(
    "second",
    [
        [],
        [result("s2"), result("s2", verdict="not_supported")],
        [result("s2", verdict="Supported")],
        [result("s2", verdict=None)],
        [result("s2", explanation=" ")],
        [result("s2", quote=7)],
        [result("s99")],
        [result(["s2"])],
        ["not an object"],
    ],
)
def test_bad_result_never_becomes_a_verdict(db: Path, second: list) -> None:
    reply = json.dumps({"results": [result("s1"), *second]})

    report = check_summary(
        make_summary(db), client=FakeClient(reply), db_path=db
    )

    assert verdicts(report) == ["supported", None]
    assert report["checks"][1]["checked_by"] == "not_checked"
    assert report["checks"][1]["needs_review"] is True
    assert report["complete"] is False
    assert report["errors"]


@pytest.mark.parametrize(
    "reply", ["not json", "[]", "{}", '{"results": "all supported"}', "null"]
)
def test_unreadable_reply_leaves_batch_unchecked_and_continues(
    db: Path, reply: str
) -> None:
    client = FakeClient(reply)

    report = check_summary(
        make_summary(db, count=BATCH_SIZE + 1), client=client, db_path=db
    )

    assert verdicts(report) == [None] * BATCH_SIZE + ["supported"]
    assert report["complete"] is False


def test_cut_off_reply_is_unchecked(db: Path) -> None:
    client = FakeClient(finish_reason="length")

    report = check_summary(make_summary(db), client=client, db_path=db)

    assert verdicts(report) == [None, None]


def test_failed_request_keeps_earlier_checks(db: Path) -> None:
    error = openai.APITimeoutError(httpx2.Request("POST", "https://test"))
    client = FakeClient(answer_all, error)

    report = check_summary(
        make_summary(db, count=BATCH_SIZE * 3), client=client, db_path=db
    )

    assert verdicts(report) == (
        ["supported"] * BATCH_SIZE + [None] * BATCH_SIZE * 2
    )
    assert len(client.requests) == 2
    assert "timed out" in report["errors"][0]


def test_missing_key(db: Path) -> None:
    with pytest.raises(rag.RAGError, match="DEEPSEEK_API_KEY"):
        check_summary(make_summary(db), db_path=db)


def test_summary_and_document_are_not_changed(db: Path) -> None:
    summary = make_summary(db)
    original = deepcopy(summary)

    check_summary(summary, client=FakeClient(), db_path=db)

    assert summary == original
    stored = get_document_chunks("paper", db_path=db)
    assert [chunk["text"] for chunk in stored] == TEXTS


def test_scoring_does_not_count_unchecked_as_flagged() -> None:
    def check(sentence: str, verdict: str | None) -> dict:
        return {
            "sentence": sentence,
            "verdict": verdict,
            "quote_verified": False,
            "explanation": "",
            "checked_by": "model" if verdict else "not_checked",
        }

    def error(number: int, sentence: str, present: bool) -> dict:
        return {
            "id": number,
            "scoring": "should_flag",
            "error_present_in_current_summary": present,
            "current_summary_sentences": [{"sentence": sentence}],
        }

    report = {
        "checks": [
            check("a", "not_supported"),
            check("b", None),
            check("c", "supported"),
            check("d", "needs_context"),
        ]
    }
    errors = {
        "labels": [error(1, "a", True), error(2, "b", True),
                   error(3, "c", False)]
    }
    controls = {
        "correct_controls": [
            {"id": "C1", "sentence": "c", "arithmetic_checked": False},
            {"id": "C2", "sentence": "d"},
        ]
    }

    scored = score(report, errors, controls)

    assert (scored["known_errors"], scored["known_errors_flagged"]) == (2, 1)
    assert scored["known_errors_unchecked"] == 1
    assert (scored["controls_accepted"], scored["controls_flagged"]) == (1, 1)
    assert scored["sentences_unchecked"] == 1
    assert "arithmetic not checked" in scored["control_items"][0]["note"]
