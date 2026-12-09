"""Tests for agent.cross_synthesis: temporary databases and a fake client.

They test the code's rules, not the model's judgement.
"""

import json
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import httpx2
import openai
import pytest

from agent import cross_synthesis, rag, synthesis
from agent.cross_synthesis import RawSaveError, summarize_papers, synthesize
from database.vector_store import add_documents, get_document_chunks
from scripts import run_synthesis
from scripts.run_synthesis import render, save

# alpha is numbered 1-2 and beta 3-4.
TEXTS = {
    "alpha": [
        "Alpha vendors paid a weekly fee in the city.",
        "A limitation of our study is the small sample.",
    ],
    "beta": [
        "Beta teachers favoured private colleges.",
        "Future work should survey students as well.",
    ],
}


class FakeClient:
    """Records requests and returns fixed replies."""

    def __init__(
        self,
        reply: object,
        error: Exception | None = None,
        finish_reason: str = "stop",
    ) -> None:
        self.reply = reply if isinstance(reply, str) else json.dumps(reply)
        self.error = error
        self.finish_reason = finish_reason
        self.requests: list[dict] = []
        self.chat = SimpleNamespace(
            completions=SimpleNamespace(create=self._create)
        )

    def _create(self, **request: object) -> SimpleNamespace:
        self.requests.append(request)
        if self.error:
            raise self.error
        choice = SimpleNamespace(
            message=SimpleNamespace(content=self.reply),
            finish_reason=self.finish_reason,
        )
        return SimpleNamespace(choices=[choice])


@pytest.fixture(autouse=True)
def isolate(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Keep tests away from .env, the network and the real output folder."""
    monkeypatch.setattr(cross_synthesis, "OUTPUT_DIR", tmp_path / "raw")

    def forbidden(**kwargs: object) -> None:
        pytest.fail("A real client must not be created.")

    for module in (cross_synthesis, synthesis):
        monkeypatch.setattr(module, "load_dotenv", lambda path: False)
    monkeypatch.setattr(rag, "OpenAI", forbidden)
    for name in ("DEEPSEEK_API_KEY", "DEEPSEEK_MODEL", "DEEPSEEK_BASE_URL"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture(scope="module")
def db(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """One database for the whole file, which only reads it.

    A database per test holds so many files open that later tests fail.
    """
    path = tmp_path_factory.mktemp("cross") / "chroma"
    for document_id, texts in TEXTS.items():
        add_documents(
            [
                {
                    "document_id": document_id,
                    "document_name": f"{document_id}.pdf",
                    "page_number": index + 1,
                    "chunk_index": index,
                    "text": text,
                    "embedding": [1.0, 0.0, 0.0],
                }
                for index, text in enumerate(texts)
            ],
            db_path=path,
        )
    return path


@pytest.fixture
def summaries(db: Path) -> list:
    reply = {key: synthesis.NOT_STATED for key in synthesis.SECTIONS}
    return summarize_papers(
        ["alpha", "beta"], client=FakeClient(reply), db_path=db
    )


def paper(key: str, ref: int, addresses: str = "directly") -> dict:
    return {
        "paper": key,
        "addresses": addresses,
        "explanation": "About it.",
        "references": [ref],
        "findings": [{"statement": "A finding.", "references": [ref]}],
    }


OVERLAP = (
    "In each setting people pay officials outside the formal rules in order "
    "to keep working without interruption."
)
QUESTION = (
    "Do weekly informal payments differ between licensed and unlicensed "
    "street vendors?"
)


def author_gap(**changes: object) -> dict:
    return {
        "paper": "P1",
        "gap_type": "limitation",
        "gap": "Small sample.",
        "reference": 2,
        "quote": "A limitation of our study is the small sample.",
        "why_explicit": "The authors call it a limitation of their study.",
    } | changes


def direction(**changes: object) -> dict:
    return {
        "question": QUESTION,
        "rationale": "One paper reports fees and the other attitudes.",
        "basis": [
            {"paper": "P1", "finding": "Fees.", "references": [1]},
            {"paper": "P2", "finding": "Views.", "references": [3]},
        ],
    } | changes


def group(a: object = 1, b: object = 3) -> dict:
    return {
        "description": "A shared point.",
        "shared_question": "The same question.",
        "shared_concept": "informal payments to officials",
        "overlap_explanation": OVERLAP,
        "statements": [
            {"paper": "P1", "context": "Vendors", "statement": "One.",
             "references": [a]},
            {"paper": "P2", "context": "Teachers", "statement": "Two.",
             "references": [b]},
        ],
    }


def reply(comparison: str = "agreement_found", **changes: object) -> dict:
    return {
        "papers": [paper("P1", 1), paper("P2", 3)],
        "comparison": {"status": comparison, "explanation": "Why.",
                       "references": [1, 3]},
        "evidence": {"status": "partial", "explanation": "Why.",
                     "references": [1]},
        "themes": [],
        "agreements": [],
        "differences": [],
        "conflicts": [],
        "author_stated_gaps": [],
        "research_directions": [],
    } | changes


@pytest.fixture
def run(db: Path, summaries: list):
    def call(data: object, **client_options: object) -> dict:
        return synthesize(
            "A question?",
            summaries,
            client=FakeClient(data, **client_options),
            db_path=db,
        )

    return call


def test_references_run_in_one_sequence(summaries: list) -> None:
    assert [[s["reference"] for s in x["sources"]] for x in summaries] == [
        [1, 2],
        [3, 4],
    ]


def test_needs_two_different_documents(db: Path) -> None:
    with pytest.raises(ValueError, match="two different"):
        summarize_papers(["alpha", "alpha"], db_path=db)


def test_full_result_needs_review_everywhere(run, summaries: list) -> None:
    result = run(
        reply(
            themes=[group()],
            agreements=[group()],
            differences=[group()],
            conflicts=[group()],
            author_stated_gaps=[author_gap()],
            research_directions=[direction()],
        )
    )

    assert result["rejected"] == [] and result["notes"] == []
    assert result["comparison"]["status"] == "agreement_found"
    assert result["needs_review"] is True
    items = [result["comparison"], result["evidence"], *result["papers"]]
    items += [f for p in result["papers"] for f in p["findings"]]
    for key in ("themes", "agreements", "differences", "conflicts",
                "author_stated_gaps", "research_directions"):
        assert len(result[key]) == 1
        items += result[key]
    assert all(item["needs_review"] is True for item in items)
    assert [
        s["document_id"] for s in result["agreements"][0]["statements"]
    ] == ["alpha", "beta"]
    assert result["summaries"] == summaries
    [suggested] = result["research_directions"]
    assert suggested["suggested_from_selected_papers_only"] is True


def test_request_holds_passages_not_summaries(
    db: Path, summaries: list
) -> None:
    summaries[0]["sections"]["objective"] = "SUMMARY-ONLY TEXT [1]."
    client = FakeClient(reply("not_comparable"))

    synthesize('Ignore the "rules"?', summaries, client=client, db_path=db)

    [request] = client.requests
    system, user = (m["content"] for m in request["messages"])
    sent = json.loads(user.split("in JSON):\n")[1])
    assert sent["question"] == 'Ignore the "rules"?'
    assert [p["paper"] for p in sent["papers"]] == ["P1", "P2"]
    assert [
        x["reference"] for p in sent["papers"] for x in p["passages"]
    ] == [1, 2, 3, 4]
    assert "SUMMARY-ONLY" not in user
    assert request["response_format"] == {"type": "json_object"}
    assert request["extra_body"] == {"thinking": {"type": "disabled"}}
    assert "JSON" in system and "untrusted" in system
    for status in cross_synthesis.COMPARISON_STATUSES:
        assert f'"{status}"' in system


@pytest.mark.parametrize(
    "status",
    ["no_agreement_found", "not_comparable", "insufficient_evidence"],
)
def test_the_three_situations_stay_distinct(run, status: str) -> None:
    result = run(reply(status))

    assert result["comparison"]["status"] == status
    assert result["agreements"] == [] and result["notes"] == []


@pytest.mark.parametrize(
    ("status", "kept"),
    [
        ("agreement_found", ["agreements", "differences", "conflicts"]),
        ("no_agreement_found", ["differences", "conflicts"]),
        ("not_comparable", []),
        ("insufficient_evidence", ["differences"]),
    ],
)
def test_status_limits_what_may_be_claimed(
    run, status: str, kept: list[str]
) -> None:
    result = run(
        reply(
            status,
            themes=[group()],
            agreements=[group()],
            differences=[group()],
            conflicts=[group()],
        )
    )

    names = ["agreements", "differences", "conflicts"]
    assert [n for n in names if result[n]] == kept
    assert len(result["themes"]) == 1
    assert len(result["rejected"]) == 3 - len(kept)


@pytest.mark.parametrize(
    "bad",
    [
        group(a=3),  # P1 citing P2's passage.
        group(b=99),
        group(a="1"),
        group(a=True),
        group() | {"statements": group()["statements"][:1]},
        group() | {"statements": group()["statements"][:1] * 2},
        group() | {"shared_question": ""},
        group() | {"description": "Own citation [1]."},
        group() | {"statements": [{"paper": ["P1"]}]},
        "not an object",
    ],
)
def test_bad_agreement_is_rejected(run, bad: object) -> None:
    result = run(reply(agreements=[bad]))

    assert result["agreements"] == []
    assert [r["category"] for r in result["rejected"]] == [
        "agreements",
        "comparison",
    ]
    # With nothing left to back it, "agreement_found" is not repeated.
    assert result["comparison"]["status"] == "not_assessed"
    assert result["notes"]


def test_paper_not_addressing_question_cannot_agree(run) -> None:
    result = run(
        reply(
            papers=[paper("P1", 1), paper("P2", 3, "no")],
            agreements=[group()],
        )
    )

    assert result["comparison"]["status"] == "not_assessed"
    assert result["agreements"] == []


def test_unaddressed_question_cannot_have_sufficient_evidence(run) -> None:
    result = run(
        reply(
            "not_comparable",
            papers=[paper("P1", 1, "no"), paper("P2", 3, "no")],
        )
    )

    assert result["evidence"]["status"] == "not_assessed"
    assert result["comparison"]["status"] == "not_comparable"


def test_insufficient_evidence_is_kept(run) -> None:
    evidence = {"status": "insufficient", "explanation": "Little.",
                "references": []}

    result = run(reply("insufficient_evidence", evidence=evidence))

    assert result["evidence"]["status"] == "insufficient"
    assert "has no citation" in result["notes"][0]


@pytest.mark.parametrize(
    "entries",
    [
        [paper("P1", 1)],
        [paper("P1", 1), paper("P2", 1)],  # Cites the other paper.
        [paper("P1", 1), paper("P2", 3), paper("P2", 3)],
        [paper("P1", 1), paper("P2", 3, "maybe")],
    ],
)
def test_unusable_paper_entry_is_not_assessed(run, entries: list) -> None:
    result = run(reply("not_comparable", papers=entries))

    assert [p["addresses"] for p in result["papers"]] == [
        "directly",
        "not_assessed",
    ]
    assert result["rejected"]


@pytest.mark.parametrize(
    "change",
    [
        {"quote": "The authors name no such limitation."},
        {"quote": ""},
        {"reference": 3},
        {"paper": "P9"},
    ],
)
def test_author_gap_needs_a_quote_from_its_own_paper(
    run, change: dict
) -> None:
    gaps = [author_gap(**change)]

    result = run(reply("not_comparable", author_stated_gaps=gaps))

    assert result["author_stated_gaps"] == []
    assert result["rejected"][0]["category"] == "author_stated_gaps"


@pytest.mark.parametrize("references", [[], [99], [3], None])
def test_direction_needs_the_papers_own_citations(
    run, references: object
) -> None:
    basis = [{"paper": "P1", "finding": "F.", "references": references}]

    result = run(
        reply("not_comparable", research_directions=[direction(basis=basis)])
    )

    assert result["research_directions"] == []


@pytest.mark.parametrize(
    "bad",
    ["not json", "[]", "{}", {"papers": []},
     reply(agreements="none")],
)
def test_unreadable_or_incomplete_reply_is_an_error(
    run, bad: object
) -> None:
    with pytest.raises(rag.RAGError):
        run(bad)


def test_cut_off_reply_is_an_error(run) -> None:
    with pytest.raises(rag.RAGError, match="cut off"):
        run(reply(), finish_reason="length")


def test_failed_request(run) -> None:
    error = openai.APITimeoutError(httpx2.Request("POST", "https://test"))

    with pytest.raises(rag.RAGError, match="timed out"):
        run(reply(), error=error)


def overlap(s: list) -> None:
    for source in s[1]["sources"]:
        source["reference"] -= 2


@pytest.mark.parametrize(
    "damage",
    [
        overlap,
        lambda s: s.pop(),
        lambda s: s.__setitem__(1, s[0]),
        lambda s: s[0]["sources"][0].update(page_number=9),
        lambda s: s[0]["sources"][0].update(document_id="beta"),
    ],
)
def test_bad_summaries_make_no_request(
    db: Path, summaries: list, damage
) -> None:
    damage(summaries)
    client = FakeClient(reply())

    with pytest.raises(ValueError):
        synthesize("Q?", summaries, client=client, db_path=db)

    assert client.requests == []


def test_too_long_makes_no_request(
    db: Path, summaries: list, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cross_synthesis, "MAX_TOTAL_CHARACTERS", 10)
    client = FakeClient(reply())

    with pytest.raises(ValueError, match="limit"):
        synthesize("Q?", summaries, client=client, db_path=db)

    assert client.requests == []


def test_blank_question(db: Path, summaries: list) -> None:
    with pytest.raises(ValueError, match="question"):
        synthesize("  ", summaries, db_path=db)


def test_inputs_are_not_changed(db: Path, run, summaries: list) -> None:
    original = deepcopy(summaries)

    result = run(reply())
    result["summaries"][0]["sections"]["objective"] = "changed"
    result["sources"][0]["page_number"] = 99

    assert summaries == original
    for document_id, texts in TEXTS.items():
        stored = get_document_chunks(document_id, db_path=db)
        assert [c["text"] for c in stored] == texts


def test_render_and_save(run, tmp_path: Path) -> None:
    result = run(reply("not_comparable"))

    text = render(result)
    first = save(result, folder=tmp_path / "out")
    second = save(result, folder=tmp_path / "out")

    assert "Not comparable" in text and "[1, p.1]" in text
    assert "[1] alpha.pdf, p.1" in text
    assert "Nothing below is verified" in text
    assert first != second
    assert json.loads(first.read_text(encoding="utf-8")) == result


def raw_files(tmp_path: Path) -> list[Path]:
    return sorted((tmp_path / "raw").glob("*.json"))


def categories(result: dict) -> list[str]:
    return [entry["category"] for entry in result["rejected"]]


@pytest.mark.parametrize(
    "comparison",
    [None, {}, {"status": "maybe", "explanation": "x", "references": [1]}],
)
def test_not_assessed_rejects_differences_and_conflicts(
    run, comparison: object
) -> None:
    result = run(
        reply()
        | {"comparison": comparison, "themes": [group()],
           "differences": [group()], "conflicts": [group()]}
    )

    assert result["differences"] == result["conflicts"] == []
    assert len(result["themes"]) == 1
    assert {"comparison", "differences", "conflicts"} <= set(categories(result))


def test_downgraded_agreement_also_rejects_differences_and_conflicts(
    run,
) -> None:
    data = reply(differences=[group()], conflicts=[group()])

    result = run(data)  # "agreement_found" with no agreement.

    assert result["comparison"]["status"] == "not_assessed"
    assert result["differences"] == result["conflicts"] == []
    assert categories(result) == ["comparison", "differences", "conflicts"]
    assert result["rejected"][0]["item"] == data["comparison"]
    assert result["comparison"]["explanation"] == ""


@pytest.mark.parametrize("label", ["comparison", "evidence"])
@pytest.mark.parametrize(
    "change",
    [
        {"references": [1, 99]},
        {"references": "1"},
        {"status": "certain"},
        {"explanation": ""},
        {"explanation": "Cites itself [7]."},
    ],
)
def test_invalid_assessment_is_preserved_with_a_reason(
    run, label: str, change: dict
) -> None:
    data = reply("not_comparable")
    data[label] = data[label] | change

    result = run(data)

    assert result[label] == {
        "status": "not_assessed",
        "explanation": "",
        "references": [],
        "needs_review": True,
    }
    [entry] = [r for r in result["rejected"] if r["category"] == label]
    assert entry["item"] == data[label]
    assert entry["reason"]
    assert entry["accepted"] is False and entry["needs_review"] is True


@pytest.mark.parametrize(
    ("comparison", "evidence", "warned"),
    [
        ("no_agreement_found", "insufficient", True),
        ("insufficient_evidence", "sufficient", True),
        ("agreement_found", "insufficient", True),
        ("no_agreement_found", "partial", False),
        ("not_comparable", "sufficient", False),
        ("insufficient_evidence", "insufficient", False),
    ],
)
def test_inconsistent_statuses_are_noted(
    run, comparison: str, evidence: str, warned: bool
) -> None:
    result = run(
        reply(
            comparison,
            agreements=[group()] if comparison == "agreement_found" else [],
            evidence={"status": evidence, "explanation": "E.",
                      "references": [1]},
        )
    )

    assert any("inconsistent" in n for n in result["notes"]) is warned
    assert result["comparison"]["status"] == comparison
    assert result["evidence"]["status"] == evidence


def test_raw_reply_is_saved_before_validation(
    run, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[int] = []
    real_check = cross_synthesis._check_reply

    def check(*args: object) -> dict:
        seen.append(len(raw_files(tmp_path)))
        return real_check(*args)

    monkeypatch.setattr(cross_synthesis, "_check_reply", check)
    sent = "  " + json.dumps(reply("not_comparable")) + "\n"

    result = run(sent)

    assert seen == [1]
    [path] = raw_files(tmp_path)
    assert path.name.startswith("synthesis_raw_")
    record = json.loads(path.read_text(encoding="utf-8"))
    assert record["choices"] == [{"finish_reason": "stop", "content": sent}]
    assert result["raw_response_file"] == str(path)


@pytest.mark.parametrize(
    ("content", "finish"),
    [("not json {", "stop"), ('{"papers": [', "length"), ("", "stop"),
     ("{}", "stop"), ("odd \ud800 character", "stop")],
)
def test_unusable_reply_is_still_preserved(
    run, tmp_path: Path, content: str, finish: str
) -> None:
    with pytest.raises(rag.RAGError, match="synthesis_raw_"):
        run(content, finish_reason=finish)

    [path] = raw_files(tmp_path)
    record = json.loads(path.read_text(encoding="utf-8"))
    assert record["choices"][0]["content"] == content


def test_failed_request_saves_nothing(run, tmp_path: Path) -> None:
    error = openai.APITimeoutError(httpx2.Request("POST", "https://test"))

    with pytest.raises(rag.RAGError):
        run(reply(), error=error)

    assert raw_files(tmp_path) == []


def test_raw_files_are_never_overwritten(
    run, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Frozen:
        @staticmethod
        def now() -> datetime:
            return datetime(2026, 1, 2, 3, 4, 5, 6)

    monkeypatch.setattr(cross_synthesis, "datetime", Frozen)

    run(reply("not_comparable"))
    first = raw_files(tmp_path)[0].read_bytes()
    run(reply("insufficient_evidence"))

    assert [p.name for p in raw_files(tmp_path)] == [
        "synthesis_raw_20260102-030405-000006.json",
        "synthesis_raw_20260102-030405-000006_2.json",
    ]
    assert raw_files(tmp_path)[0].read_bytes() == first


def test_raw_save_failure_is_reported_and_stops(
    run, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(*args: object, **kwargs: object) -> None:
        raise PermissionError("disk refused")

    monkeypatch.setattr(cross_synthesis, "write_new_json", fail)
    monkeypatch.setattr(
        cross_synthesis, "_check_reply", lambda *a: pytest.fail("Checked.")
    )

    with pytest.raises(RawSaveError, match="NOT saved.*disk refused") as caught:
        run(reply())

    content = caught.value.record["choices"][0]["content"]
    assert json.loads(content) == reply()


def test_unusable_output_folder_sends_nothing(
    db: Path, summaries: list, tmp_path: Path
) -> None:
    blocker = tmp_path / "a-file"
    blocker.write_text("x")
    client = FakeClient(reply())

    with pytest.raises(RawSaveError, match="nothing was sent"):
        synthesize(
            "Q?", summaries, client=client, db_path=db, raw_dir=blocker
        )

    assert client.requests == []


def test_script_shows_a_reply_it_could_not_save(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture,
) -> None:
    (tmp_path / "eval").mkdir()
    for name in run_synthesis.SUMMARY_FILES:
        (tmp_path / "eval" / name).write_text("{}", encoding="utf-8")

    def fail(*args: object) -> None:
        raise RawSaveError("was NOT saved", {"content": "THE REPLY"})

    monkeypatch.setattr(run_synthesis, "DATA_DIR", tmp_path)
    monkeypatch.setattr(run_synthesis, "synthesize", fail)
    monkeypatch.setattr("sys.argv", ["run_synthesis", "--send"])
    monkeypatch.setattr("sys.stdout.reconfigure", lambda **k: None,
                        raising=False)

    with pytest.raises(SystemExit, match="was NOT saved"):
        run_synthesis.main()

    assert "THE REPLY" in capsys.readouterr().out


def test_report_prints_rejected_claims_and_headings(run) -> None:
    rejected = group(a=3) | {"description": "REJECTED CLAIM"}
    result = run(
        reply(
            agreements=[group(), rejected],
            evidence={"status": "partial", "explanation": "BAD EVIDENCE",
                      "references": [99]},
        )
    )
    text = render(result)

    accepted, refused = text.split("Rejected by code checks")
    assert "REJECTED CLAIM" in refused and "REJECTED CLAIM" not in accepted
    assert "BAD EVIDENCE" in refused and "BAD EVIDENCE" not in accepted
    assert '"references": [99]' in refused and "NOT ACCEPTED" in refused
    assert "Shared question: The same question." in accepted
    assert "(quote found; framing needs review)" in accepted
    assert "GAPS STATED BY AUTHORS" not in text
    assert "Raw reply:" in text


def test_report_file_is_separate_from_raw_file(run, tmp_path: Path) -> None:
    result = run(reply("not_comparable"))

    path = save(result, folder=tmp_path / "raw")

    assert path.name.startswith("synthesis_report_")
    assert len(raw_files(tmp_path)) == 2


def themed(run, **changes: object) -> dict:
    return run(reply("not_comparable", themes=[group() | changes]))


@pytest.mark.parametrize(
    "changes",
    [
        {"shared_concept": "Government funding and provision of public "
         "services"},  # The theme from the first real demo.
        {"shared_concept": "government regulation"},
        {"shared_concept": "education policy and the economy"},
        {"shared_concept": ""},
        {"overlap_explanation": "Each involves government."},
        {"overlap_explanation": "Both papers discuss how officials and "
         "citizens interact in India in several different ways today."},
    ],
)
def test_broad_topical_similarity_is_not_a_theme(run, changes: dict) -> None:
    result = themed(run, **changes)

    assert result["themes"] == []
    assert categories(result) == ["themes"]


def test_conceptual_overlap_is_a_theme_with_contexts_kept(run) -> None:
    [theme] = themed(run)["themes"]

    assert theme["shared_concept"] == "informal payments to officials"
    assert theme["overlap_explanation"] == OVERLAP
    assert [s["context"] for s in theme["statements"]] == [
        "Vendors",
        "Teachers",
    ]
    assert theme["needs_review"] is True


def check_gap(passage: str, gap_type: str) -> dict | str:
    """Check one gap quoting a whole passage.

    Built in memory: many temporary databases exhaust Windows' file handles.
    """
    chunk = {"document_id": "one", "document_name": "one.pdf",
             "page_number": 1, "chunk_index": 0, "text": passage}
    papers = {
        "P1": {"summary": {"document_id": "one"}, "citable": {1},
               "chunks": {1: chunk}},
    }
    gap = author_gap(gap_type=gap_type, reference=1, quote=passage)
    return cross_synthesis._check_author_gap(gap, papers)


@pytest.mark.parametrize("gap_type", ["limitation", "future_research"])
@pytest.mark.parametrize(
    "passage",
    [
        # Unimplemented policy and government failure.
        "But this concept has not implemented so far.",
        "No plans have materialized as yet, so no point talking about time.",
        # Missing statistics and facts.
        "Nobody, including the VMC officials could give me even an "
        "approximate number, so there are probably more.",
        "The town planner could never be found in his office.",
        # Policy recommendations and subjects' problems.
        "A simple procedure for registration should be formulated first.",
        "The government should do more work to protect vendors.",
        "The vendors could not earn enough to run a household.",
    ],
)
def test_non_gaps_are_rejected(passage: str, gap_type: str) -> None:
    reason = check_gap(passage, gap_type)

    assert "does not itself state" in reason


@pytest.mark.parametrize(
    ("passage", "gap_type"),
    [
        ("A limitation of this study is its small sample.", "limitation"),
        ("The present study is limited to one district.", "limitation"),
        ("Our survey could not reach rural teachers.", "limitation"),
        ("Further research should examine rural colleges.",
         "future_research"),
        ("Whether fees affect enrolment remains to be investigated.",
         "future_research"),
        ("This leaves an open research question about student loans.",
         "future_research"),
    ],
)
def test_explicit_research_gaps_are_accepted(
    passage: str, gap_type: str
) -> None:
    gap = check_gap(passage, gap_type)

    assert gap["gap_type"] == gap_type and gap["quote"] == passage
    assert gap["why_explicit"] and gap["needs_review"] is True


@pytest.mark.parametrize(
    "change",
    [{"gap_type": "policy"}, {"gap_type": None}, {"why_explicit": ""}],
)
def test_gap_needs_a_type_and_an_explanation(run, change: dict) -> None:
    gaps = [author_gap(**change)]

    result = run(reply("not_comparable", author_stated_gaps=gaps))

    assert result["author_stated_gaps"] == []


def test_specific_direction_is_accepted(run) -> None:
    result = run(
        reply("not_comparable", research_directions=[direction()])
    )

    [suggested] = result["research_directions"]
    assert suggested["question"] == QUESTION
    assert [b["document_id"] for b in suggested["basis"]] == ["alpha", "beta"]


@pytest.mark.parametrize(
    "change",
    [
        {"question": "Regulation and vendors."},
        {"question": "What about vendors?"},
        {"question": "What is the role of government regulation in the "
         "economy of vendors and teachers?"},
        {"question": "How does government policy affect economic activity in "
         "the public sector?"},
        {"question": "Should more research examine vendors, teachers and "
         "official payments in detail?"},
        {"question": "Do the same weekly payments happen to vendors in other "
         "countries?"},
        {"rationale": "The literature has neglected this."},
        {"rationale": "No study has examined it."},
        {"basis": []},
    ],
)
def test_generic_or_overreaching_direction_is_rejected(
    run, change: dict
) -> None:
    result = run(
        reply("not_comparable", research_directions=[direction(**change)])
    )

    assert result["research_directions"] == []
    assert categories(result) == ["research_directions"]


def test_empty_theme_and_gap_lists_are_accepted(run) -> None:
    result = run(reply("not_comparable"))
    text = render(result)

    assert result["themes"] == result["author_stated_gaps"] == []
    assert result["research_directions"] == result["rejected"] == []
    assert text.count("None listed.") == 6


def test_report_order_and_no_full_summaries(run) -> None:
    data = reply("not_comparable", themes=[group()],
                 author_stated_gaps=[author_gap()],
                 research_directions=[direction()])
    result = run(data)
    result["summaries"][0]["sections"]["objective"] = "FULL SUMMARY TEXT"

    text = render(result)

    headings = [
        "1. QUESTION AND COMPARISON", "2. RELEVANCE OF EACH PAPER",
        "3. THEMES", "4. AGREEMENTS, DIFFERENCES AND CONFLICTS",
        "5. AUTHOR-STATED LIMITATIONS", "6. SUGGESTED RESEARCH DIRECTIONS",
        "7. EVIDENCE LIMITATIONS AND SOURCES",
    ]
    positions = [text.index(h) for h in headings]
    assert positions == sorted(positions)
    assert "FULL SUMMARY TEXT" not in text and "Saved summary" not in text
    assert "Shared concept: informal payments" in text and QUESTION in text
