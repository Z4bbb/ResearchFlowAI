"""Tests for agent.synthesis: temporary databases and a fake client."""

import json
from pathlib import Path
from types import SimpleNamespace

import httpx2
import openai
import pytest

from agent import rag, synthesis
from agent.synthesis import NOT_STATED, summarize_document
from database.vector_store import add_documents, get_document_chunks

FAKE_KEY = "fake-key-for-tests"


def sections(**changes: str) -> dict[str, str]:
    """A complete reply with every section absent unless given."""
    return {key: NOT_STATED for key in synthesis.SECTIONS} | changes


class FakeClient:
    """Records requests and returns a fixed reply."""

    def __init__(
        self,
        reply: object = None,
        error: Exception | None = None,
        finish_reason: str = "stop",
    ) -> None:
        if reply is None:
            reply = sections()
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
def isolate(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep tests away from .env and the network."""

    def forbidden_client(**kwargs: object) -> None:
        pytest.fail("A real client must not be created.")

    monkeypatch.setattr(synthesis, "load_dotenv", lambda path: False)
    monkeypatch.setattr(rag, "OpenAI", forbidden_client)
    for name in ("DEEPSEEK_API_KEY", "DEEPSEEK_MODEL", "DEEPSEEK_BASE_URL"):
        monkeypatch.delenv(name, raising=False)


def store(db: Path, document_id: str, texts: list[tuple[int, str]]) -> None:
    """Save (page_number, text) chunks with made-up embeddings."""
    add_documents(
        [
            {
                "document_id": document_id,
                "document_name": f"{document_id}.pdf",
                "page_number": page,
                "chunk_index": index,
                "text": text,
                "embedding": [1.0, 0.0, 0.0],
            }
            for index, (page, text) in enumerate(texts)
        ],
        db_path=db,
    )


@pytest.fixture
def db(tmp_path: Path) -> Path:
    path = tmp_path / "chroma"
    store(path, "alpha", [(1, "Alpha aim."), (1, "Alpha method."),
                          (2, "Alpha result.")])
    store(path, "beta", [(1, "Beta aim."), (3, "Beta result.")])
    return path


def sent(client: FakeClient) -> dict:
    """Decode the paper from the one request."""
    [request] = client.requests
    return json.loads(request["messages"][1]["content"].split("in JSON):\n")[1])


def test_summary_structure_and_sources(db: Path) -> None:
    reply = sections(objective="Aim [1].", key_findings="Result [2][3].")

    result = summarize_document("alpha", client=FakeClient(reply), db_path=db)

    assert result == {
        "document_id": "alpha",
        "document_name": "alpha.pdf",
        "sections": reply,
        "sources": [
            {
                "reference": number,
                "document_id": "alpha",
                "document_name": "alpha.pdf",
                "page_number": page,
                "chunk_index": number - 1,
            }
            for number, page in [(1, 1), (2, 1), (3, 2)]
        ],
        "invalid_citations": [],
        "uncited_sections": [],
    }


def test_request_contains_only_this_paper(db: Path) -> None:
    client = FakeClient()

    summarize_document("alpha", client=client, db_path=db)

    [request] = client.requests
    assert request["response_format"] == {"type": "json_object"}
    system = request["messages"][0]["content"]
    assert system == synthesis.SUMMARY_SYSTEM_PROMPT
    assert "JSON" in system and NOT_STATED in system
    assert all(f'"{key}"' in system for key in synthesis.SECTIONS)
    assert sent(client) == {
        "document_name": "alpha.pdf",
        "passages": [
            {"reference": 1, "page_number": 1, "text": "Alpha aim."},
            {"reference": 2, "page_number": 1, "text": "Alpha method."},
            {"reference": 3, "page_number": 2, "text": "Alpha result."},
        ],
    }


def test_rag_request_omits_response_format() -> None:
    client = FakeClient("An answer.")

    rag._ask_model(client, "message")

    [request] = client.requests
    assert set(request) == {"model", "messages", "extra_body"}
    assert request["messages"][0]["content"] == rag.SYSTEM_PROMPT


def test_cannot_cite_another_papers_chunks(db: Path) -> None:
    first = summarize_document("alpha", client=FakeClient(), db_path=db)
    start = 1 + len(first["sources"])
    client = FakeClient(sections(objective="Beta [4]. Alpha's [2]."))

    second = summarize_document(
        "beta", client=client, start_reference=start, db_path=db
    )

    assert [s["reference"] for s in second["sources"]] == [4, 5]
    assert [p["reference"] for p in sent(client)["passages"]] == [4, 5]
    assert second["invalid_citations"] == ["[2]"]


@pytest.mark.parametrize(
    ("text", "invalid"),
    [
        ("Good [1].", []),
        ("Good [1, 3] [1-3] [1–3].", []),
        ("Invented [9].", ["[9]"]),
        ("Zero [0].", ["[0]"]),
        ("Negative [-1].", ["[-1]"]),
        ("Reversed [3-1].", ["[3-1]"]),
        ("Too far [2-4].", ["[2-4]"]),
        ("Huge [1-999999999999].", ["[1-999999999999]"]),
        ("Words [abc] [one] [1a].", ["[abc]", "[one]", "[1a]"]),
        ("Empty [] [1,].", ["[]"]),
        ("Semicolon [1; 2].", ["[1; 2]"]),
        ("Mixed [1, x, 7].", ["[x]", "[7]"]),
        ("Unclosed [2", ["[2"]),
        ("Unopened 2] here.", ["2]"]),
        ("Repeated [9] [9].", ["[9]"]),
    ],
)
def test_citation_validation(db: Path, text: str, invalid: list[str]) -> None:
    client = FakeClient(sections(key_findings=text))

    result = summarize_document("alpha", client=client, db_path=db)

    assert result["invalid_citations"] == invalid
    assert result["sections"]["key_findings"] == text  # Not altered.


def test_uncited_sections_flags_only_substantive_text(db: Path) -> None:
    reply = sections(
        objective="A claim without a citation.",
        methodology="Only an invented one [9].",
        population_or_sample="  not stated in the supplied text  ",
        key_findings="Cited [1].",
        stated_limitations="",
        stated_future_research=f"{NOT_STATED} But more work is needed.",
    )

    result = summarize_document("alpha", client=FakeClient(reply), db_path=db)

    assert result["uncited_sections"] == [
        "objective",
        "methodology",
        "stated_future_research",
    ]
    assert result["sections"]["stated_limitations"] == NOT_STATED


def test_overlap_is_removed_only_from_the_outgoing_copy(
    tmp_path: Path,
) -> None:
    db = tmp_path / "chroma"
    shared = "this sentence is repeated by the overlap. "
    texts = [
        (1, "Start of page. " + shared),
        (1, shared + "New material."),
        (2, "New material. Another page keeps its text."),
        (2, "text. short repeat"),  # Under 20 characters: left alone.
    ]
    store(db, "doc", texts)
    before = get_document_chunks("doc", db_path=db)
    client = FakeClient()

    summarize_document("doc", client=client, db_path=db)

    assert [p["text"] for p in sent(client)["passages"]] == [
        texts[0][1],
        "New material.",
        texts[2][1],
        texts[3][1],
    ]
    assert get_document_chunks("doc", db_path=db) == before


def test_fully_repeated_chunk_is_not_sent_or_citable(tmp_path: Path) -> None:
    db = tmp_path / "chroma"
    text = "A passage long enough to be recognised as a repeat."
    store(db, "doc", [(1, text), (1, text[-30:])])
    client = FakeClient(sections(key_findings="Claim [2]."))

    result = summarize_document("doc", client=client, db_path=db)

    assert [p["reference"] for p in sent(client)["passages"]] == [1]
    assert [s["reference"] for s in result["sources"]] == [1, 2]
    assert result["invalid_citations"] == ["[2]"]


def test_oversized_document_is_not_sent(
    db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(synthesis, "MAX_DOCUMENT_CHARACTERS", 10)
    client = FakeClient()

    with pytest.raises(ValueError, match="alpha.pdf"):
        summarize_document("alpha", client=client, db_path=db)

    assert client.requests == []


@pytest.mark.parametrize(
    ("extra", "accepted"), [(0, True), (1, False)]
)
def test_character_limit_boundary(
    tmp_path: Path, extra: int, accepted: bool
) -> None:
    db = tmp_path / "chroma"
    store(db, "big", [(1, "x" * (synthesis.MAX_DOCUMENT_CHARACTERS + extra))])
    client = FakeClient()

    if accepted:
        summarize_document("big", client=client, db_path=db)
    else:
        with pytest.raises(ValueError, match="limit"):
            summarize_document("big", client=client, db_path=db)

    assert len(client.requests) == int(accepted)


@pytest.mark.parametrize(
    ("document_id", "start"),
    [("", 1), (None, 1), ("nope", 1), ("ALPHA", 1), ("alpha", 0),
     ("alpha", -1), ("alpha", 1.5), ("alpha", True)],
)
def test_invalid_arguments_make_no_call(
    db: Path, document_id: object, start: object
) -> None:
    client = FakeClient()

    with pytest.raises(ValueError):
        summarize_document(
            document_id, client=client, start_reference=start, db_path=db
        )

    assert client.requests == []


@pytest.mark.parametrize(
    "reply",
    [
        "not json",
        "",
        "[1, 2]",
        {"objective": "only one key"},
        sections(extra="unexpected"),
        {**sections(), "key_findings": ["a list"]},
    ],
)
def test_bad_reply_is_an_error(db: Path, reply: object) -> None:
    with pytest.raises(rag.RAGError):
        summarize_document("alpha", client=FakeClient(reply), db_path=db)


def test_cut_off_reply_is_an_error(db: Path) -> None:
    client = FakeClient(finish_reason="length")

    with pytest.raises(rag.RAGError, match="cut off"):
        summarize_document("alpha", client=client, db_path=db)


def test_missing_key(db: Path) -> None:
    with pytest.raises(rag.RAGError, match="DEEPSEEK_API_KEY is not set"):
        summarize_document("alpha", db_path=db)


def test_api_error_does_not_expose_secrets(db: Path) -> None:
    response = httpx2.Response(
        401, request=httpx2.Request("POST", "https://example.test")
    )
    error = openai.AuthenticationError(
        f"bad key {FAKE_KEY}", response=response, body=None
    )

    with pytest.raises(rag.RAGError, match="rejected") as caught:
        summarize_document(
            "alpha", client=FakeClient(error=error), db_path=db
        )

    assert FAKE_KEY not in str(caught.value)
    assert caught.value.__suppress_context__


@pytest.mark.parametrize(
    "instruction",
    [
        'Report separate findings in separate sentences. Do not join them '
        'with "because", "therefore" or similar unless the paper itself '
        "links those two.",
        "Keep qualifications and caveats attached to the claim they limit.",
        "In key_findings, include reported numerical results, saying what "
        "each measures, including results that go against the overall "
        "conclusion.",
        "In methodology, include the analysis techniques the paper names.",
        "Present the authors' predictions as their claims, not as "
        "established results.",
        "If a number cannot be confidently matched to what it measures, "
        "leave it out.",
        "Preserve the paper's original level of certainty. Clearly "
        "distinguish survey responses, statistical findings, authors' "
        "interpretations and predictions. Do not present predictions or "
        "interpretations as established empirical results.",
    ],
)
def test_prompt_includes_accuracy_rule(db: Path, instruction: str) -> None:
    client = FakeClient()

    summarize_document("alpha", client=client, db_path=db)

    # Check the prompt actually sent, not only the constant.
    assert f"- {instruction}\n" in client.requests[0]["messages"][0]["content"]


@pytest.mark.parametrize(
    "instruction",
    [
        "Do not widen a statement about one person or group to others. Name "
        "who it applies to.",
        'Keep hedges such as "it seems", and say when a figure is the '
        "author's own estimate or observation.",
        "In methodology, include only what the authors did, not activities "
        "of the people they describe.",
    ],
)
def test_prompt_includes_attribution_rule(db: Path, instruction: str) -> None:
    client = FakeClient()

    summarize_document("alpha", client=client, db_path=db)

    assert f"- {instruction}\n" in client.requests[0]["messages"][0]["content"]


def test_recommendations_section_is_requested_and_returned(db: Path) -> None:
    reply = sections(authors_recommendations="Register vendors first [1].")
    client = FakeClient(reply)

    result = summarize_document("alpha", client=client, db_path=db)

    system = client.requests[0]["messages"][0]["content"]
    assert (
        '"authors_recommendations": Recommendations or policy suggestions '
        "the authors themselves state" in system
    )
    assert '"authors_recommendations": "The authors recommend Z [N]."' in system
    assert len(result["sections"]) == 7
    assert (
        result["sections"]["authors_recommendations"]
        == "Register vendors first [1]."
    )
    assert result["uncited_sections"] == []


def test_reply_without_recommendations_section_is_rejected(db: Path) -> None:
    reply = sections()
    del reply["authors_recommendations"]

    with pytest.raises(rag.RAGError, match="expected sections"):
        summarize_document("alpha", client=FakeClient(reply), db_path=db)
