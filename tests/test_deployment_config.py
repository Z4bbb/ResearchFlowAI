"""Checks that protect deployment-related settings. No network or real data."""

import re
import tomllib
from pathlib import Path

import pytest

from app import insights, library, library_view, messages

ROOT = Path(__file__).resolve().parents[1]


# ---- Server folders never reach the user -----------------------------------

@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (r"saved in C:\Users\Some Person\App\data\insights\raw_1.json",
         "saved in raw_1.json"),
        (r"exists at D:\x y\uploads\ab\f.pdf. Not overwritten.",
         "exists at f.pdf. Not overwritten."),
        ("saved in /home/app/data/insights/raw_1.json",
         "saved in raw_1.json"),
        # Later text with slashes must not be swallowed with the path.
        (r"in C:\Temp\run 1\raw_1.json. Then see data/insights. More.",
         "in raw_1.json. Then see data/insights. More."),
        ("see https://example.com/v1/x and and/or", None),  # Unchanged.
        ("Select two papers.", None),
    ],
)
def test_server_paths_are_reduced_to_a_file_name(
    text: str, expected: str | None
) -> None:
    assert messages.user_message(text) == (expected or text)


def test_raw_reply_message_names_the_file_not_its_folder(
    tmp_path: Path,
) -> None:
    raw = tmp_path / "private folder" / "synthesis_raw_1.json"

    shown = messages.user_message(insights._explain_failure(raw, "Bad."))

    assert "synthesis_raw_1.json" in shown
    assert "private folder" not in shown and str(tmp_path) not in shown


def test_upload_error_does_not_reveal_the_server_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail(name: str, data: bytes) -> None:
        raise OSError(r"A file already exists at C:\Users\Me\uploads\ab\x.pdf.")

    monkeypatch.setattr(library, "index_upload", fail)

    outcome = library_view.submit("x.pdf", b"x")

    assert outcome["kind"] == "error"
    assert "Users" not in outcome["message"] and "x.pdf" in outcome["message"]


# ---- Streamlit configuration -----------------------------------------------

def config() -> dict:
    path = ROOT / ".streamlit" / "config.toml"
    return tomllib.loads(path.read_text(encoding="utf-8"))


def test_browser_never_shows_stack_traces() -> None:
    assert config()["client"]["showErrorDetails"] in ("type", "none")


def test_upload_limit_matches_the_library_limit() -> None:
    assert config()["server"]["maxUploadSize"] * 1024 * 1024 == (
        library.MAX_UPLOAD_BYTES
    )


def test_usage_statistics_stay_off() -> None:
    assert config()["browser"]["gatherUsageStats"] is False


# ---- Environment template and secrets --------------------------------------

def test_env_example_has_placeholders_only() -> None:
    lines = (ROOT / ".env.example").read_text(encoding="utf-8").splitlines()
    pairs = dict(
        line.split("=", 1) for line in lines
        if line.strip() and not line.startswith("#")
    )

    assert pairs["DEEPSEEK_API_KEY"] == "your-api-key-here"
    assert all(not re.search(r"sk-[A-Za-z0-9]{10,}", v) for v in pairs.values())


def test_env_example_lists_every_setting_the_code_reads() -> None:
    read = set()
    for folder in ("agent", "app"):
        for path in (ROOT / folder).rglob("*.py"):
            read |= set(re.findall(
                r'getenv\(\s*"(DEEPSEEK_\w+)"', path.read_text(encoding="utf-8")
            ))
    listed = set(re.findall(
        r"^([A-Z_]+)=", (ROOT / ".env.example").read_text(), re.M
    ))

    assert read and read <= listed


def test_gitignore_hides_env_but_not_the_template() -> None:
    rules = (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()

    assert ".env" in rules and "!.env.example" in rules
    for folder in ("/uploads/", "/chroma_db/", "/data/"):
        assert folder in rules


def test_deployment_report_exists_and_lists_blockers() -> None:
    text = (ROOT / "docs" / "DEPLOYMENT.md").read_text(encoding="utf-8")

    assert "Remaining blockers" in text and "Decisions for you" in text
