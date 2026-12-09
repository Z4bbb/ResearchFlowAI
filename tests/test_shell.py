"""Tests for the application shell: stylesheet, assets, header and pages."""

import re
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from app import library, main, questions, research

APP = Path(__file__).resolve().parents[1] / "app"


def test_stylesheet_is_wrapped_and_balanced() -> None:
    html = main.stylesheet()
    css = (APP / "styles.css").read_text(encoding="utf-8")

    assert html.startswith("<style>") and html.endswith("</style>")
    assert css.count("{") == css.count("}")
    assert "</style" not in css  # fixed text must not close the tag early


def test_stylesheet_uses_theme_accent() -> None:
    config = (APP.parent / ".streamlit" / "config.toml").read_text()
    accent = re.search(r'primaryColor = "(#\w+)"', config).group(1)

    assert accent.lower() in main.stylesheet().lower()


def test_assets_exist_and_pages_do_not_set_page_config() -> None:
    assert main.LOGO.is_file() and main.LOGO_MARK.is_file()
    for page in (APP / "pages").glob("*.py"):
        assert "set_page_config" not in page.read_text(encoding="utf-8")


def test_plain_escapes_markdown() -> None:
    assert main.plain("[x](y)") == r"\[x\]\(y\)"


@pytest.fixture
def empty_library(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pages see an empty library; the real database is never opened."""
    monkeypatch.setattr(library, "library_entries", lambda *a, **k: [])
    monkeypatch.setattr(questions, "list_documents", lambda *a, **k: [])
    monkeypatch.setattr(research, "saved_analyses", lambda *a, **k: ([], 0))


@pytest.mark.parametrize(
    "title",
    ["Library", "Research Analysis", "Literature Review Matrix", "Reports"],
)
def test_every_page_renders_with_header(
    empty_library: None, title: str
) -> None:
    app = AppTest.from_file(str(APP / "main.py"), default_timeout=30)
    app.run()
    if title != "Library":
        app.switch_page(f"pages/{title.replace(' ', '_')}.py")
        app.run()

    assert not app.exception
    assert [t.value for t in app.title] == [title]
    assert app.caption  # the shared page description


def test_sidebar_shows_privacy_note_without_provider_name(
    empty_library: None,
) -> None:
    app = AppTest.from_file(str(APP / "main.py"), default_timeout=30)
    app.run()
    sidebar = " ".join(m.value for m in app.sidebar.markdown)

    assert "Data &amp; Privacy" in sidebar
    assert (
        "Your research documents are stored locally. Some analysis features "
        "use external services to process submitted content." in sidebar
    )
    assert "DeepSeek" not in sidebar
    assert "sends your question" not in sidebar


@pytest.mark.parametrize(
    "title",
    ["Library", "Research Analysis", "Literature Review Matrix", "Reports"],
)
def test_page_descriptions_name_no_provider(
    empty_library: None, title: str
) -> None:
    app = AppTest.from_file(str(APP / "main.py"), default_timeout=30)
    app.run()
    if title != "Library":
        app.switch_page(f"pages/{title.replace(' ', '_')}.py")
        app.run()

    assert not any("DeepSeek" in c.value for c in app.caption)
