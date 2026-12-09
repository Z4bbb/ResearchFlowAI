"""Cross-page checks: neutral error text, contrast, labels and navigation.

Uses the in-memory papers and fake models from the other test modules. No
real model, database or network.
"""

import logging
import re
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from agent import cross_synthesis, rag, synthesis
from app import library, matrix, messages, questions
from tests import test_matrix
from tests.test_insights import A, B, store, texts  # noqa: F401
from tests.test_research_analysis import asked, run  # noqa: F401

APP = Path(__file__).resolve().parents[1] / "app"
CSS = (APP / "styles.css").read_text(encoding="utf-8")


# ---- Neutral error messages -------------------------------------------------

def backend_messages() -> list[str]:
    found = list(rag.ERROR_MESSAGES.values()) if hasattr(
        rag, "ERROR_MESSAGES"
    ) else []
    found += [
        "DeepSeek rejected the API key. Check DEEPSEEK_API_KEY.",
        "DEEPSEEK_API_KEY is not set. Add it to the .env file.",
        "DeepSeek's rate limit was reached. Wait and try again.",
        "The DeepSeek request timed out. Try again.",
        "Could not connect to DeepSeek. Check DEEPSEEK_BASE_URL.",
        "DeepSeek request failed (HTTP 400). Check DEEPSEEK_MODEL.",
        "DeepSeek returned no answer.",
        "DeepSeek's summary was unreadable or cut off.",
        "Left out. DeepSeek's synthesis did not have the expected parts.",
    ]
    return found


@pytest.mark.parametrize("text", backend_messages())
def test_no_provider_or_setting_name_reaches_the_user(text: str) -> None:
    shown = messages.user_message(text)

    assert "deepseek" not in shown.lower()
    assert shown[0].isupper() or shown[0].isdigit()


def test_messages_stay_readable() -> None:
    assert messages.user_message(
        "DeepSeek rejected the API key. Check DEEPSEEK_API_KEY."
    ) == "The AI service rejected the API key. Check the API key in your .env file."
    assert messages.user_message(
        "Could not connect to DeepSeek."
    ) == "Could not connect to the AI service."
    assert messages.user_message("The DeepSeek request failed.") == (
        "The AI service request failed."
    )
    assert messages.user_message("Select two papers.") == "Select two papers."


def test_original_message_is_logged_for_the_developer(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING, logger="researchflow"):
        messages.user_message("DeepSeek returned no answer.")
        messages.user_message("Nothing to change.")

    assert len(caplog.records) == 1
    assert "DeepSeek returned no answer." in caplog.text


def test_answer_error_is_neutral_on_the_page(
    store, asked, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    def fail(question: str, **kwargs: object) -> dict:
        raise rag.RAGError("DeepSeek's rate limit was reached.")

    monkeypatch.setattr(questions, "answer_question", fail)

    app = run()

    assert "AI service" in texts(app.error)
    assert "deepseek" not in texts(app.error).lower()


def test_matrix_error_is_neutral_on_the_page(
    store, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    monkeypatch.setattr(matrix, "summarize_selected", lambda i: {
        "document_id": i, "summary": None, "from_cache": False,
        "error": "DeepSeek's summary was unreadable or cut off.",
        "warning": ""})
    app = test_matrix.page()
    app.multiselect[0].set_value([A]).run()

    test_matrix.generate_button(app).click().run()

    assert "AI service" in texts(app.error)
    assert "deepseek" not in texts(app.error).lower()


def test_synthesis_failure_is_neutral_on_the_page(
    store, asked, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    store.fail_synthesis = True

    app = run()

    shown = texts(app.error).lower()
    assert "did not succeed" in shown and "deepseek" not in shown


def test_every_backend_message_is_covered() -> None:
    # Guards against a new provider-named message that the rules miss.
    for module in (rag, synthesis, cross_synthesis):
        source = Path(module.__file__).read_text(encoding="utf-8")
        for text in re.findall(r'"([^"\n]*DeepSeek[^"\n]*)"', source):
            if text.startswith(("http", "deepseek")):
                continue
            assert "deepseek" not in messages.user_message(text).lower(), text


# ---- Contrast, focus and motion --------------------------------------------

def luminance(colour: str) -> float:
    channels = [int(colour[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    linear = [
        c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4
        for c in channels
    ]
    return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]


def ratio(first: str, second: str) -> float:
    high, low = sorted((luminance(first), luminance(second)), reverse=True)
    return (high + 0.05) / (low + 0.05)


def token(name: str) -> str:
    return re.search(rf"--rf-{name}:\s*(#[0-9A-Fa-f]{{6}})", CSS).group(1)


@pytest.mark.parametrize(
    ("foreground", "background"),
    [("text", "surface"), ("text", "bg-soft"), ("muted", "surface"),
     ("muted", "bg-soft"), ("accent", "surface"), ("accent", "accent-soft"),
     ("accent", "bg-soft")],
)
def test_text_colours_meet_wcag_aa(foreground: str, background: str) -> None:
    assert ratio(token(foreground), token(background)) >= 4.5


def test_missing_cell_text_meets_contrast() -> None:
    assert ratio(token("muted"), "#FAFBFC") >= 4.5


def test_stylesheet_keeps_focus_motion_and_small_screen_rules() -> None:
    assert ":focus-visible" in CSS
    assert "prefers-reduced-motion" in CSS
    assert "max-width: 640px" in CSS
    assert "overflow-wrap: anywhere" in CSS


# ---- Labels and consistent controls ----------------------------------------

def test_every_input_has_a_label(store) -> None:  # noqa: F811
    pages = [
        AppTest.from_file(str(APP / "pages" / name), default_timeout=60).run()
        for name in ("Research_Analysis.py", "Literature_Review_Matrix.py")
    ]
    for app in pages:
        widgets = [
            *app.multiselect, *app.text_area, *app.selectbox,
            *app.button, *app.checkbox,
        ]
        assert widgets and all(w.label.strip() for w in widgets)


def test_both_paper_pages_offer_select_all(store) -> None:  # noqa: F811
    matrix_app = test_matrix.page()
    [button] = [b for b in matrix_app.button if b.label == "Select all papers"]

    button.click().run()

    assert sorted(matrix_app.multiselect[0].value) == sorted([A, B, "c" * 64])


# ---- Navigation keeps work across pages -------------------------------------

def test_results_and_inputs_survive_visiting_another_page(
    store, asked, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    monkeypatch.setattr(library, "library_entries", lambda *a, **k: [])
    app = AppTest.from_file(str(APP / "main.py"), default_timeout=90).run()
    app.switch_page("pages/Research_Analysis.py").run()
    app.multiselect[0].set_value([A, B]).run()
    app.text_area[0].input("Why?").run()
    [analyze] = [b for b in app.button if b.label == "Analyze Research"]
    analyze.click().run()
    sent = len(store.requests)
    assert app.text[0].value == "Fees rose [1]."

    app.switch_page("pages/Library.py").run()
    app.switch_page("pages/Research_Analysis.py").run()

    assert not app.exception
    assert app.multiselect[0].value == [A, B]
    assert app.text_area[0].value == "Why?"
    assert app.text[0].value == "Fees rose [1]."  # Results are still there.
    assert len(store.requests) == sent and len(asked) == 1


def test_matrix_selection_and_results_survive_another_page(
    store, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    monkeypatch.setattr(library, "library_entries", lambda *a, **k: [])
    app = AppTest.from_file(str(APP / "main.py"), default_timeout=90).run()
    app.switch_page("pages/Literature_Review_Matrix.py").run()
    app.multiselect[0].set_value([A]).run()
    test_matrix.generate_button(app).click().run()
    sent = len(store.requests)

    app.switch_page("pages/Reports.py").run()
    app.switch_page("pages/Literature_Review_Matrix.py").run()

    assert app.multiselect[0].value == [A] and not app.exception
    assert "have changed" not in texts(app.warning)
    assert app.get("html") and len(store.requests) == sent
