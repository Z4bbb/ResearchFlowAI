"""Streamlit page: select papers, ask a question, press Analyze Research.

DeepSeek is called only when Analyze Research or Check Evidence is pressed.
Finished results stay in ``st.session_state``, so reruns send nothing.
Comparisons are also saved as new files in ``data/insights/``.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import streamlit as st

from app import analysis_views, insights, matrix, questions, research
from app.main import plain
from app.messages import user_message
from app.ui import page_header

SECTIONS = [
    "Answer", "Key Findings", "Relationships", "Research Gaps", "Sources"
]
HOW_IT_WORKS = """\
1. **Answer.** Passages relevant to your question are retrieved from each \
selected paper and an AI writes a cited answer.
2. **Compare.** With two or more papers, the AI also summarizes each paper \
and compares them: key findings, relationships and research gaps.
3. **Check.** Every statement keeps its reference numbers, so you can open \
the original passage and page under Sources.

Everything the AI writes is unverified. Results are kept while you move \
between pages, and a saved comparison is reused instead of asking again."""
EXAMPLES = [
    "What are the main findings of these papers?",
    "How do the authors' methodologies differ?",
    "What research gaps can be identified across these papers?",
]


def restore(key: str, default: object) -> None:
    """Give a widget its last value again.

    Streamlit forgets a widget's value when another page is opened, so a copy
    is kept under a second key.
    """
    if key not in st.session_state:
        st.session_state[key] = st.session_state.get(f"saved_{key}", default)


def select_all(document_ids: list[str]) -> None:
    """Button callback: runs before the selector is drawn."""
    st.session_state["ra_papers"] = document_ids


def use_example() -> None:
    """Copy the chosen example into the question box."""
    if st.session_state.get("ra_example"):
        st.session_state["ra_question"] = st.session_state["ra_example"]
        st.session_state["ra_example"] = None


def inputs(labels: dict[str, str]) -> tuple[list[str], str, bool, bool]:
    """Papers, question and options."""
    restore("ra_papers", [])
    # A paper may have left the library since it was selected.
    st.session_state["ra_papers"] = [
        i for i in st.session_state["ra_papers"] if i in labels
    ]
    selected = st.multiselect(
        "Papers to analyze", list(labels), format_func=labels.get,
        key="ra_papers", placeholder="Choose one or more indexed papers",
    )
    st.session_state["saved_ra_papers"] = selected
    count, everything = st.columns([3, 1], vertical_alignment="center")
    count.caption(f"{len(selected)} of {len(labels)} paper(s) selected.")
    everything.button(
        "Select all papers", type="tertiary", on_click=select_all,
        args=(list(labels),),
    )

    restore("ra_question", "")
    question = st.text_area(
        "Research question", key="ra_question",
        placeholder="What would you like to learn from these papers?",
        help="Ask about findings, methods, differences or gaps.",
    )
    st.session_state["saved_ra_question"] = question
    st.pills("Examples", EXAMPLES, key="ra_example", on_change=use_example)

    with st.expander("Options"):
        restore("ra_compare", True)
        compare = st.checkbox(
            "Compare the papers (findings, relationships and gaps)",
            key="ra_compare",
            help="Needs two or more papers. Uses extra AI requests.",
        )
        st.session_state["saved_ra_compare"] = compare
        again = st.checkbox(
            "Run again even if a result for these inputs exists",
            key="ra_again",
        )
    return selected, question, compare, again


def compare_papers(
    question: str, selected: list[str], labels: dict[str, str], again: bool
) -> None:
    """Reuse a comparison if possible; otherwise make one."""
    if not again:
        entry = research.saved_comparison(question, selected)
        if entry:
            st.session_state["insights"] = entry["analysis"]
            st.session_state["ra_note"] = (
                f"Reused the comparison saved on {entry['saved_at']}. No new "
                "comparison request was made."
            )
            return
    try:
        insights.check_selection(question, selected)
    except ValueError as error:
        st.session_state["ra_note"] = (
            f"Papers were not compared: {user_message(str(error))}"
        )
        return
    bar = st.progress(0.0)
    results = []
    steps = len(selected) + 1
    for number, document_id in enumerate(selected):
        bar.progress(number / steps, text=plain(
            f"Reading paper {number + 1} of {len(selected)}: "
            f"{labels[document_id]}"
        ))
        results.append(matrix.summarize_selected(document_id))
    bar.progress(len(selected) / steps, text="Comparing the papers...")
    analysis = insights.analyze(question, results, labels)
    bar.empty()
    st.session_state["insights"] = analysis
    if analysis["synthesis"]:
        analysis_views.keep(analysis, "insights")


def analyze(
    question: str,
    selected: list[str],
    labels: dict[str, str],
    compare: bool,
    again: bool,
) -> None:
    """Answer the question, then compare the papers where that makes sense.

    A finished part for the same inputs is kept, not requested again.
    """
    question = question.strip()
    made_for = (question, sorted(selected))
    if not question or not selected:
        st.error(
            "Type a research question first."
            if selected else "Select at least one paper."
        )
        return
    st.session_state.pop("ra_note", None)
    st.session_state["ra_section"] = SECTIONS[0]

    if again or st.session_state.get("answer_for") != made_for:
        for key in ("answer", "answer_for"):
            st.session_state.pop(key, None)  # Never show an old answer.
        previous = st.session_state.get("insights")
        if previous and analysis_views.inputs_of(previous) != made_for:
            clear_comparison()
        try:
            with st.spinner("Searching the papers and writing the answer..."):
                answer = questions.ask(question, selected)
        except (ValueError, OSError, RuntimeError) as error:
            st.error(plain(user_message(str(error))))
            return
        # Stored at once, so an interrupted run does not ask it again.
        st.session_state["answer"] = answer
        st.session_state["answer_for"] = made_for

    previous = st.session_state.get("insights")
    if not compare or len(selected) < 2:
        return
    if previous and previous["synthesis"] and not again:
        if analysis_views.inputs_of(previous) == made_for:
            return
    clear_comparison()
    answer = st.session_state["answer"]
    if not answer["cited"] and not answer["uncited"]:
        st.session_state["ra_note"] = (
            "Papers were not compared: no passages relevant to the question "
            "were found."
        )
        return
    try:
        compare_papers(question, selected, labels, again)
    except (ValueError, OSError, RuntimeError) as error:
        st.session_state["ra_note"] = (
            f"Papers were not compared: {user_message(str(error))}"
        )


def clear_comparison() -> None:
    """Forget the comparison and what depends on it."""
    for key in ("insights", "insights_check", "insights_item"):
        st.session_state.pop(key, None)


def results(selected: list[str], question: str) -> None:
    """Show the stored results, or say they cannot be shown."""
    try:
        show_results(selected, question)
    except (KeyError, TypeError, IndexError, ValueError):
        st.error(
            "These results are incomplete or damaged and cannot be shown. "
            "Press Analyze Research again with \"Run again\" ticked under "
            "Options to rebuild them."
        )


def show_results(selected: list[str], question: str) -> None:
    """Show the stored results, one section at a time."""
    answer = st.session_state.get("answer")
    analysis = st.session_state.get("insights")
    note = st.session_state.get("ra_note")
    if answer is None and analysis is None:
        return
    st.divider()
    st.header("Results")
    shown_for = st.session_state["answer_for"] if answer else (
        analysis_views.inputs_of(analysis)
    )
    st.caption(plain(
        f"Question: {shown_for[0]} | {len(shown_for[1])} paper(s)"
    ))
    current = (question.strip(), sorted(selected))
    made_for = [st.session_state["answer_for"]] if answer else []
    if analysis:
        made_for.append(analysis_views.inputs_of(analysis))
    if any(inputs_used != current for inputs_used in made_for):
        st.warning(
            "The papers or question have changed since these results were "
            "made. Press Analyze Research to update them."
        )
    if note:
        st.info(plain(note))
    if analysis and analysis["synthesis"] is None:
        st.error(plain(
            "The comparison did not succeed, so Key Findings, Relationships "
            f"and Research Gaps are unavailable. "
            f"{user_message(analysis['error'])}"
        ))
    restore("ra_section", SECTIONS[0])
    section = st.segmented_control(
        "Section", SECTIONS, key="ra_section", label_visibility="collapsed"
    ) or SECTIONS[0]
    st.session_state["saved_ra_section"] = section

    if section == "Answer":
        if answer:
            analysis_views.show_answer(answer)
        else:
            st.info(
                "No written answer for this saved comparison. Press Analyze "
                "Research to get one."
            )
    elif section == "Sources":
        analysis_views.show_all_sources(answer, analysis)
    elif analysis is None:
        st.info(
            "This section comes from comparing papers. Select two or more, "
            "keep comparison switched on, and press Analyze Research."
        )
    elif section == "Key Findings":
        analysis_views.show_findings(analysis)
    elif section == "Relationships":
        analysis_views.show_relationships(analysis)
    else:
        analysis_views.show_gaps(analysis)

    if analysis:
        analysis_views.export_button(analysis)


def main() -> None:
    """Lay out the workspace."""
    page_header(
        "Research Analysis",
        "Select papers, ask a question, and explore the answer with its "
        "evidence. Analyzing sends your question and paper text to an external AI service.",
    )
    try:
        labels = questions.paper_labels(questions.list_documents())
    except (ValueError, OSError, RuntimeError) as error:
        st.error(plain(f"The library could not be read: {error}"))
        return
    if not labels:
        st.info("No papers are indexed yet. Add a PDF on the Library page.")
        return

    with st.container(border=True):
        st.subheader("Configure your analysis")
        selected, question, compare, again = inputs(labels)
        # Disabled only without papers. A typed question is committed when
        # the box loses focus, so disabling on it could swallow the click.
        pressed = st.button(
            "Analyze Research", type="primary", disabled=not selected
        )
        try:
            st.caption(research.request_estimate(
                question.strip(), selected, compare
            ))
        except (ValueError, OSError, RuntimeError) as error:
            st.error(plain(user_message(str(error))))
    with st.expander("How Analyze Research works"):
        st.markdown(HOW_IT_WORKS)
    if pressed:
        analyze(question, selected, labels, compare, again)

    results(selected, question)


if __name__ == "__main__":
    main()
