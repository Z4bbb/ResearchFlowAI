"""Streamlit page: comparisons saved by earlier analyses. Sends nothing."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import streamlit as st

from app import analysis_views, insights, research
from app.main import plain


def open_report(analysis: dict) -> None:
    """Load a saved comparison into Research Analysis."""
    for key in ("answer", "answer_for", "insights_check", "insights_item",
                "ra_note", "ra_section", "ra_question", "ra_papers"):
        st.session_state.pop(key, None)
    question, papers = analysis_views.inputs_of(analysis)
    st.session_state["insights"] = analysis
    st.session_state["saved_ra_question"] = question
    st.session_state["saved_ra_papers"] = papers
    st.session_state["saved_ra_section"] = "Key Findings"


def main() -> None:
    """List saved comparisons and show the chosen one."""
    st.set_page_config(
        page_title="Reports - ResearchFlow AI", layout="wide"
    )
    st.title("Reports")
    st.caption(
        "Comparisons saved on this computer in data/insights. Written answers "
        "are not saved. Nothing here sends anything."
    )
    entries, unreadable = research.saved_analyses()
    if unreadable:
        st.warning(f"{unreadable} saved file(s) could not be read.")
    if not entries:
        st.info(
            "No saved comparisons yet. Analyze two or more papers on the "
            "Research Analysis page."
        )
        return

    def names(entry: dict) -> str:
        return ", ".join(
            p["document_name"] for p in entry["analysis"]["papers"]
        )

    number = st.selectbox(
        "Saved comparison", range(len(entries)),
        format_func=lambda i: (
            f"{entries[i]['saved_at']} | "
            f"{entries[i]['analysis']['question'][:80]}"
        ),
    )
    entry = entries[number]
    analysis = entry["analysis"]
    with st.container(border=True):
        st.markdown(f"**{plain(analysis['question'])}**")
        st.caption(plain(
            f"Saved {entry['saved_at']} | {names(entry)} | "
            f"File: {entry['path'].name}"
        ))
        try:
            report = insights.export_json(analysis)
            analysis_views.show_report(analysis)
        except (KeyError, TypeError, ValueError):
            st.error("This saved file is incomplete and cannot be shown.")
            return
        st.download_button(
            "Download as JSON", data=report,
            file_name=f"{entry['path'].stem}.json", mime="application/json",
        )
        st.button(
            "Load into Research Analysis", on_click=open_report,
            args=(analysis,),
        )
        st.caption(
            "After loading, open Research Analysis to explore it. Evidence "
            "checks are not part of a saved comparison."
        )


if __name__ == "__main__":
    main()
