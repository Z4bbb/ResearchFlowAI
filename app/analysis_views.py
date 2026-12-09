"""Streamlit views for Research Analysis results.

These only show stored results. The one request made here is the evidence
check, when its button is pressed.
Untrusted text is escaped or shown as plain text.
"""

import streamlit as st

from app import graph_view, insights, questions
from app.main import plain
from app.messages import user_message

PLOT_CONFIG = {"scrollZoom": True, "displaylogo": False}


def keep(data: object, prefix: str) -> None:
    """Save a paid-for result, saying so if that fails."""
    try:
        insights.save(data, prefix)
    except (OSError, ValueError) as error:
        st.warning(plain(f"The result was not saved to disk: {error}"))


# --- Written answer ---------------------------------------------------------


def answer_rows(sources: list[dict]) -> list[dict]:
    """One readable table row per source of an answer."""
    return [
        {
            "Ref": f"[{s['reference']}]",
            "Document": s["document_name"],
            "Page": s["page_number"],
            "Distance": round(s["distance"], 3),
        }
        for s in sources
    ]


def show_answer(answer: questions.Answer) -> None:
    """Show a stored answer and its sources."""
    searched = ", ".join(answer["searched"]) or "all indexed papers"
    st.caption(plain(f"Question: {answer['question']} | Searched: {searched}"))
    st.caption(
        "Written by an AI from passages retrieved from your papers. It is "
        "not verified: check the cited sources before relying on it."
    )
    # Plain text: model output must not become links or remote images.
    with st.container(border=True):
        st.text(answer["answer"])

    if answer["papers_without_passages"]:
        names = ", ".join(answer["papers_without_passages"])
        st.warning(plain(f"No passages were retrieved from: {names}"))
    if not answer["cited"] and not answer["uncited"]:
        # No request was made; the text above says why.
        st.info(
            "No passages relevant to this question were found in the "
            "selected papers, so there is no evidence to cite. Try "
            "rephrasing the question or selecting other papers."
        )
        return
    if answer["invalid_citations"]:
        st.warning("Some citation numbers match no source.")

    st.subheader("Cited sources")
    if answer["cited"]:
        st.dataframe(answer_rows(answer["cited"]), hide_index=True)
    else:
        st.warning("The answer cites no source. Treat it with caution.")
    if answer["uncited"]:
        with st.expander("Retrieved but not cited"):
            st.dataframe(answer_rows(answer["uncited"]), hide_index=True)
    st.caption(
        "Citations are not verified: check the page before relying on a "
        "claim. A smaller distance means a closer match to the question."
    )


# --- Shared by the synthesis and visual views -------------------------------


def show_sources(analysis: dict, evidence: list[dict]) -> None:
    """The statements behind an item, then the cited passages."""
    for item in evidence:
        cited = " ".join(f"[{n}]" for n in item["references"]) or "no citation"
        st.markdown(plain(f"{item['paper']} {cited}: {item['text']}"))
    try:
        rows = insights.source_rows(analysis, evidence)
    except (ValueError, OSError, RuntimeError) as error:
        st.error(plain(
            f"The passages could not be read: {user_message(str(error))}"
        ))
        return
    for row in rows:
        with st.expander(plain(
            f"[{row['Reference']}] {row['Paper']}, page {row['Page']}, "
            f"chunk {row['Chunk index']}"
        )):
            st.text(row["Passage"])


def show_check(check: dict | None) -> None:
    """One finding's evidence-check status."""
    if check is None:
        st.info("Evidence not checked.")
        return
    verdict = check["verdict"] or "could not be checked"
    st.warning(plain(
        f"Model check: {verdict}. {check['explanation']} Needs review: a "
        "model's opinion on whether the cited text says it, not proof that "
        "it is true."
    ))


def inputs_of(analysis: dict) -> tuple[str, list[str]]:
    """The question and papers a comparison was made for."""
    return (
        analysis["question"],
        sorted(p["document_id"] for p in analysis["papers"]),
    )


def show_status(analysis: dict) -> bool:
    """Errors and overall status. False if there is no synthesis to show."""
    for paper in analysis["papers"]:
        if paper["error"]:
            st.error(plain(
                f"Left out, {paper['document_name']}: "
                f"{user_message(paper['error'])}"
            ))
    synthesis = analysis["synthesis"]
    if synthesis is None:
        st.error(plain(user_message(analysis["error"])))
        return False
    for note in synthesis["notes"]:
        st.warning(plain(note))
    if synthesis["evidence"]["status"] == "insufficient":
        st.warning(
            "**Insufficient evidence.** The papers give too little evidence "
            "for this question, so treat the sections below as tentative."
        )
    return True


def show_overview(analysis: dict) -> None:
    """The model's overall judgement of the comparison."""
    synthesis = analysis["synthesis"]
    for key, title in (("comparison", "Comparison"), ("evidence", "Evidence")):
        block = synthesis[key]
        status = block["status"].replace("_", " ")
        st.markdown(
            f"**{title}: {plain(status)}.** {plain(block['explanation'])}"
        )
    st.caption("Nothing here is verified. Check the cited passages.")


def export_button(analysis: dict) -> None:
    """Download the cross-paper analysis as JSON."""
    st.download_button(
        "Download analysis as JSON",
        data=insights.export_json(
            analysis, st.session_state.get("insights_check")
        ),
        file_name="research_analysis.json",
        mime="application/json",
    )


# --- Synthesis sections -------------------------------------------


def synthesis_items(analysis: dict) -> list[dict]:
    """Every accepted item with its evidence, in reading order."""
    synthesis = analysis["synthesis"]
    names = {p["document_id"]: p["document_name"] for p in analysis["papers"]}

    def evidence(document_id: str, references: list[int], text: str) -> dict:
        return {"document_id": document_id, "paper": names[document_id],
                "references": references, "text": text}

    def item(section: str, title: str, review: bool, found: list) -> dict:
        return {"section": section, "title": title, "needs_review": review,
                "evidence": found}

    items = []
    for paper in synthesis["papers"]:
        for finding in paper["findings"]:
            items.append(item(
                "Findings by paper", finding["statement"],
                finding["needs_review"],
                [evidence(paper["document_id"], finding["references"],
                          finding["statement"])],
            ))
    for key, section in (
        ("themes", "Themes"), ("agreements", "Agreements"),
        ("differences", "Differences"), ("conflicts", "Conflicts"),
    ):
        for entry in synthesis[key]:
            items.append(item(
                section, entry["description"], entry["needs_review"],
                [evidence(s["document_id"], s["references"],
                          f"{s['context']}: {s['statement']}")
                 for s in entry["statements"]],
            ))
    for gap in synthesis["author_stated_gaps"]:
        items.append(item(
            "Author-stated gaps", gap["gap"], gap["needs_review"],
            [evidence(gap["document_id"], [gap["reference"]],
                      f"\"{gap['quote']}\"")],
        ))
    for direction in synthesis["research_directions"]:
        items.append(item(
            "Suggested research directions (by the model)",
            direction["question"], direction["needs_review"],
            [evidence(b["document_id"], b["references"], b["finding"])
             for b in direction["basis"]],
        ))
    return items


def evidence_check(analysis: dict) -> None:
    """Check the findings on request."""
    synthesis = analysis["synthesis"]
    st.subheader("Evidence check")
    try:
        requests = insights.pending_check_requests(synthesis)
    except (ValueError, OSError, RuntimeError) as error:
        st.error(plain(user_message(str(error))))
        return
    st.caption(
        "Checks each paper finding (not themes or gaps) against its cited "
        f"passages. This makes {requests} external AI request(s)."
    )
    if st.button("Check Evidence"):
        try:
            with st.spinner("Checking..."):
                report = insights.check_evidence(synthesis)
        except (ValueError, OSError, RuntimeError) as error:
            st.error(plain(user_message(str(error))))
        else:
            st.session_state["insights_check"] = report
            keep(report, "finding_check")

    report = st.session_state.get("insights_check")
    if report is None:
        st.info("No finding has been checked.")
        return
    for error in report["errors"]:
        st.error(plain(user_message(error)))
    st.dataframe(
        [
            {
                "Finding": c["finding_id"],
                "Statement": c["sentence"],
                "Verdict": c["verdict"] or "not checked",
                "Explanation": c["explanation"],
                "Quote found": c["quote_verified"],
                "Needs review": c["needs_review"],
            }
            for c in report["checks"]
        ],
        hide_index=True,
    )
    st.caption(
        "Every verdict needs review. Source support does not show that the "
        "paper itself is right."
    )


def cited_text(entry: dict) -> str:
    """Who an item cites, such as ``a.pdf [1, 2]; b.pdf [3]``."""
    return "; ".join(
        f"{e['paper']} " + ", ".join(f"[{n}]" for n in e["references"])
        for e in entry["evidence"]
    )


def show_items(
    items: list[dict], section: str, empty: str, detail: bool = False,
    prefix: str = "",
) -> None:
    """One kind of synthesis item, each with who it cites.

    With ``detail`` the statements behind each item are listed too.
    """
    found = [i for i in items if i["section"] == section]
    for entry in found:
        review = " · Needs review" if entry["needs_review"] else ""
        st.markdown(f"**{plain(prefix + entry['title'])}**")
        st.caption(plain(cited_text(entry) + review))
        if detail:
            for e in entry["evidence"]:
                refs = ", ".join(f"[{n}]" for n in e["references"])
                st.caption(plain(f"{e['paper']} {refs}: {e['text']}"))
    if not found:
        st.write(empty)


def show_rejected(analysis: dict) -> None:
    """What the code checks refused."""
    rejected = analysis["synthesis"]["rejected"]
    if rejected:
        with st.expander(
            f"Rejected by code checks: {len(rejected)} (not used)"
        ):
            for entry in rejected:
                st.text(f"{entry['category']}: {entry['reason']}")


def findings_by_paper(analysis: dict) -> None:
    """Each paper's accepted findings, with their reference numbers."""
    items = [
        i for i in synthesis_items(analysis)
        if i["section"] == "Findings by paper"
    ]
    st.subheader("Findings by paper")
    st.caption(
        "Generated by an AI from each paper and not verified. Reference "
        "numbers point to the passages listed under Sources."
    )
    if not items:
        st.write("No finding was accepted.")
        return
    for paper in analysis["papers"]:
        own = [
            i for i in items
            if i["evidence"][0]["document_id"] == paper["document_id"]
        ]
        if not own:
            continue
        lines = [f"**{plain(paper['document_name'])}**"]
        for entry in own:
            refs = ", ".join(f"[{n}]" for n in entry["evidence"][0]["references"])
            review = " *(needs review)*" if entry["needs_review"] else ""
            lines.append(f"- {plain(entry['title'])} {plain(refs)}{review}")
        st.markdown("\n".join(lines))


def show_comparisons(analysis: dict) -> None:
    """Overall status, then each paper's findings."""
    show_overview(analysis)
    findings_by_paper(analysis)
    show_rejected(analysis)


def show_findings(analysis: dict) -> None:
    """Key findings, with the evidence check."""
    if show_status(analysis):
        show_comparisons(analysis)
        evidence_check(analysis)


def gap_sections(analysis: dict) -> None:
    """Author-stated gaps, kept apart from the model's suggestions."""
    items = synthesis_items(analysis)
    stated = "Author-stated gaps"
    suggested = "Suggested research directions (by the model)"
    if not any(i["section"] in (stated, suggested) for i in items):
        st.info(
            "No research gap or direction was accepted for these papers. "
            "That may mean the evidence is insufficient, not that none "
            "exists."
        )
    st.subheader("Author-stated gaps")
    st.caption(
        "Stated by the authors. Each rests on a quotation from the paper "
        "itself."
    )
    show_items(
        items, stated, "No author-stated gap was accepted.", detail=True
    )
    st.subheader("Suggested research directions")
    st.caption("Suggested by the model. The authors did not state these.")
    show_items(
        items, suggested, "No direction was suggested.", detail=True,
        prefix="Model suggestion: ",
    )


def show_gaps(analysis: dict) -> None:
    """Research gaps, after the comparison's status."""
    if show_status(analysis):
        gap_sections(analysis)


def show_all_sources(answer: dict | None, analysis: dict | None) -> None:
    """Sources of the written answer and of each comparison item."""
    st.caption(
        "Where each claim comes from. Open a passage to read the original "
        "text and its page. The answer and the comparison number their "
        "references separately."
    )
    if answer and (answer["cited"] or answer["uncited"]):
        st.subheader("Sources of the answer")
        st.dataframe(
            answer_rows(answer["cited"] + answer["uncited"]), hide_index=True
        )
    if not (analysis and analysis["synthesis"]):
        if not answer:
            st.info("There are no sources to show.")
        return
    items = synthesis_items(analysis)
    if not items:
        return
    st.subheader("Passages behind the comparison")
    st.caption(
        "Reference numbers here are separate from those in the answer."
    )
    chosen = st.selectbox(
        "Show the source passages for", range(len(items)),
        format_func=lambda i: (
            f"{items[i]['section']}: {items[i]['title'][:80]}"
        ),
    )
    show_sources(analysis, items[chosen]["evidence"])


def cited_reference_rows(analysis: dict) -> list[dict]:
    """Every reference an accepted item cites, with where it is used.

    Read from the saved file only: passage text is not stored there.
    """
    sources = {s["reference"]: s for s in analysis["synthesis"]["sources"]}
    names = {p["document_id"]: p["document_name"] for p in analysis["papers"]}
    used: dict[int, list[str]] = {}
    for item in synthesis_items(analysis):
        for evidence in item["evidence"]:
            for reference in evidence["references"]:
                where = used.setdefault(reference, [])
                if item["section"] not in where:
                    where.append(item["section"])
    return [
        {
            "Reference": reference,
            "Paper": names.get(
                sources[reference]["document_id"],
                sources[reference]["document_name"],
            ),
            "Page": sources[reference]["page_number"],
            "Chunk index": sources[reference]["chunk_index"],
            "Cited in": ", ".join(used[reference]),
        }
        for reference in sorted(used) if reference in sources
    ]


def show_report(analysis: dict) -> None:
    """A saved comparison as a read-only report, section by section.

    Raises KeyError, TypeError, IndexError or ValueError for damaged data;
    callers should check with ``synthesis_items`` first.
    """
    if not show_status(analysis):
        return
    st.header("Summary")
    show_overview(analysis)

    st.header("Key findings")
    findings_by_paper(analysis)

    st.header("Relationships")
    relationship_summary(analysis)
    relationship_details(analysis)

    st.header("Research gaps")
    gap_sections(analysis)

    st.header("Sources")
    st.caption(
        "References cited by the accepted items above. Reference numbers "
        "run in one sequence across all papers in this comparison. Passage "
        "text is not saved with a report; load it into Research Analysis "
        "and open Sources to read the passages."
    )
    rows = cited_reference_rows(analysis)
    if rows:
        st.dataframe(rows, hide_index=True)
    else:
        st.write("No accepted item cites a source.")
    show_rejected(analysis)


# --- Relationship map ---------------------------------------------


def show_map(analysis: dict, graph: dict) -> None:
    """The relationship map and the panel for the chosen item."""
    st.subheader("Research Relationship Map")
    st.caption(
        "Squares are papers; other shapes are themes, findings, gaps and "
        "model suggestions. Line styles show the kind of relationship, so "
        "the legend does not rely on colour alone. Scroll to zoom, drag to "
        "pan, click a node or the small ring on a line, and click legend "
        "entries to hide them. Distances mean nothing."
    )
    event = st.plotly_chart(
        graph_view.relationship_map(graph), key="insights_map",
        on_select="rerun", selection_mode="points", config=PLOT_CONFIG,
    )
    paper_groups = [
        [n["label"] for n in graph["nodes"]
         if n["id"] in cluster and n["type"] == "paper"]
        for cluster in insights.clusters(graph)
    ]
    st.markdown(plain(
        f"Separate clusters: {len(paper_groups)}. "
        + " | ".join(" + ".join(group) for group in paper_groups)
    ))
    if len(paper_groups) > 1:
        st.caption(
            "Papers in different clusters have no accepted relationship in "
            "this analysis. That does not show that none exists."
        )

    items = {i["id"]: i for i in graph["nodes"] + graph["edges"]}
    labels = {n["id"]: n["label"] for n in graph["nodes"]}

    def describe(item_id: str) -> str:
        item = items[item_id]
        if "source" in item:
            return (
                f"{item_id} {item['label']}: {labels[item['source']][:35]} - "
                f"{labels[item['target']][:35]}"
            )
        return f"{item_id} {item['type']}: {item['label'][:70]}"

    # A new click on the map moves the list below to the clicked item.
    points = event["selection"]["points"] if event else []
    clicked = points[0].get("customdata") if points else None
    if isinstance(clicked, list):
        clicked = clicked[0]
    if clicked in items and clicked != st.session_state.get("insights_click"):
        st.session_state["insights_item"] = clicked
    st.session_state["insights_click"] = clicked

    chosen = st.selectbox(
        "Inspect a node or relationship", list(items), format_func=describe,
        key="insights_item",
    )
    item = items[chosen]
    with st.container(border=True):
        title = describe(chosen) if "source" in item else item["label"]
        st.markdown(f"**{plain(title)}**")
        for line in item["details"]:
            st.markdown(plain(line))
        if item["type"] == "finding":
            show_check(item.get("check"))
        show_sources(analysis, item["evidence"])


def heatmap_tab(analysis: dict, graph: dict) -> None:
    """Themes against papers, with the evidence behind a chosen cell."""
    themes, papers, values = insights.heatmap(analysis)
    if not themes:
        st.info("No theme was accepted, so there is nothing to compare.")
        return
    st.plotly_chart(graph_view.theme_heatmap(themes, papers, values))
    nodes = {n["id"]: n for n in graph["nodes"]}
    theme = st.selectbox(
        "Theme", [f"T{i}" for i in range(1, len(themes) + 1)],
        format_func=lambda i: nodes[i]["label"],
    )
    paper = st.selectbox("Paper", papers)
    evidence = [e for e in nodes[theme]["evidence"] if e["paper"] == paper]
    if evidence:
        show_sources(analysis, evidence)
    else:
        st.write("The theme cites nothing from this paper.")


def timeline_tab(analysis: dict) -> None:
    """Papers by publication year, if any is recorded."""
    years = insights.publication_years(analysis)
    if not years:
        st.info(
            "The timeline cannot be generated reliably: ResearchFlow AI does "
            "not yet record publication years, and they are not guessed from "
            "filenames or dates."
        )
        return
    st.plotly_chart(graph_view.timeline(years))


def methodology_tab(analysis: dict) -> None:
    """Methods named in the summaries."""
    rows = insights.methodologies(analysis)
    counts = insights.method_counts(rows)
    if counts:
        st.plotly_chart(graph_view.bar_chart(counts))
        st.caption(
            "Methods are matched by name in each summary, which is not "
            "verified. A paper naming several is counted in each."
        )
    else:
        st.info("Too few papers name a recognised method to draw a chart.")
    st.dataframe(
        [r | {"Methods": ", ".join(r["Methods"])} for r in rows],
        hide_index=True,
    )


RELATION_SECTIONS = (
    ("Themes", "Topics that more than one paper addresses."),
    ("Agreements", "Where papers support each other."),
    ("Differences", "Where papers differ without contradicting."),
    ("Conflicts", "Where papers contradict each other."),
)


def relationship_summary(analysis: dict) -> list[str]:
    """Counts of accepted relationships, or a note that there are none."""
    synthesis = analysis["synthesis"]
    counts = {
        "themes": len(synthesis["themes"]),
        "agreements": len(synthesis["agreements"]),
        "differences": len(synthesis["differences"]),
        "conflicts": len(synthesis["conflicts"]),
    }
    if not any(counts.values()):
        st.info(
            "No shared theme, agreement, difference or conflict was "
            "established between these papers. This does not show that none "
            "exists. The map shows only what each paper reports."
        )
    else:
        st.caption(
            " · ".join(f"{n} {name}" for name, n in counts.items() if n)
            + " accepted. Nothing is verified."
        )
    return [name for name, n in counts.items() if n]


def relationship_details(analysis: dict) -> None:
    """The accepted themes, agreements, differences and conflicts."""
    items = synthesis_items(analysis)
    st.subheader("How the papers relate")
    for section, help_text in RELATION_SECTIONS:
        found = sum(i["section"] == section for i in items)
        with st.expander(f"{section} ({found})", expanded=bool(found)):
            st.caption(help_text)
            show_items(items, section, "None accepted.", detail=True)


def show_relationships(analysis: dict) -> None:
    """The map first, then the supporting views."""
    if not show_status(analysis):
        return
    relationship_summary(analysis)
    graph = insights.build_graph(
        analysis, st.session_state.get("insights_check")
    )
    show_map(analysis, graph)
    relationship_details(analysis)
    heatmap, timeline, methodology = st.tabs(
        ["Themes heatmap", "Timeline", "Methodology"]
    )
    with heatmap:
        heatmap_tab(analysis, graph)
    with timeline:
        timeline_tab(analysis)
    with methodology:
        methodology_tab(analysis)
