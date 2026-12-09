"""Plotly figures for Research Insights. No Streamlit code.

Plotly reads some HTML in labels, so all paper and model text is escaped.
"""

import textwrap
from html import escape

import plotly.graph_objects as go

from app.insights import layout

# Node type -> (legend name, colour, shape, size).
NODE_STYLES = {
    "paper": ("Research paper", "#1f5f99", "square", 30),
    "theme": ("Shared theme", "#c77700", "diamond", 26),
    "finding": ("Finding", "#2e8b57", "circle", 16),
    "gap": ("Author-stated gap", "#c0392b", "triangle-up", 20),
    "direction": ("Suggested direction (model)", "#7b4fb3", "star", 20),
}
# Edge type -> (legend name, colour, line style).
EDGE_STYLES = {
    "reports": ("Reports a finding", "#8795a1", "solid"),
    "theme": ("Shares a theme", "#c77700", "solid"),
    "agreement": ("Supports (agreement)", "#1e7d4f", "longdash"),
    "difference": ("Differs from", "#0b7285", "dash"),
    "conflict": ("Contradicts", "#c62828", "longdashdot"),
    "gap": ("Relates to a research gap", "#c0392b", "dashdot"),
    "direction": ("Basis for a suggestion", "#7b4fb3", "dot"),
}


def wrap(text: str, width: int = 60) -> str:
    """Escape text for Plotly and break it into lines."""
    return "<br>".join(escape(line) for line in textwrap.wrap(text, width))


def short(text: str, width: int) -> str:
    """Escape a shortened label."""
    if len(text) > width:
        text = text[: width - 3].rstrip() + "..."
    return escape(text)


# Plotly fades everything not clicked, which hides the rest of the map.
KEEP_VISIBLE = {
    "marker": {"opacity": 1},
    "textfont": {"color": "#33424f"},
}


def relationship_map(graph: dict) -> go.Figure:
    """Draw the graph. Each node and edge midpoint carries its ID."""
    positions = layout(graph)
    figure = go.Figure()
    # Several relationships between the same two nodes are bent apart.
    seen: dict[frozenset, int] = {}
    paths = {}
    for edge in graph["edges"]:
        x1, y1 = positions[edge["source"]]
        x2, y2 = positions[edge["target"]]
        pair = frozenset((edge["source"], edge["target"]))
        number = seen.get(pair, 0)
        seen[pair] = number + 1
        bend = 0.18 * ((number + 1) // 2) * (1 if number % 2 else -1)
        middle = (
            (x1 + x2) / 2 - (y2 - y1) * bend,
            (y1 + y2) / 2 + (x2 - x1) * bend,
        )
        paths[edge["id"]] = ((x1, y1), middle, (x2, y2))

    for kind, (name, colour, dash) in EDGE_STYLES.items():
        edges = [e for e in graph["edges"] if e["type"] == kind]
        if not edges:
            continue
        xs: list = []
        ys: list = []
        for edge in edges:
            xs += [point[0] for point in paths[edge["id"]]] + [None]
            ys += [point[1] for point in paths[edge["id"]]] + [None]
        figure.add_trace(go.Scatter(
            x=xs, y=ys, mode="lines", name=name, legendgroup=kind,
            line={"color": colour, "dash": dash, "width": 2},
            hoverinfo="skip",
        ))
        # A small marker half way along makes the relationship clickable.
        figure.add_trace(go.Scatter(
            x=[paths[e["id"]][1][0] for e in edges],
            y=[paths[e["id"]][1][1] for e in edges],
            mode="markers", legendgroup=kind, showlegend=False,
            marker={"color": colour, "size": 11, "symbol": "circle-open"},
            customdata=[e["id"] for e in edges],
            hovertext=[
                wrap(" ".join([e["label"], *e["details"][:1]]))
                for e in edges
            ],
            hoverinfo="text", unselected={"marker": {"opacity": 1}},
        ))

    for kind, (name, colour, shape, size) in NODE_STYLES.items():
        nodes = [n for n in graph["nodes"] if n["type"] == kind]
        if not nodes:
            continue
        figure.add_trace(go.Scatter(
            x=[positions[n["id"]][0] for n in nodes],
            y=[positions[n["id"]][1] for n in nodes],
            mode="markers+text", name=name,
            marker={"color": colour, "symbol": shape, "size": size},
            text=[
                short(n["label"], 30) if kind in ("paper", "theme")
                else n["id"]
                for n in nodes
            ],
            textposition="bottom center",
            customdata=[n["id"] for n in nodes],
            hovertext=[wrap(f"{n['id']}: {n['label']}") for n in nodes],
            hoverinfo="text", unselected=KEEP_VISIBLE,
        ))

    # Room at both sides for the labels of the outermost nodes.
    across = [x for x, _ in positions.values()] or [0.0]
    figure.update_layout(
        height=620, dragmode="pan", clickmode="event+select",
        margin={"l": 0, "r": 0, "t": 10, "b": 0},
        legend={"orientation": "h", "y": -0.02},
        xaxis={"visible": False,
               "range": [min(across) - 1.8, max(across) + 1.8]},
        yaxis={"visible": False, "scaleanchor": "x"},
    )
    return figure


def theme_heatmap(
    themes: list[str], papers: list[str], values: list[list[int]]
) -> go.Figure:
    """Themes down the side, papers along the bottom."""
    figure = go.Figure(go.Heatmap(
        z=values,
        x=[short(p, 35) for p in papers],
        y=[short(t, 60) for t in themes],
        zmin=0, zmax=1, showscale=False,
        colorscale=[[0, "#eef2f5"], [1, "#12586e"]], xgap=3, ygap=3,
        text=[["cites" if v else "-" for v in row] for row in values],
        texttemplate="%{text}", hoverinfo="x+y+text",
    ))
    figure.update_layout(
        height=140 + 50 * len(themes),
        margin={"l": 0, "r": 0, "t": 10, "b": 0},
        yaxis={"autorange": "reversed"},
    )
    return figure


def bar_chart(counts: dict[str, int]) -> go.Figure:
    """Papers per method."""
    figure = go.Figure(go.Bar(
        x=list(counts.values()), y=list(counts), orientation="h",
        marker={"color": "#12586e"},
    ))
    figure.update_layout(
        height=120 + 45 * len(counts),
        margin={"l": 0, "r": 0, "t": 10, "b": 0},
        xaxis={"title": "Papers", "dtick": 1},
    )
    return figure


def timeline(years: list[tuple[str, int]]) -> go.Figure:
    """One point per paper at its publication year."""
    figure = go.Figure(go.Scatter(
        x=[year for _, year in years],
        y=[short(name, 40) for name, _ in years],
        mode="markers", marker={"size": 14},
    ))
    figure.update_layout(
        height=120 + 40 * len(years),
        xaxis={"title": "Publication year", "tickformat": "d"},
    )
    return figure
