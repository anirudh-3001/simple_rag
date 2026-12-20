"""
trend_charts.py
---------------
The charts shown under a "trends" answer in the chat, like the standalone
Insurance Trend Analyzer dashboard had, styled with the app theme
(ui_components.py / theme.css):

  1. Pie: share of the conversation by insurance category (posts per category)
  2. Donut: compliance risk across trends (HIGH / MEDIUM / LOW / NONE)

Altair and pandas come with Streamlit, so there is nothing new to install.
The chat history keeps only chart_rows() (a few small dicts per answer),
not the full trend objects.
"""

import altair as alt
import pandas as pd

# Theme palette (ui_components.py), extended so 10 categories get distinct colours
CATEGORY_COLORS = ["#10243A", "#0E7C6B", "#4C7DC4", "#C9A227", "#8D6FB5", "#7FB7A9",
                   "#B9B3A3", "#2F5FA7", "#D98A2B", "#5B6675"]
RISK_COLORS = {"HIGH": "#B8461A", "MEDIUM": "#D98A2B", "LOW": "#E2C14B", "NONE": "#2E7D4F"}


def chart_rows(trends: list[dict]) -> list[dict]:
    """The few fields the charts need, small enough to keep in st.session_state."""
    return [{
        "Trend": t.get("trend_name", ""),
        "Category": t.get("industry_tag", "Other"),
        "Posts": int(t.get("volume") or 0),
        "Risk": t.get("risk_level") or "NONE",
    } for t in trends]


def category_pie(rows: list[dict]) -> alt.Chart:
    """Share of posts per insurance category (categories with several trends are summed)."""
    df = pd.DataFrame(rows).groupby("Category", as_index=False)["Posts"].sum()
    df["Share"] = (df["Posts"] / df["Posts"].sum() * 100).round(1)
    return alt.Chart(df, title="Share of conversation by category").mark_arc(stroke="#FFFFFF", strokeWidth=2).encode(
        theta=alt.Theta("Posts:Q", stack=True),
        color=alt.Color("Category:N", scale=alt.Scale(range=CATEGORY_COLORS), title=None,
                        sort=alt.EncodingSortField("Posts", order="descending"),
                        legend=alt.Legend(orient="right", labelLimit=220)),
        order=alt.Order("Posts:Q", sort="descending"),
        tooltip=["Category", "Posts", alt.Tooltip("Share:Q", title="Share %")],
    ).properties(height=240)


def risk_donut(rows: list[dict]) -> alt.Chart:
    """How many trends fall in each compliance risk level."""
    df = pd.DataFrame(rows).groupby("Risk", as_index=False).size().rename(columns={"size": "Trends"})
    order = list(RISK_COLORS)
    return alt.Chart(df, title="Compliance risk across trends").mark_arc(
        innerRadius=50, outerRadius=88, stroke="#FFFFFF", strokeWidth=2).encode(
        theta=alt.Theta("Trends:Q", stack=True),
        color=alt.Color("Risk:N", scale=alt.Scale(domain=order, range=list(RISK_COLORS.values())),
                        sort=order, title=None, legend=alt.Legend(orient="right")),
        order=alt.Order("risk_order:Q"),
        tooltip=["Risk", "Trends"],
    ).transform_calculate(
        risk_order="indexof(['HIGH','MEDIUM','LOW','NONE'], datum.Risk)",
    ).properties(height=240, padding={"left": 8, "right": 24, "top": 4, "bottom": 4})


def render(st, rows: list[dict]) -> None:
    """Draws both charts side by side in the chat message. Does nothing without data."""
    if not rows:
        return
    left, right = st.columns(2)
    with left:
        st.altair_chart(category_pie(rows), use_container_width=True)
    with right:
        st.altair_chart(risk_donut(rows), use_container_width=True)
