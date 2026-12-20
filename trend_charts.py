"""
trend_charts.py
---------------
The charts shown under a "trends" answer in the chat, like the standalone
Insurance Trend Analyzer dashboard had:

  1. Pie: share of the conversation by insurance category (posts per category)
  2. Donut: compliance risk across trends (HIGH / MEDIUM / LOW / NONE),
     same colours as the standalone dashboard

Altair and pandas come with Streamlit, so there is nothing new to install.
The chat history keeps only chart_rows() (a few small dicts per answer),
not the full trend objects.
"""

import altair as alt
import pandas as pd

RISK_COLORS = {"HIGH": "#d62728", "MEDIUM": "#ff7f0e", "LOW": "#e6b800", "NONE": "#2ca02c"}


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
    return alt.Chart(df).mark_arc(stroke="white", strokeWidth=1).encode(
        theta=alt.Theta("Posts:Q"),
        color=alt.Color("Category:N", sort=alt.EncodingSortField("Posts", order="descending"),
                        legend=alt.Legend(title=None, orient="bottom", columns=2, labelLimit=260)),
        order=alt.Order("Posts:Q", sort="descending"),
        tooltip=["Category", "Posts", alt.Tooltip("Share:Q", title="Share %")],
    ).properties(height=320)


def risk_donut(rows: list[dict]) -> alt.Chart:
    """How many trends fall in each compliance risk level."""
    df = pd.DataFrame(rows).groupby("Risk", as_index=False).size().rename(columns={"size": "Trends"})
    return alt.Chart(df).mark_arc(innerRadius=60, stroke="white", strokeWidth=1).encode(
        theta=alt.Theta("Trends:Q"),
        color=alt.Color("Risk:N", scale=alt.Scale(domain=list(RISK_COLORS), range=list(RISK_COLORS.values())),
                        legend=alt.Legend(title=None, orient="bottom")),
        tooltip=["Risk", "Trends"],
    ).properties(height=320)


def render(st, rows: list[dict]) -> None:
    """Draws both charts side by side in the chat message. Does nothing without data."""
    if not rows:
        return
    left, right = st.columns(2)
    with left:
        st.markdown("**Share of conversation by category**")
        st.altair_chart(category_pie(rows), use_container_width=True)
    with right:
        st.markdown("**Compliance risk across trends**")
        st.altair_chart(risk_donut(rows), use_container_width=True)
