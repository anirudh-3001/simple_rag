"""
flow_diagram.py
----------------
Builds a per-question, node-by-node visual of what actually happened to
one message as it moved through the LangGraph router -- exactly for
demos like "I send a message, watch which node it goes to." This is
different from generate_diagram.py (which prints the graph's static
STRUCTURE, always the same regardless of any question) -- this one is
built fresh per answer, labeled with that specific question's real
runtime details: the router's actual reason, how many chunks were
retrieved (only on the RAG path), and which single path (RAG / web / LLM / trends) really fired.

Deliberately pure HTML + inline CSS, no JavaScript and no external
CDN/script dependency (no mermaid.js, no internet needed to render it).
That's not a style preference -- it's reliability: this is meant to be
shown live to someone (e.g. a manager), possibly on a locked-down
corporate network, and a diagram that silently fails to render because a
CDN script got blocked would be a bad look at exactly the wrong moment.
Streamlit's `st.components.v1.html` renders it in a sandboxed iframe, so
build_flow_html()'s output just needs to be a normal, self-contained
HTML fragment.
"""

ROUTE_INFO = {
    "rag": {"emoji": "📚", "label": "RAG", "desc": "Answered from your documents"},
    "web": {"emoji": "🌐", "label": "Web Search", "desc": "Answered via live Tavily search"},
    "llm": {"emoji": "🤖", "label": "General Knowledge", "desc": "Answered from Groq directly, no documents"},
    "trends": {"emoji": "📈", "label": "Insurance Trends", "desc": "Answered by the Insurance Trend Analyzer"},
}
ROUTE_ORDER = ("rag", "web", "llm", "trends")

_ACTIVE_STYLE = (
    "background:#e6f4ea;border:2px solid #2e7d32;color:#1b1b1b;"
    "box-shadow:0 0 0 3px rgba(46,125,50,0.15);"
)
_INACTIVE_STYLE = "background:#f2f2f2;border:2px dashed #c4c4c4;color:#9a9a9a;"
_FLOW_STYLE = "background:#eaf0ff;border:2px solid #3355aa;color:#1b1b1b;"
_ANSWER_STYLE = "background:#fff4e0;border:2px solid #c9860a;color:#1b1b1b;"


def _esc(s: str, limit: int = 90) -> str:
    s = (s or "").replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    s = s.replace("\n", " ").strip()
    return (s[: limit - 1] + "…") if len(s) > limit else s


def _box(title: str, subtitle: str, style: str, width: str = "180px") -> str:
    sub_html = f'<div style="font-size:11px;margin-top:4px;line-height:1.35;">{subtitle}</div>' if subtitle else ""
    return (
        f'<div style="{style}border-radius:10px;padding:10px 12px;width:{width};'
        f'min-height:52px;text-align:center;font-family:-apple-system,Segoe UI,Roboto,sans-serif;'
        f'font-size:13px;font-weight:600;">{title}{sub_html}</div>'
    )


def _arrow(active: bool = True, vertical: bool = False) -> str:
    color = "#2e7d32" if active else "#d0d0d0"
    if vertical:
        return f'<div style="color:{color};font-size:20px;text-align:center;margin:2px 0;">↓</div>'
    return f'<div style="color:{color};font-size:22px;padding:0 6px;">→</div>'


_TRIED_STYLE = "background:#fff4e0;border:2px dashed #c9860a;color:#6b4a00;"


def build_flow_html(
    question: str,
    rag_hits_count: int,
    best_distance: float | None,
    matched_candidates: list[str] | None,
    route: str,
    route_reason: str,
    searched_docs: bool = False,
    rag_fallback: bool = False,
) -> str:
    """Router-first layout: Question -> Router -> one of four branches. The document
    search (retrieve) only appears inside the RAG branch, because that is the only
    place it runs. If RAG was tried but the documents didn't answer, the RAG box is
    drawn as 'tried' and the branch it handed over to is the one marked taken."""
    matched_candidates = matched_candidates or []
    route = route if route in ROUTE_INFO else "llm"

    router_sub = _esc(route_reason, 110) if route_reason else (
        "Named-person match — decided instantly, no Groq call needed"
        if matched_candidates else "Classifier call decided this route"
    )

    q_box = _box("❓ Question", _esc(question, 70), _FLOW_STYLE, width="240px")
    rt_box = _box("🧭 Router", router_sub, _FLOW_STYLE, width="300px")
    ans_box = _box("✅ Final Answer", ROUTE_INFO[route]["desc"], _ANSWER_STYLE, width="200px")

    retrieve_sub = f"🔍 searched: {rag_hits_count} chunk(s)"
    if best_distance is not None:
        retrieve_sub += f"<br/>closest distance: {best_distance:.3f}"
    if matched_candidates:
        retrieve_sub += f"<br/>🎯 {_esc(', '.join(matched_candidates), 40)}"

    branch_boxes = []
    for key in ROUTE_ORDER:
        info = ROUTE_INFO[key]
        title = f'{info["emoji"]} {info["label"]}'
        if key == route:
            sub = retrieve_sub if key == "rag" and searched_docs else ("↪️ after RAG" if rag_fallback else "")
            branch_boxes.append(_box(title + "  ✓ taken", sub, _ACTIVE_STYLE, width="150px"))
        elif key == "rag" and rag_fallback:
            branch_boxes.append(_box(title + " — tried", retrieve_sub + "<br/>didn't answer ↪️", _TRIED_STYLE, width="150px"))
        else:
            branch_boxes.append(_box(title, "not taken", _INACTIVE_STYLE, width="150px"))

    branches_row = (
        '<div style="display:flex;justify-content:center;gap:16px;margin:6px 0;">'
        + "".join(branch_boxes)
        + "</div>"
    )

    active_idx = ROUTE_ORDER.index(route)
    down_arrows = '<div style="display:flex;justify-content:center;gap:16px;margin:2px 0;">'
    for i in range(len(ROUTE_ORDER)):
        down_arrows += f'<div style="width:150px;text-align:center;">{_arrow(active=(i == active_idx), vertical=True)}</div>'
    down_arrows += "</div>"

    html = f"""
    <div style="background:#ffffff;padding:18px;border-radius:14px;
                border:1px solid #e2e2e2;font-family:-apple-system,Segoe UI,Roboto,sans-serif;">
      <div style="display:flex;align-items:center;justify-content:center;flex-wrap:wrap;margin-bottom:4px;">
        {q_box}{_arrow()}{rt_box}
      </div>
      {_arrow(vertical=True)}
      {branches_row}
      {down_arrows}
      <div style="display:flex;justify-content:center;">{ans_box}</div>
    </div>
    """
    return html
