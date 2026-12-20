"""
app.py
------
Streamlit chat UI on top of the LangGraph router (graph.py).

- Header: app name and a live status summary (documents, web search, trends, guardrails)
- Sidebar: upload and ingest PDFs, system status, people found in your documents,
  the active PII rules
- Main area: a welcome screen with one suggested question per route, then the chat.
  Every answer shows a live step timeline (one step per graph node, streamed as it
  finishes), the route badge and the router's reason, the answer, privacy notices,
  source cards and an expandable routing diagram. Trends answers add a KPI strip,
  a trend table and two charts.

Look and feel: theme.css + ui_components.py (HTML snippets) + .streamlit/config.toml.
No external fonts, scripts or CDNs, so it renders on a locked-down office network.

Run with:  streamlit run app.py
"""

import os
import re
import time
from pathlib import Path

import streamlit as st

import trend_charts
import ui_components as ui
from config import config
from graph import RAGRouterGraph
from guardrails import describe

st.set_page_config(page_title="Insurance AI Assistant", page_icon=":material/verified_user:",
                   layout="wide", initial_sidebar_state="expanded")
# Streamlit's markdown splits HTML at blank lines, so the stylesheet goes in as ONE line
_css = re.sub(r"/\*.*?\*/", "", (Path(__file__).parent / "theme.css").read_text(encoding="utf-8"), flags=re.S)
st.markdown(f"<style>{' '.join(_css.split())}</style>", unsafe_allow_html=True)
ui.register_altair_theme()


def html(snippet: str) -> None:
    st.markdown(snippet, unsafe_allow_html=True)


# graph route -> ui route key
UI_ROUTE = {"rag": "documents", "web": "web", "llm": "general", "trends": "trends", "blocked": "blocked"}
SUGGESTIONS = [
    ("documents", ":material/description:", "How many days of annual leave do we get?"),
    ("web", ":material/public:", "What's the latest news about Groq?"),
    ("trends", ":material/trending_up:", "What's trending in insurance right now?"),
    ("general", ":material/menu_book:", "Explain term insurance in simple words"),
]
NODE_TITLES = {"input_guard": "Input guard", "router": "Router", "retrieve": "Retrieve",
               "rag": "Documents (RAG)", "web": "Web search", "llm": "General knowledge",
               "trends": "Trend Analyzer", "output_guard": "Output guard"}


# ----------------------------------------------------------------------
# Cached / session resources
# ----------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading the embedding model and connecting to Groq...")
def get_graph() -> RAGRouterGraph:
    return RAGRouterGraph()


if "messages" not in st.session_state:
    st.session_state.messages = []


def system_state() -> dict:
    """Everything the header and sidebar show. Never raises."""
    info = {"chunks": None, "docs": 0, "web": False, "people": [], "ok": False}
    try:
        g = get_graph()
        catalog = getattr(g.pipeline, "catalog", None)
        mapping = getattr(g.pipeline.candidates, "_map", {}) or {}
        info.update(chunks=g.pipeline.vector_store.count(), docs=len(catalog) if catalog is not None else 0,
                    web=g.web_search.enabled, ok=True,
                    people=[(name, src) for src, name in mapping.items() if name and name != "Unknown"])
    except Exception as exc:  # noqa: BLE001 - shown in the sidebar instead
        info["error"] = str(exc)
    return info


state = system_state()

# ----------------------------------------------------------------------
# Header
# ----------------------------------------------------------------------
with st.container(key="app_header"):
    html(ui.header_bar([
        ("ok" if state["docs"] else "off", str(state["docs"]),
         f"documents · {state['chunks'] if state['chunks'] is not None else 0} chunks"),
        ("ok" if state["web"] else "off", "Web search", "on" if state["web"] else "off"),
        ("ok" if state["web"] else "warn", "Trends", "live" if state["web"] else "offline sample"),
        ("ok" if config.GUARDRAILS_ENABLED else "off", "PII guardrails", "on" if config.GUARDRAILS_ENABLED else "off"),
    ]))

if not config.GROQ_API_KEY:
    html(ui.notice("warning", "GROQ_API_KEY is not set",
                   "Copy <b>.env.example</b> to <b>.env</b> and add your key before asking questions."))

# ----------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------
with st.sidebar:
    html(ui.section_title("Documents", "upload"))
    uploaded_files = st.file_uploader("Upload PDF files", type=["pdf"], accept_multiple_files=True,
                                      label_visibility="collapsed")
    existing_pdfs = sorted(f for f in os.listdir(config.DATA_DIR) if f.lower().endswith(".pdf")) \
        if os.path.isdir(config.DATA_DIR) else []
    if existing_pdfs:
        html('<div class="ia-files">' + "".join(
            f'<div class="ia-file">{ui.icon("file", 14)}<span>{ui.escape(f)}</span></div>' for f in existing_pdfs)
            + "</div>")
    reset_collection = st.checkbox("Rebuild from scratch (clear stored chunks)", value=True)
    if st.button("Process / Ingest PDFs", type="primary", icon=":material/upload:", use_container_width=True):
        os.makedirs(config.DATA_DIR, exist_ok=True)
        for uploaded in uploaded_files or []:
            with open(os.path.join(config.DATA_DIR, uploaded.name), "wb") as f:
                f.write(uploaded.getbuffer())
        try:
            with st.spinner("Loading, chunking, embedding and storing your PDFs..."):
                num_chunks = get_graph().pipeline.ingest_directory(reset=reset_collection)
            st.success(f"Stored {num_chunks} chunks from data/.")
            st.rerun()
        except FileNotFoundError:
            st.error(f"No PDFs found. Upload some above, or add them to: {config.DATA_DIR}")
        except Exception as e:  # noqa: BLE001
            st.error(f"Ingestion failed: {e}")

    html(ui.section_title("System status", "activity"))
    hybrid = getattr(config, "HYBRID_SEARCH", False)
    html(ui.status_rows([
        ("ok", "Embedding model", config.EMBEDDING_MODEL_NAME.split("/")[-1]),
        ("ok" if config.GROQ_API_KEY else "off", "Groq model", config.GROQ_MODEL.split("/")[-1]),
        ("ok" if state["chunks"] else "off", "Chunks stored", str(state["chunks"] or 0)),
        ("ok" if state["docs"] else "off", "Router catalog", f"{state['docs']} documents"),
        ("ok" if hybrid else "off", "Hybrid search", "meaning + keywords" if hybrid else "meaning only"),
        ("ok" if state["web"] else "off", "Web search", "Tavily on" if state["web"] else "no TAVILY_API_KEY"),
        ("ok" if state["web"] else "warn", "Trends data", "live news + Reddit" if state["web"] else "offline sample"),
    ]))
    if state.get("error"):
        st.caption(f"Could not start the assistant: {state['error']}")

    html(ui.section_title("People in your documents", "users"))
    if state["people"]:
        html(ui.people_list(state["people"]))
        html('<div class="ia-note" style="margin-top:6px">A question naming one of them is answered only '
             'from that person\'s documents.</div>')
    else:
        html('<div class="ia-note">None yet: ingest some PDFs first.</div>')

    html(ui.section_title("PII guardrails", "shield"))
    if config.GUARDRAILS_ENABLED:
        names = {"credit_card": "Card numbers", "aadhaar": "Aadhaar", "pan": "PAN", "email": "Email",
                 "phone": "Phone", "ip": "IP address"}
        st.caption("In questions")
        html(ui.pii_rules([(names.get(k, k), v) for k, v in config.PII_INPUT_RULES.items()]))
        st.caption("In answers")
        html(ui.pii_rules([(names.get(k, k), v) for k, v in config.PII_OUTPUT_RULES.items()]))
    else:
        html('<div class="ia-note">Off (GUARDRAILS_ENABLED=false)</div>')

    html(ui.section_title("How routing works", "route"))
    html('<div class="ia-note">The router reads a one-line catalog of your documents and picks one of four '
         'routes. Only the documents route searches your PDFs; if they don\'t answer, the question moves on '
         'to web search.</div>')


# ----------------------------------------------------------------------
# Building blocks for one answer
# ----------------------------------------------------------------------
def step_for(node: str, update: dict, seconds: float) -> dict:
    """One finished graph node -> one timeline step."""
    title, detail, st_state = NODE_TITLES.get(node, node), "", "done"
    if node == "input_guard":
        found = update.get("guard_input") or []
        if update.get("guard_blocked"):
            st_state, detail = "blocked", f"{describe(found).capitalize()}: question not processed"
        else:
            detail = f"{describe(found).capitalize()} before sending anywhere" if found else "No personal data found"
    elif node == "router":
        label = ui.ROUTES[UI_ROUTE.get(update.get("route", "llm"), "general")][0]
        docs = update.get("catalog_docs", 0)
        detail = (f"Read the catalog of your {docs} document(s) · chose <b>{label}</b>" if docs
                  else f"Chose <b>{label}</b>")
    elif node == "retrieve":
        hits = update.get("rag_hits") or []
        found = [h.get("found_by") for h in hits]
        detail = f"Found <b>{len(hits)}</b> chunk(s)"
        if any(found):
            detail += (f" · {found.count('both')} by meaning + keywords, {found.count('meaning')} by meaning, "
                       f"{found.count('keyword')} by keywords")
        if update.get("best_distance") is not None:
            detail += f" · closest distance {update['best_distance']:.3f}"
    elif node == "rag":
        if update.get("rag_fallback"):
            st_state = "fallback"
            nxt = ui.ROUTES[UI_ROUTE.get(update.get("route"), "web")][0]
            detail = f"Your documents didn't answer this · handing over to <b>{nxt}</b>"
        else:
            detail = "Wrote the answer from your documents"
    elif node == "web":
        detail = "Searched the web and wrote the answer from the results"
    elif node == "llm":
        detail = "Answered from Groq's general knowledge"
    elif node == "trends":
        detail = (f"Clustered the content into <b>{len(update.get('trends') or [])}</b> trend(s) · "
                  f"{ui.escape(update.get('trend_data_source', ''))}")
    elif node == "output_guard":
        found = update.get("guard_output") or []
        detail = f"{describe(found).capitalize()} in the answer" if found else "Answer checked, nothing to hide"
    return {"state": st_state, "title": title, "detail": detail, "time": f"{seconds:.1f}s"}


def next_node(node: str, update: dict) -> str | None:
    """Which node runs next, for the 'running' row of the live timeline."""
    if node == "input_guard":
        return None if update.get("guard_blocked") else "router"
    if node == "router":
        return {"rag": "retrieve"}.get(update.get("route"), update.get("route"))
    if node == "retrieve":
        return "rag"
    if node == "rag" and update.get("rag_fallback"):
        return update.get("route")
    if node in ("rag", "web", "llm", "trends"):
        return "output_guard"
    return None


def view_model(result: dict, steps: list[dict], seconds: float, asked: str) -> dict:
    """Everything needed to draw an answer, now or when the chat history is replayed."""
    route = result.get("route", "llm")
    answer = result.get("answer", "")
    trends = result.get("trends") or [] if route == "trends" else []
    if trends and "\n\n**Trend overview**" in answer:
        answer = answer.split("\n\n**Trend overview**")[0]  # the table is drawn as HTML below
    return {
        "role": "assistant", "content": answer, "route": route,
        "route_reason": result.get("route_reason", ""), "question": result.get("question", asked),
        "sources": result.get("sources", []), "rag_fallback": bool(result.get("rag_fallback")),
        "guard_input": result.get("guard_input") or [], "guard_output": result.get("guard_output") or [],
        "steps": steps, "seconds": seconds,
        "trend_rows": [{"trend": t["trend_name"], "category": t["industry_tag"], "posts": t["volume"],
                        "growth": t.get("growth_rate"), "mood": t["sentiment_score"],
                        "risk": t.get("risk_level") or "NONE"} for t in trends],
        "trend_chart_rows": trend_charts.chart_rows(trends),
        "trend_data_source": result.get("trend_data_source", ""),
    }


def status_label(vm: dict) -> str:
    label = ui.ROUTES[UI_ROUTE.get(vm["route"], "general")][0]
    prefix = "Blocked by guardrail" if vm["route"] == "blocked" else f"Answered by {label}"
    n = len(vm["steps"])
    return f"{prefix} · {n} step{'s' if n != 1 else ''} · {vm['seconds']:.1f} s"


def render_sources(sources: list[dict]) -> None:
    if not sources:
        return
    cards = []
    for s in sources[:6]:
        if s.get("kind") == "web":
            url = s.get("url", "")
            domain = url.split("/")[2] if url.count("/") >= 2 else url
            cards.append(ui.source_card("web", s.get("title") or s.get("label", ""), domain,
                                        s.get("snippet", ""), url=url or None))
        elif s.get("kind") == "pdf":
            found = {"keyword": "keywords"}.get(s.get("found_by"), s.get("found_by"))
            cards.append(ui.source_card("pdf", s.get("title", ""), s.get("meta", ""), s.get("detail", ""),
                                        found=found if found in ("both", "meaning", "keywords") else None))
        else:  # older stored messages
            cards.append(ui.source_card("pdf", s.get("label", ""), "", s.get("detail", "")))
    html(ui.sources(cards))


def render_answer(vm: dict) -> None:
    """The body of one assistant message (everything below the step timeline)."""
    route, ui_route = vm["route"], UI_ROUTE.get(vm["route"], "general")
    if route == "blocked":
        html(f'<div class="ia-route">{ui.route_badge("blocked")}'
             f'<span class="ia-route__reason">{ui.escape(vm["route_reason"])}</span></div>')
        html(ui.notice("blocked", "Question not processed", ui.escape(vm["content"].replace("🛡️ ", ""))))
        return

    html(ui.route_header(ui_route, vm["route_reason"].split(" Then: ")[0]))
    if vm["rag_fallback"]:
        target = ui.route_badge(ui_route)
        row = (f'<div class="ia-notice__row">{ui.route_badge("documents", tried=True)}'
               f'<span style="color:#5B6675">{ui.icon("arrow_right", 14)}</span>{target}</div>')
        reason = vm["route_reason"].split(" Then: ")[-1]
        html(ui.notice("fallback", f"Your documents didn't answer this, so it went to "
                                   f"{ui.ROUTES[ui_route][0].lower()}", ui.escape(reason), row))
    if vm["guard_input"]:
        html(ui.notice("masked", "Personal data removed from your question",
                       f"{ui.escape(describe(vm['guard_input']).capitalize())} before anything was sent out."))

    st.markdown(vm["content"])

    if vm["trend_rows"]:
        rows = vm["trend_rows"]
        high = sum(1 for r in rows if r["risk"] == "HIGH")
        live = vm["trend_data_source"].startswith("live")
        html(ui.kpi_strip([
            ui.kpi("Trends found", len(rows), ic="trend"),
            ui.kpi("Items analysed", sum(r["posts"] for r in rows), "news articles and posts", ic="layers"),
            ui.kpi("HIGH-risk trends", high, "keep out of campaigns" if high else "none flagged",
                   tone="alert" if high else "", ic="alert"),
            ui.kpi("Data source", "Live" if live else "Offline sample", "Tavily, last month" if live else "381 mock posts",
                   dot="ok" if live else "warn", word=True),
        ]))
        html(ui.trend_table(rows))
        trend_charts.render(st, vm["trend_chart_rows"])

    if vm["guard_output"]:
        html(ui.notice("masked", "Personal data masked in this answer",
                       f"{ui.escape(describe(vm['guard_output']).capitalize())}."))

    if vm["sources"]:
        render_sources(vm["sources"])
    elif route == "llm":
        html(ui.no_sources())

    with st.expander("How this was routed", icon=":material/alt_route:"):
        html(ui.routing_diagram(vm["question"], ui_route, tried="documents" if vm["rag_fallback"] else None,
                                note=vm["route_reason"]))


def render_history_message(vm: dict) -> None:
    if vm.get("steps"):
        with st.expander(status_label(vm), icon=":material/check_circle:" if vm["route"] != "blocked"
                         else ":material/gpp_bad:"):
            html(ui.timeline(vm["steps"]))
    if "route" in vm:
        render_answer(vm)
    else:  # an error message
        st.markdown(vm["content"])


# ----------------------------------------------------------------------
# Main area
# ----------------------------------------------------------------------
if not st.session_state.messages:
    html('<div class="ia-welcome"><div class="ia-welcome__eyebrow">Insurance AI Assistant</div>'
         '<div class="ia-welcome__title">Ask about your documents, the news or insurance trends</div>'
         '<div class="ia-welcome__text">The assistant picks the right source for every question and shows '
         'each step it takes. Personal data is removed before anything leaves the app.</div></div>')
    _, mid, _ = st.columns([1, 6, 1])
    with mid:
        cols = st.columns(2)
        for i, (key, icon, text) in enumerate(SUGGESTIONS):
            with cols[i % 2]:
                with st.container(key=f"sugg_{key}"):
                    if st.button(text, icon=icon, key=f"sugg_btn_{key}"):
                        st.session_state.pending_question = text
                        st.rerun()

for msg in st.session_state.messages:
    if msg["role"] == "user":
        with st.chat_message("user", avatar=":material/person:"):
            st.markdown(msg["content"])
    else:
        with st.chat_message("assistant", avatar=":material/verified_user:"):
            render_history_message(msg)

typed = st.chat_input("Ask about a policy, the news, or insurance trends...")
question = typed or st.session_state.pop("pending_question", None)

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user", avatar=":material/person:"):
        st.markdown(question)

    with st.chat_message("assistant", avatar=":material/verified_user:"):
        try:
            router_graph = get_graph()
            result: dict = {"question": question}
            steps: list[dict] = []
            start = last = time.perf_counter()
            with st.status("Checking your question...", expanded=True) as status:
                board = st.empty()
                board.markdown(ui.timeline([{"state": "running", "title": "Input guard",
                                             "detail": "Checking for personal data"}]), unsafe_allow_html=True)
                for node_name, update in router_graph.run_streaming(question):
                    now = time.perf_counter()
                    result.update(update)
                    steps.append(step_for(node_name, update, now - last))
                    last = now
                    upcoming = next_node(node_name, update)
                    shown = steps + ([{"state": "running", "title": NODE_TITLES.get(upcoming, upcoming)}]
                                     if upcoming else [])
                    board.markdown(ui.timeline(shown), unsafe_allow_html=True)
                vm = view_model(result, steps, time.perf_counter() - start, question)
                status.update(label=status_label(vm), state="error" if vm["route"] == "blocked" else "complete",
                              expanded=False)
            render_answer(vm)
            st.session_state.messages.append(vm)
        except Exception as e:  # noqa: BLE001
            error_msg = f"Something went wrong: {e}"
            html(ui.notice("warning", "Something went wrong", ui.escape(str(e))))
            st.session_state.messages.append({"role": "assistant", "content": error_msg})
