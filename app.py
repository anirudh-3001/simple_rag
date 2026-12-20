"""
app.py
------
STEP 6: Streamlit frontend.

A chat UI on top of the LangGraph router (graph.py):
- Sidebar: upload PDFs (or use the ones already in data/) and ingest them,
  plus a status readout of what's configured (embedding model, Groq model,
  web search availability, how many chunks are stored).
- Main area: ask questions in a chat interface. Each answer shows which
  path the router took (your documents / live web search / general
  knowledge) plus the sources it was grounded in, when there are any.

Run with:  streamlit run app.py
"""

import os
import streamlit as st
import streamlit.components.v1 as components

from config import config
from graph import RAGRouterGraph
from flow_diagram import build_flow_html
from guardrails import describe
import trend_charts

st.set_page_config(page_title="PDF RAG + Router Chat (Groq)", page_icon="📄", layout="wide")

ROUTE_BADGES = {
    "rag": "📚 Answered from your documents",
    "web": "🌐 Answered from live web search",
    "llm": "🤖 Answered from general knowledge",
    "trends": "📈 Answered by the Insurance Trend Analyzer",
    "blocked": "🛡️ Blocked by the PII guardrail",
}


# ----------------------------------------------------------------------
# Cached / session resources
# ----------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading embedding model & connecting to Groq...")
def get_graph() -> RAGRouterGraph:
    return RAGRouterGraph()


if "messages" not in st.session_state:
    st.session_state.messages = []  # list[{"role", "content", "route", "route_reason", "sources"}]


# ----------------------------------------------------------------------
# Sidebar: ingestion controls + system status
# ----------------------------------------------------------------------
with st.sidebar:
    st.header("📄 Documents")

    uploaded_files = st.file_uploader(
        "Upload PDF files", type=["pdf"], accept_multiple_files=True
    )

    existing_pdfs = sorted(
        f for f in os.listdir(config.DATA_DIR) if f.lower().endswith(".pdf")
    ) if os.path.isdir(config.DATA_DIR) else []

    if existing_pdfs:
        st.caption("Already in data/ folder:")
        for f in existing_pdfs:
            st.text(f"  • {f}")

    reset_collection = st.checkbox(
        "Rebuild from scratch (clear previously stored chunks)", value=True
    )

    if st.button("Process / Ingest PDFs", type="primary"):
        os.makedirs(config.DATA_DIR, exist_ok=True)

        # Save any newly uploaded files into the data/ folder
        for uploaded in uploaded_files or []:
            dest_path = os.path.join(config.DATA_DIR, uploaded.name)
            with open(dest_path, "wb") as f:
                f.write(uploaded.getbuffer())

        try:
            router_graph = get_graph()
            with st.spinner("Loading PDFs, chunking, embedding, and storing in ChromaDB..."):
                num_chunks = router_graph.pipeline.ingest_directory(reset=reset_collection)
            st.success(f"Ingested and stored {num_chunks} chunks from data/.")
        except FileNotFoundError:
            st.error(f"No PDFs found. Upload some above, or add them to: {config.DATA_DIR}")
        except Exception as e:
            st.error(f"Ingestion failed: {e}")

    st.divider()
    st.subheader("⚙️ System status")
    st.caption(f"Embedding model: `{config.EMBEDDING_MODEL_NAME}`")
    st.caption(f"Groq model: `{config.GROQ_MODEL}`")
    try:
        router_graph = get_graph()
        st.caption(f"Chunks currently stored: **{router_graph.pipeline.vector_store.count()}**")
        catalog = getattr(router_graph.pipeline, "catalog", None)
        if catalog is not None:
            st.caption(f"Documents in the router's catalog: **{len(catalog)}**")
        if router_graph.web_search.enabled:
            st.caption("Web search (Tavily): ✅ enabled")
            st.caption("Insurance trends: ✅ live (Tavily news + reddit)")
        else:
            st.caption("Web search (Tavily): ❌ disabled — add `TAVILY_API_KEY` to `.env` to enable")
            st.caption("Insurance trends: ⚠️ offline sample dataset (no Tavily key)")

        known_names = router_graph.pipeline.candidates.known_names()
        st.divider()
        st.subheader("🧑‍💼 People identified in your documents")
        if known_names:
            st.caption(
                "Questions naming any of these people are answered ONLY from "
                "that person's document — this is what keeps different people's "
                "resumes/CVs from getting blended together."
            )
            for n in known_names:
                st.text(f"  • {n}")
        else:
            st.caption("None yet — ingest some PDFs first.")
    except Exception:
        pass

    st.divider()
    st.subheader("🛡️ PII guardrails")
    if config.GUARDRAILS_ENABLED:
        st.caption("Questions: " + ", ".join(f"{k} → {v}" for k, v in config.PII_INPUT_RULES.items()))
        st.caption("Answers: " + ", ".join(f"{k} → {v}" for k, v in config.PII_OUTPUT_RULES.items()))
    else:
        st.caption("Off (GUARDRAILS_ENABLED=false)")

    st.divider()
    st.subheader("🧭 How routing works")
    st.caption(
        "The router reads a one-line catalog of your documents (not the documents "
        "themselves) and picks one of four paths: your PDFs, a live web search, general "
        "knowledge, or the Insurance Trend Analyzer. Your documents are only searched on "
        "the PDF path; if they don't answer the question, it moves on to web search."
    )


# ----------------------------------------------------------------------
# Main area: chat interface
# ----------------------------------------------------------------------
st.title("📄 Chat with your PDFs — RAG + Web Search + LLM + Insurance Trends")
st.caption(
    "LangGraph router: a Groq classifier picks your documents (RAG), Tavily web search, "
    "plain Groq LLM, or the Insurance Trend Analyzer"
)

if not config.GROQ_API_KEY:
    st.warning(
        "GROQ_API_KEY is not set. Copy `.env.example` to `.env` and add your key "
        "before asking questions."
    )


def render_sources(sources: list[dict]) -> None:
    if not sources:
        return
    with st.expander("Sources"):
        for s in sources:
            st.markdown(f"**{s['label']}**")
            detail = s.get("detail", "")
            st.caption(detail[:300] + ("..." if len(detail) > 300 else ""))


def render_flow_diagram(question: str, msg_or_result: dict, key: str) -> None:
    """
    The 'node by node, live' view for demoing the pipeline: exactly which
    boxes a single message travelled through, labeled with that question's
    real numbers (not a generic static diagram). See flow_diagram.py.
    """
    with st.expander("🔀 See how this question was routed (node-by-node)"):
        html = build_flow_html(
            question=question,
            searched_docs=msg_or_result.get("searched_docs", False),
            rag_fallback=msg_or_result.get("rag_fallback", False),
            rag_hits_count=msg_or_result.get("rag_hits_count", 0),
            best_distance=msg_or_result.get("best_distance"),
            matched_candidates=msg_or_result.get("matched_candidates") or [],
            route=msg_or_result.get("route", "llm"),
            route_reason=msg_or_result.get("route_reason", ""),
        )
        components.html(html, height=330, scrolling=True)


# Replay chat history
for i, msg in enumerate(st.session_state.messages):
    with st.chat_message(msg["role"]):
        if msg.get("route"):
            st.caption(ROUTE_BADGES.get(msg["route"], msg["route"]))
        if msg.get("matched_candidates"):
            st.caption(f"🎯 Focused on: {', '.join(msg['matched_candidates'])}")
        st.markdown(msg["content"])
        trend_charts.render(st, msg.get("trend_chart_rows") or [])
        render_sources(msg.get("sources", []))
        if msg.get("route") and msg["route"] != "blocked":
            render_flow_diagram(msg.get("question", ""), msg, key=f"flow_{i}")

# Chat input
question = st.chat_input("Ask a question...")

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            router_graph = get_graph()

            # Live, node-by-node trace: st.status() streams a line for each
            # node the MOMENT it actually finishes (via graph.run_streaming(),
            # which wraps LangGraph's own execution stream) -- not a fixed
            # spinner, and not a simulated delay. If a node genuinely takes
            # longer, that's exactly when its line appears.
            result: dict = {"question": question}
            with st.status("Processing your question...", expanded=True) as status:
                for node_name, update in router_graph.run_streaming(question):
                    result.update(update)

                    if node_name == "input_guard":
                        found = update.get("guard_input") or []
                        if update.get("guard_blocked"):
                            st.write(f"🛡️ **Input guard** — {describe(found)}: question not processed")
                        elif found:
                            st.write(f"🛡️ **Input guard** — {describe(found)} before sending anywhere")
                        else:
                            st.write("🛡️ **Input guard** — no personal data found")

                    elif node_name == "output_guard":
                        found = update.get("guard_output") or []
                        st.write("🛡️ **Output guard** — " + (f"{describe(found)} in the answer"
                                                             if found else "answer checked, nothing to hide"))

                    elif node_name == "retrieve":
                        n = len(update.get("rag_hits") or [])
                        line = f"🔍 **Retrieve** — searched your documents, found {n} chunk(s)"
                        found = [h.get("found_by") for h in update.get("rag_hits") or [] if h.get("found_by")]
                        if found:
                            line += (f" — hybrid: {found.count('both')} by meaning + keywords, "
                                     f"{found.count('meaning')} by meaning, {found.count('keyword')} by keywords")
                        if update.get("best_distance") is not None:
                            line += f" (closest distance {update['best_distance']:.3f})"
                        if update.get("matched_candidates"):
                            line += f" — 🎯 named: {', '.join(update['matched_candidates'])}"
                        st.write(line)

                    elif node_name == "router":
                        badge = ROUTE_BADGES.get(update.get("route", "llm"), update.get("route", ""))
                        docs = update.get("catalog_docs", 0)
                        st.write(f"🧭 **Router** — read the catalog of your {docs} document(s), decided: {badge}"
                                 if docs else f"🧭 **Router** — decided: {badge}")
                        if update.get("route_reason"):
                            st.caption(update["route_reason"])

                    elif node_name in ("rag", "web", "llm", "trends"):
                        node_titles = {
                            "rag": "📚 **RAG** — generating from your documents",
                            "web": "🌐 **Web Search** — searching + generating",
                            "llm": "🤖 **LLM** — generating from general knowledge",
                            "trends": "📈 **Trend Analyzer** — collected content, clustered it into "
                                      f"{len(update.get('trends') or [])} trend(s), wrote the answer",
                        }
                        if node_name == "rag" and update.get("rag_fallback"):
                            nxt = ROUTE_BADGES.get(update.get("route"), update.get("route", ""))
                            st.write(f"📚 **RAG** — your documents didn't answer this ↪️ handing over: {nxt}")
                            continue
                        st.write(node_titles[node_name] + " ✅")
                        if node_name == "trends" and update.get("trend_data_source"):
                            st.caption(f"Data: {update['trend_data_source']}")

                status.update(label="Done", state="complete", expanded=False)

            route = result.get("route", "llm")
            st.caption(ROUTE_BADGES.get(route, route))
            if result.get("route_reason"):
                st.caption(f"_{result['route_reason']}_")
            if result.get("matched_candidates"):
                st.caption(f"🎯 Focused on: {', '.join(result['matched_candidates'])}")

            st.markdown(result["answer"])
            chart_rows = trend_charts.chart_rows(result.get("trends") or []) if route == "trends" else []
            trend_charts.render(st, chart_rows)
            render_sources(result.get("sources", []))

            rag_hits_count = len(result.get("rag_hits") or [])
            searched_docs = "rag_hits" in result      # retrieve only runs on the rag route
            best_distance = result.get("best_distance")
            if route != "blocked":  # nothing was routed, so there is no flow to draw
                render_flow_diagram(
                    result.get("question", question),   # the guarded (redacted) question
                    {
                        "searched_docs": searched_docs,
                        "rag_fallback": bool(result.get("rag_fallback")),
                        "rag_hits_count": rag_hits_count,
                        "best_distance": best_distance,
                        "matched_candidates": result.get("matched_candidates", []),
                        "route": route,
                        "route_reason": result.get("route_reason", ""),
                    },
                    key="flow_live",
                )

            st.session_state.messages.append({
                "role": "assistant",
                "content": result["answer"],
                "route": route,
                "route_reason": result.get("route_reason", ""),
                "sources": result.get("sources", []),
                "matched_candidates": result.get("matched_candidates", []),
                "question": result.get("question", question),
                "searched_docs": searched_docs,
                "rag_fallback": bool(result.get("rag_fallback")),
                "rag_hits_count": rag_hits_count,
                "best_distance": best_distance,
                "trend_chart_rows": chart_rows,
            })
        except Exception as e:
            error_msg = f"Something went wrong: {e}"
            st.error(error_msg)
            st.session_state.messages.append({"role": "assistant", "content": error_msg})
