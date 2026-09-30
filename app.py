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

from config import config
from graph import RAGRouterGraph

st.set_page_config(page_title="PDF RAG + Router Chat (Groq)", page_icon="📄", layout="wide")

ROUTE_BADGES = {
    "rag": "📚 Answered from your documents",
    "web": "🌐 Answered from live web search",
    "llm": "🤖 Answered from general knowledge",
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
        if router_graph.web_search.enabled:
            st.caption("Web search (Tavily): ✅ enabled")
        else:
            st.caption("Web search (Tavily): ❌ disabled — add `TAVILY_API_KEY` to `.env` to enable")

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
    st.subheader("🧭 How routing works")
    st.caption(
        "Every question first gets checked against your documents. A strong match "
        "answers straight from your PDFs. A weak/no match asks the router to choose "
        "between a live web search and general knowledge."
    )


# ----------------------------------------------------------------------
# Main area: chat interface
# ----------------------------------------------------------------------
st.title("📄 Chat with your PDFs — RAG + Web Search + LLM Router")
st.caption(
    "LangGraph router: ChromaDB retrieval confidence decides RAG vs. Tavily web search vs. plain Groq LLM"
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


# Replay chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        if msg.get("route"):
            st.caption(ROUTE_BADGES.get(msg["route"], msg["route"]))
        if msg.get("matched_candidates"):
            st.caption(f"🎯 Focused on: {', '.join(msg['matched_candidates'])}")
        st.markdown(msg["content"])
        render_sources(msg.get("sources", []))

# Chat input
question = st.chat_input("Ask a question...")

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            router_graph = get_graph()
            with st.spinner("Checking your documents, then routing to the right source..."):
                result = router_graph.run(question)

            route = result.get("route", "llm")
            st.caption(ROUTE_BADGES.get(route, route))
            if result.get("route_reason"):
                st.caption(f"_{result['route_reason']}_")
            if result.get("matched_candidates"):
                st.caption(f"🎯 Focused on: {', '.join(result['matched_candidates'])}")

            st.markdown(result["answer"])
            render_sources(result.get("sources", []))

            st.session_state.messages.append({
                "role": "assistant",
                "content": result["answer"],
                "route": route,
                "route_reason": result.get("route_reason", ""),
                "sources": result.get("sources", []),
                "matched_candidates": result.get("matched_candidates", []),
            })
        except Exception as e:
            error_msg = f"Something went wrong: {e}"
            st.error(error_msg)
            st.session_state.messages.append({"role": "assistant", "content": error_msg})
