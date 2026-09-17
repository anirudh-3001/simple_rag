"""
app.py
------
STEP 6: Streamlit frontend.

A simple chat UI on top of the RAG pipeline:
- Sidebar: upload PDFs (or use the ones already in data/) and ingest them.
- Main area: ask questions in a chat interface, see answers with the
  source PDF + page number each answer was grounded in.

Run with:  streamlit run app.py
"""

import os
import streamlit as st

from config import config
from rag_pipeline import RAGPipeline

st.set_page_config(page_title="PDF RAG Chat (Groq)", page_icon="📄", layout="wide")


# ----------------------------------------------------------------------
# Cached / session resources
# ----------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading embedding model & connecting to Groq...")
def get_pipeline() -> RAGPipeline:
    return RAGPipeline()


if "messages" not in st.session_state:
    st.session_state.messages = []  # list[{"role": ..., "content": ..., "sources": [...]}]

if "ingested" not in st.session_state:
    st.session_state.ingested = False


# ----------------------------------------------------------------------
# Sidebar: ingestion controls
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
            pipeline = get_pipeline()
            with st.spinner("Loading PDFs, chunking, embedding, and storing in ChromaDB..."):
                num_chunks = pipeline.ingest_directory(reset=reset_collection)
            st.session_state.ingested = True
            st.success(f"Ingested and stored {num_chunks} chunks from data/.")
        except FileNotFoundError:
            st.error(f"No PDFs found. Upload some above, or add them to: {config.DATA_DIR}")
        except Exception as e:
            st.error(f"Ingestion failed: {e}")

    st.divider()
    st.caption(f"Embedding model: `{config.EMBEDDING_MODEL_NAME}`")
    st.caption(f"Groq model: `{config.GROQ_MODEL}`")
    try:
        chunk_count = get_pipeline().vector_store.count()
        st.caption(f"Chunks currently stored: **{chunk_count}**")
    except Exception:
        pass


# ----------------------------------------------------------------------
# Main area: chat interface
# ----------------------------------------------------------------------
st.title("📄 Chat with your PDFs (RAG + Groq)")
st.caption(
    "Recursive chunking → HuggingFace embeddings → ChromaDB retrieval → Groq LLM answer"
)

if not config.GROQ_API_KEY:
    st.warning(
        "GROQ_API_KEY is not set. Copy `.env.example` to `.env` and add your key "
        "before asking questions."
    )

# Replay chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("Sources"):
                for s in msg["sources"]:
                    src = s["metadata"].get("source", "unknown")
                    page = s["metadata"].get("page", "?")
                    st.markdown(f"**{src}** (page {page})")
                    st.caption(s["content"][:300] + ("..." if len(s["content"]) > 300 else ""))

# Chat input
question = st.chat_input("Ask a question about your PDFs...")

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            pipeline = get_pipeline()
            with st.spinner("Retrieving relevant chunks and generating answer..."):
                result = pipeline.query(question)
            st.markdown(result["answer"])
            if result["sources"]:
                with st.expander("Sources"):
                    for s in result["sources"]:
                        src = s["metadata"].get("source", "unknown")
                        page = s["metadata"].get("page", "?")
                        st.markdown(f"**{src}** (page {page})")
                        st.caption(
                            s["content"][:300] + ("..." if len(s["content"]) > 300 else "")
                        )
            st.session_state.messages.append(
                {"role": "assistant", "content": result["answer"], "sources": result["sources"]}
            )
        except Exception as e:
            error_msg = f"Something went wrong: {e}"
            st.error(error_msg)
            st.session_state.messages.append({"role": "assistant", "content": error_msg})
