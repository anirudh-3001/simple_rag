# PDF RAG Chat — Groq + HuggingFace Embeddings + ChromaDB

A simple, modular Retrieval-Augmented Generation (RAG) system that answers
questions about your PDF files. Built as separate, single-purpose files so
each stage of the pipeline is easy to read, test, and swap out.

## Pipeline overview

```
PDF files
   │
   ▼
document.py   → PDFLoader loads each PDF page into a Document object
   │
   ▼
chunker.py    → RecursiveChunker splits Documents into overlapping Chunks
   │             (recursive character splitting: paragraph → line → sentence → word)
   ▼
embedder.py   → HuggingFaceEmbedder turns each Chunk's text into a vector
   │             (BAAI/bge-small-en-v1.5, a small but strong retrieval-tuned model)
   ▼
vector_store.py → ChromaVectorStore stores embedded Chunks in a persistent
   │               local ChromaDB collection (chroma_db/ folder)
   ▼
rag_pipeline.py → RAGPipeline: embeds your question, retrieves the top-k
   │               most similar chunks from ChromaDB, and asks a Groq-hosted
   │               LLM (Llama 3.3 70B by default) to answer using only that
   │               retrieved context
   ▼
app.py        → Streamlit chat UI on top of RAGPipeline (upload PDFs, ask
                 questions, see which source/page each answer came from)
```

## File-by-file

| File | Purpose |
|---|---|
| `config.py` | All settings in one place: chunk size, embedding model, Groq model, paths |
| `document.py` | `Document` / `Chunk` data structures + `PDFLoader` |
| `chunker.py` | `RecursiveChunker` — recursive character text splitting |
| `embedder.py` | `HuggingFaceEmbedder` — sentence-transformers embedding wrapper |
| `vector_store.py` | `ChromaVectorStore` — ChromaDB persistence + similarity search |
| `rag_pipeline.py` | `RAGPipeline` — ties everything together + calls Groq's LLM |
| `app.py` | Streamlit frontend |

Every file also has a small `if __name__ == "__main__":` block at the
bottom so you can test each stage on its own, e.g. `python document.py`,
`python chunker.py`, `python embedder.py`, `python vector_store.py`,
`python rag_pipeline.py`.

## Setup

1. **Install dependencies** (Python 3.10+ recommended):
   ```bash
   pip install -r requirements.txt
   ```

2. **Add your Groq API key.** Copy `.env.example` to `.env` and paste in your key:
   ```bash
   cp .env.example .env
   # then edit .env and set GROQ_API_KEY=gsk_...
   ```

3. **Add your PDFs.** Drop your 3 PDF files into the `data/` folder
   (or upload them directly through the Streamlit sidebar — either works).

## Running it

**Option A — Streamlit app (recommended):**
```bash
streamlit run app.py
```
Then in the sidebar: upload PDFs (or use the ones already in `data/`),
click **"Process / Ingest PDFs"**, and start asking questions in the chat box.

**Option B — command line, no UI:**
```bash
python rag_pipeline.py
```
This ingests everything in `data/` and runs one sample question so you can
confirm the whole pipeline works end to end.

## Notes / things you can tune (all in `config.py`)

- `CHUNK_SIZE` / `CHUNK_OVERLAP` — bigger chunks give the LLM more context per
  retrieved passage but reduce precision; 1000/150 characters is a reasonable
  default for dense text.
- `EMBEDDING_MODEL_NAME` — defaults to `BAAI/bge-small-en-v1.5`. It's small
  (~130MB), runs fine on CPU, and is trained specifically for retrieval, which
  is why it was chosen over general-purpose sentence embedders for this
  RAG use case. Swap in any other `sentence-transformers`-compatible
  HuggingFace model name if you want to experiment (e.g. a larger
  `BAAI/bge-base-en-v1.5` for slightly better quality at more compute cost).
- `GROQ_MODEL` — defaults to `llama-3.3-70b-versatile`. If Groq deprecates or
  renames a model, just change this one line (or set the `GROQ_MODEL`
  environment variable) — check available models at
  https://console.groq.com/docs/models.
- `TOP_K` — how many chunks get retrieved per question.
- The first time you run anything that loads the embedding model, it will
  download the model weights from HuggingFace (one-time, needs internet
  access). After that it's cached locally and works offline.
- You may see a one-line `Failed to send telemetry event ...` warning from
  ChromaDB the first time you run it — this is a known cosmetic issue caused
  by a version mismatch in ChromaDB's internal analytics client. It does not
  affect functionality; storage and retrieval both work normally.

## Re-ingesting

If you add/replace PDFs later, click **"Process / Ingest PDFs"** again with
"Rebuild from scratch" checked (default) — this clears the old collection
and re-embeds everything so stale chunks don't linger.
