"""
rag_pipeline.py
----------------
STEP 5: Full RAG pipeline.

Ties together every previous step:
  document.py    -> load PDFs into Documents
  chunker.py     -> split Documents into Chunks (recursive chunking)
  embedder.py    -> embed Chunks / queries (HuggingFace model)
  vector_store.py-> store / retrieve Chunks from ChromaDB

...and adds the final RAG step: given a user question, retrieve the
most relevant chunks and ask a Groq-hosted LLM to answer using only
that retrieved context.

Two public entry points:
  RAGPipeline.ingest(pdf_paths)   -> load, chunk, embed, store
  RAGPipeline.query(question)     -> retrieve + generate an answer
"""

from groq import Groq

from document import PDFLoader
from chunker import RecursiveChunker
from embedder import HuggingFaceEmbedder
from vector_store import ChromaVectorStore
from config import config


SYSTEM_PROMPT = """You are a helpful assistant that answers questions strictly \
using the provided context, which was retrieved from the user's PDF documents.

Rules:
- Only use information found in the context below. Do not use outside knowledge.
- If the answer isn't in the context, say clearly that you couldn't find it in \
the provided documents. Do not make anything up.
- When possible, mention which source/page the information came from.
- Be concise and direct.
"""


class RAGPipeline:
    def __init__(self):
        self.loader = PDFLoader(data_dir=config.DATA_DIR)
        self.chunker = RecursiveChunker()
        self.embedder = HuggingFaceEmbedder()
        self.vector_store = ChromaVectorStore()

        if not config.GROQ_API_KEY:
            raise RuntimeError(
                "GROQ_API_KEY is not set. Copy .env.example to .env and add your key, "
                "or export GROQ_API_KEY in your shell."
            )
        self.groq_client = Groq(api_key=config.GROQ_API_KEY)

    # ------------------------------------------------------------------
    # Ingestion: PDFs -> Documents -> Chunks -> embeddings -> ChromaDB
    # ------------------------------------------------------------------
    def ingest_directory(self, directory: str | None = None, reset: bool = False) -> int:
        """Ingest every PDF in a directory. Returns number of chunks stored."""
        if reset:
            self.vector_store.reset()

        documents = self.loader.load_directory(directory)
        return self._ingest_documents(documents)

    def ingest_files(self, pdf_paths: list[str], reset: bool = False) -> int:
        """Ingest a specific list of PDF file paths. Returns number of chunks stored."""
        if reset:
            self.vector_store.reset()

        documents = []
        for path in pdf_paths:
            documents.extend(self.loader.load_pdf(path))
        return self._ingest_documents(documents)

    def _ingest_documents(self, documents) -> int:
        chunks = self.chunker.chunk_documents(documents)
        chunks = self.embedder.embed_chunks(chunks)
        self.vector_store.add_chunks(chunks)
        return len(chunks)

    # ------------------------------------------------------------------
    # Querying: question -> retrieve -> generate
    # ------------------------------------------------------------------
    def retrieve(self, question: str, top_k: int = config.TOP_K) -> list[dict]:
        """Retrieve the top_k most relevant chunks for a question."""
        query_embedding = self.embedder.embed_query(question)
        return self.vector_store.query(query_embedding, top_k=top_k)

    def query(self, question: str, top_k: int = config.TOP_K) -> dict:
        """
        Full RAG query: retrieve relevant chunks, then ask Groq's LLM
        to answer the question using only that context.

        Returns a dict: {"answer": str, "sources": list[dict]}
        """
        hits = self.retrieve(question, top_k=top_k)

        if not hits:
            return {
                "answer": (
                    "I couldn't find any relevant information -- have you ingested "
                    "any PDFs yet?"
                ),
                "sources": [],
            }

        context = self._build_context(hits)
        answer = self._generate_answer(question, context)

        return {"answer": answer, "sources": hits}

    def _build_context(self, hits: list[dict]) -> str:
        blocks = []
        for i, hit in enumerate(hits, start=1):
            source = hit["metadata"].get("source", "unknown")
            page = hit["metadata"].get("page", "?")
            blocks.append(f"[Source {i}: {source}, page {page}]\n{hit['content']}")
        return "\n\n---\n\n".join(blocks)

    def _generate_answer(self, question: str, context: str) -> str:
        user_prompt = f"Context:\n{context}\n\nQuestion: {question}"

        response = self.groq_client.chat.completions.create(
            model=config.GROQ_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=config.GROQ_TEMPERATURE,
            max_tokens=config.GROQ_MAX_TOKENS,
        )
        return response.choices[0].message.content


if __name__ == "__main__":
    # Quick manual end-to-end test: python rag_pipeline.py
    pipeline = RAGPipeline()

    print(f"Ingesting PDFs from {config.DATA_DIR} ...")
    num_chunks = pipeline.ingest_directory(reset=True)
    print(f"Stored {num_chunks} chunks in ChromaDB.\n")

    question = "What is this document about?"
    result = pipeline.query(question)

    print(f"Q: {question}")
    print(f"A: {result['answer']}\n")
    print("Sources used:")
    for s in result["sources"]:
        print(f"  - {s['metadata'].get('source')} (page {s['metadata'].get('page')})")
