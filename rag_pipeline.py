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
from candidate_filter import CandidateRegistry, match_candidates
from config import config


SYSTEM_PROMPT = """You are a helpful assistant that answers questions strictly \
using the provided context, which was retrieved from the user's PDF documents.

Rules:
- Only use information found in the context below. Do not use outside knowledge.
- If the answer isn't in the context, say clearly that you couldn't find it in \
the provided documents. Do not make anything up.
- When possible, mention which source/page the information came from.
- Be concise and direct.
- The context may contain chunks from MULTIPLE different people's documents \
(each source block is labeled with the person's name when known). NEVER merge, \
average, or guess facts across two different named people -- a fact belongs \
only to the person its source block names. If the question asks about one \
named person, answer only using that person's labeled block(s) and ignore the \
others entirely. If the question doesn't name a specific person but the context \
contains more than one person's blocks, answer separately per person, clearly \
labeled (e.g. "**Anirudh Kulkarni:** ... / **Priya Sharma:** ..."), rather than \
blending their information into one answer.
"""


class RAGPipeline:
    def __init__(self):
        self.loader = PDFLoader(data_dir=config.DATA_DIR)
        self.chunker = RecursiveChunker()
        self.embedder = HuggingFaceEmbedder()
        self.vector_store = ChromaVectorStore()
        self.candidates = CandidateRegistry(config.CANDIDATES_FILE)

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
            self.candidates.reset()

        documents = self.loader.load_directory(directory)
        return self._ingest_documents(documents)

    def ingest_files(self, pdf_paths: list[str], reset: bool = False) -> int:
        """Ingest a specific list of PDF file paths. Returns number of chunks stored."""
        if reset:
            self.vector_store.reset()
            self.candidates.reset()

        documents = []
        for path in pdf_paths:
            documents.extend(self.loader.load_pdf(path))
        return self._ingest_documents(documents)

    def _ingest_documents(self, documents) -> int:
        self._assign_candidate_names(documents)
        chunks = self.chunker.chunk_documents(documents)
        chunks = self.embedder.embed_chunks(chunks)
        self.vector_store.add_chunks(chunks)
        return len(chunks)

    def _assign_candidate_names(self, documents) -> None:
        """
        Groups the incoming Documents by their source PDF filename, and
        tags every Document from a given file with the SAME
        `candidate_name` metadata field -- identified once per unique
        source (one Groq call, cached in self.candidates so re-ingesting
        the same file later doesn't re-ask).

        This is what gives every chunk an identity to filter on later in
        retrieve_smart(), instead of relying purely on semantic similarity
        to (incorrectly) keep different people's content apart.
        """
        by_source: dict[str, list] = {}
        for doc in documents:
            source = doc.metadata.get("source", "unknown")
            by_source.setdefault(source, []).append(doc)

        for source, docs in by_source.items():
            # Use the earliest page as the identifying sample -- resumes/CVs
            # almost always state the person's name on page 1.
            docs_sorted = sorted(docs, key=lambda d: d.metadata.get("page", 0))
            sample_text = docs_sorted[0].content[:1500]

            name = self.candidates.get_or_identify(source, sample_text, self.groq_client)
            for doc in docs:
                doc.metadata["candidate_name"] = name

    # ------------------------------------------------------------------
    # Querying: question -> retrieve -> generate
    # ------------------------------------------------------------------
    def retrieve(
        self,
        question: str,
        top_k: int = config.TOP_K,
        where: dict | None = None,
    ) -> list[dict]:
        """Retrieve the top_k most relevant chunks for a question, optionally
        scoped to a metadata filter (e.g. a specific candidate_name)."""
        query_embedding = self.embedder.embed_query(question)
        return self.vector_store.query(query_embedding, top_k=top_k, where=where)

    def retrieve_smart(self, question: str, top_k: int = config.TOP_K) -> tuple[list[dict], list[str]]:
        """
        The cross-contamination fix's entry point. Before doing any
        embedding search, checks the question for a known person's name
        (cheap, local, can't fail -- see candidate_filter.match_candidates).

        - Question names exactly one known person -> retrieval is scoped to
          ONLY that person's chunks via a ChromaDB `where` filter. A
          wrong-person chunk literally cannot be returned, no matter how
          similar its embedding looks.
        - Question names multiple known people (a comparison question) ->
          scoped to the union of those people's chunks via `$in`.
        - Question names no known person -> falls back to plain similarity
          search across everyone (unchanged behavior); the system prompt's
          anti-blending rule and _build_context()'s per-person labeling
          handle this case instead.

        Returns (hits, matched_candidate_names).
        """
        known = self.candidates.known_names()
        matched = match_candidates(question, known)

        if len(matched) == 1:
            where = {"candidate_name": matched[0]}
        elif len(matched) > 1:
            where = {"candidate_name": {"$in": matched}}
        else:
            where = None

        hits = self.retrieve(question, top_k=top_k, where=where)
        return hits, matched

    def query(self, question: str, top_k: int = config.TOP_K) -> dict:
        """
        Full RAG query: retrieve relevant chunks, then ask Groq's LLM
        to answer the question using only that context.

        Returns a dict: {"answer": str, "sources": list[dict]}
        """
        hits, _matched = self.retrieve_smart(question, top_k=top_k)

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
            candidate = hit["metadata"].get("candidate_name")
            who = f"{candidate} -- " if candidate and candidate != "Unknown" else ""
            blocks.append(f"[Source {i}: {who}{source}, page {page}]\n{hit['content']}")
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
