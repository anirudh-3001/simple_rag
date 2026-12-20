"""
config.py
---------
Central configuration for the whole RAG pipeline.
Every other module imports its settings from here, so this is the
one place you need to touch to tune chunk sizes, swap the embedding
model, change the Groq model, etc.
"""

import os
from dotenv import load_dotenv

# Load variables from a local .env file (if present) into the environment.
load_dotenv()


class Config:
    # ------------------------------------------------------------------
    # Paths
    # ------------------------------------------------------------------
    DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
    CHROMA_PERSIST_DIR = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "chroma_db"
    )
    COLLECTION_NAME = "pdf_rag_collection"
    # Per-source "who is this document about" cache -- see candidate_filter.py.
    # Kept alongside the ChromaDB persist dir so a "rebuild from scratch"
    # can wipe both together and never drift out of sync with each other.
    CANDIDATES_FILE = os.path.join(CHROMA_PERSIST_DIR, "candidates.json")
    # One-line summary per document, read by the router (see catalog.py)
    CATALOG_FILE = os.path.join(CHROMA_PERSIST_DIR, "catalog.json")

    # ------------------------------------------------------------------
    # Chunking (recursive character splitting)
    # ------------------------------------------------------------------
    CHUNK_SIZE = 1000          # characters per chunk
    CHUNK_OVERLAP = 150        # characters of overlap between consecutive chunks

    # ------------------------------------------------------------------
    # Embedding model (HuggingFace / sentence-transformers)
    #
    # BAAI/bge-small-en-v1.5 is used here because it is one of the
    # strongest small, open embedding models for retrieval/RAG use cases
    # (trained specifically with a retrieval objective, ranks highly on
    # the MTEB retrieval leaderboard for its size), while still being
    # small and fast enough to run on CPU (~130MB, 384-dim vectors).
    # ------------------------------------------------------------------
    EMBEDDING_MODEL_NAME = "BAAI/bge-small-en-v1.5"

    # BGE models recommend prefixing *queries* (not passages/documents)
    # with an instruction string. This measurably improves retrieval
    # quality for BGE models. Leave empty for models that don't need it.
    QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "

    # ------------------------------------------------------------------
    # Retrieval
    # ------------------------------------------------------------------
    TOP_K = 4  # number of chunks to retrieve per question

    # Hybrid search (see hybrid.py): vector search (meaning) + BM25 keyword search
    # (exact words: policy numbers, names, codes), merged with Reciprocal Rank Fusion.
    HYBRID_SEARCH = os.environ.get("HYBRID_SEARCH", "true").lower() != "false"
    HYBRID_CANDIDATES = 20   # how many hits EACH method contributes before fusion
    RRF_K = 60               # standard RRF constant; higher = flatter weighting of ranks

    # ------------------------------------------------------------------
    # Groq LLM
    # ------------------------------------------------------------------
    GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")
    # Groq's current flagship general-purpose model. Groq retires models
    # fairly often (e.g. llama-3.3-70b-versatile was retired 2026-08-16) --
    # if you ever hit a 404 "model_not_found" error, check
    # https://console.groq.com/docs/models for the current list and just
    # change this one line -- nothing else in the codebase needs to know
    # the model name.
    GROQ_MODEL = os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b")
    GROQ_TEMPERATURE = 0.2
    GROQ_MAX_TOKENS = 1024

    # ------------------------------------------------------------------
    # LangGraph router (rag vs. web-search vs. plain-LLM)
    # ------------------------------------------------------------------
    # Model used for the router's classification call. Kept separate from
    # GROQ_MODEL so you can point this at a smaller/cheaper/faster model
    # later if you want -- classification doesn't need your biggest model.
    ROUTER_MODEL = os.environ.get("ROUTER_MODEL", GROQ_MODEL)
    ROUTER_TEMPERATURE = 0.0  # deterministic classification, not creative writing
    # Router-first design: the router decides BEFORE any document search, using a
    # short catalog of your documents (one line each). Retrieval runs only on the
    # "rag" route. Above this many documents the router sees the first N lines plus
    # the most common topics of the rest, so its prompt stays small.
    ROUTER_CATALOG_MAX_DOCS = 40
    # If the rag route finds nothing useful in the documents, retry the question on
    # web search (or general knowledge when Tavily is off) instead of saying "not found".
    RAG_FALLBACK_ENABLED = os.environ.get("RAG_FALLBACK_ENABLED", "true").lower() != "false"

    # NOTE: there used to be a RAG_DISTANCE_THRESHOLD here that let the
    # router skip the classifier call whenever ChromaDB's raw distance
    # number looked "close enough". That was removed -- with only a
    # handful of PDFs in the collection, a small distance number does NOT
    # reliably mean the content is actually relevant (see router.py's
    # module docstring), and it caused unrelated questions to get routed
    # straight to RAG. The router now asks a Groq classifier that's shown a
    # catalog of your documents (and, on the rag route, the rag node checks
    # the actual retrieved text and falls back if it doesn't answer).

    # ------------------------------------------------------------------
    # Tavily (web search fallback)
    # ------------------------------------------------------------------
    TAVILY_API_KEY = os.environ.get("TAVILY_API_KEY", "")
    TAVILY_MAX_RESULTS = 4

    # ------------------------------------------------------------------
    # PII guardrails (see guardrails.py). Strategies: redact / mask / hash / block / keep
    # ------------------------------------------------------------------
    GUARDRAILS_ENABLED = os.environ.get("GUARDRAILS_ENABLED", "true").lower() != "false"
    # Applied to the QUESTION before it reaches ChromaDB, Groq or Tavily.
    PII_INPUT_RULES = {
        "credit_card": "block",   # refuse the question outright
        "aadhaar": "block",
        "pan": "redact",
        "email": "redact",
        "phone": "redact",
        "ip": "redact",
    }
    # Applied to every ANSWER and its sources before they are shown.
    # Your PDFs (e.g. resumes) contain contact details: set "email"/"phone" to
    # "keep" if your users are allowed to see them in full.
    PII_OUTPUT_RULES = {
        "credit_card": "mask",    # ****-****-****-1234
        "aadhaar": "mask",        # XXXX XXXX 1234
        "pan": "mask",            # ******234F
        "email": "mask",          # a***@domain.com
        "phone": "mask",          # ******3210
    }

    # ------------------------------------------------------------------
    # Insurance trend analyzer (the "trends" route; see trend_node.py)
    # ------------------------------------------------------------------
    # Searches Tavily runs to collect fresh insurance content. Each costs 1 Tavily
    # credit (free plan: 1,000/month). One trends question = these 8 searches
    # + the user's own question + 1 reddit.com search = 10 credits (~100 questions/month).
    TRENDS_QUERIES = [
        "health insurance claim rejected complaints",
        "insurance premium hike renewal",
        "insurance scam fraud OTP mis-selling",
        "IRDAI insurance new rules circular",
        "insurtech AI insurance claims app",
        "new term insurance health insurance plan launch",
        "floods cyclone insurance claims",
        "insurance company ad campaign brand ambassador",
    ]
    TRENDS_RESULTS_PER_QUERY = 10       # Tavily max is 20
    TRENDS_TIME_RANGE = "month"         # day / week / month / year
    TRENDS_INCLUDE_REDDIT = True        # one extra search restricted to reddit.com (closest to social posts)
    TRENDS_WINDOW = "7d"                # growth = last 7 days vs the 7 days before
    TRENDS_MIN_POSTS = 8                # fewer usable results than this -> fall back to the mock dataset
    # "rule-based": one Groq call writes the chat answer from the trend report (fast).
    # "groq": also let Groq write each trend's headline/summary (1 extra call per trend, slower).
    TRENDS_ENGINE = os.environ.get("TRENDS_ENGINE", "rule-based")


config = Config()
