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

    # ------------------------------------------------------------------
    # Groq LLM
    # ------------------------------------------------------------------
    GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")
    # Groq's current flagship general-purpose model. If Groq deprecates
    # this model name in the future, just change it here -- nothing
    # else in the codebase needs to know the model name.
    GROQ_MODEL = os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b")
    GROQ_TEMPERATURE = 0.2
    GROQ_MAX_TOKENS = 1024


config = Config()
