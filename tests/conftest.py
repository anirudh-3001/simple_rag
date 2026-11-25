"""Shared test setup. Tests never call Groq or Tavily and never load the embedding model."""
import os
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("GROQ_API_KEY", "test-placeholder-not-a-real-key")

# If sentence-transformers isn't installed (e.g. a slim CI box), stub it: the graph
# tests below never embed anything, they inject a fake pipeline instead.
try:
    import sentence_transformers  # noqa: F401
except ImportError:
    stub = types.ModuleType("sentence_transformers")

    class SentenceTransformer:
        def __init__(self, *a, **k):
            pass

    stub.SentenceTransformer = SentenceTransformer
    sys.modules["sentence_transformers"] = stub
