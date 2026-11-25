"""
generate_diagram.py
--------------------
Utility script: prints the Mermaid diagram source for the actual, current
LangGraph graph defined in graph.py. Re-run this anytime you change the
graph's nodes/edges to get an up-to-date diagram (e.g. to paste into a new
artifact, a wiki page, or a README).

Avoids downloading the real embedding model / calling real APIs just to
inspect the graph's structure -- it stubs out the embedder and Groq client,
since building the diagram only needs the graph's shape, not working
credentials.

Run with:  python generate_diagram.py
"""

import os
from unittest.mock import MagicMock, patch

# Only needed so RAGPipeline's own "is a key configured?" check passes --
# the actual Groq class is mocked below, so this placeholder value is never
# sent anywhere or used to call a real API.
os.environ.setdefault("GROQ_API_KEY", "diagram-only-placeholder-not-a-real-key")

import embedder as embedder_module


class _FakeEmbedder:
    def __init__(self, *a, **kw):
        self.embedding_dim = 384

    def embed_query(self, q):
        return [0.0] * 384


embedder_module.HuggingFaceEmbedder = _FakeEmbedder
import rag_pipeline as rp_module
rp_module.HuggingFaceEmbedder = _FakeEmbedder

with patch("rag_pipeline.Groq", return_value=MagicMock()):
    from graph import RAGRouterGraph
    _graph = RAGRouterGraph()

if __name__ == "__main__":
    print(_graph.get_mermaid())
