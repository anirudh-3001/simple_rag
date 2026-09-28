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

from unittest.mock import MagicMock, patch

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
