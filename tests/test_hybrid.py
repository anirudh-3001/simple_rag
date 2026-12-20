"""Hybrid search: BM25 keyword search + vector search, merged with Reciprocal Rank Fusion."""
import pytest

from config import config
from hybrid import BM25Index, reciprocal_rank_fusion, tokenize

CHUNKS = [
    ("c1", "Annual Leave: every employee gets 24 days of paid leave per year.", {"source": "HR.pdf", "candidate_name": "Unknown"}),
    ("c2", "Policy HR-POL-017 covers remote work and home office allowance.", {"source": "HR.pdf", "candidate_name": "Unknown"}),
    ("c3", "Sick leave: up to 12 days with a medical certificate.", {"source": "HR.pdf", "candidate_name": "Unknown"}),
    ("c4", "Anirudh Kulkarni built a Kavach claims dashboard in Streamlit.", {"source": "resume.pdf", "candidate_name": "Anirudh Kulkarni"}),
]


def index():
    idx = BM25Index()
    for cid, text, meta in CHUNKS:
        idx.add(cid, text, meta)
    return idx


def test_tokenize_keeps_codes_whole_and_split():
    toks = tokenize("What does HR-POL-017 say?")
    assert "hr-pol-017" in toks and "pol" in toks and "017" in toks and "what" not in toks


def test_bm25_finds_exact_code_and_rare_words():
    assert index().search("what is in hr-pol-017")[0]["chunk_id"] == "c2"
    assert index().search("POL 017")[0]["chunk_id"] == "c2"
    assert index().search("kavach")[0]["chunk_id"] == "c4"
    assert index().search("quantum physics") == []


def test_bm25_respects_the_person_filter():
    hits = index().search("leave dashboard claims", where={"candidate_name": "Anirudh Kulkarni"})
    assert [h["chunk_id"] for h in hits] == ["c4"]
    hits = index().search("leave", where={"candidate_name": {"$in": ["Unknown"]}})
    assert {h["chunk_id"] for h in hits} == {"c1", "c3"}


def test_rrf_rewards_agreement_and_keeps_single_method_finds():
    vec = [{"chunk_id": "c1", "distance": 0.2}, {"chunk_id": "c3", "distance": 0.3}, {"chunk_id": "c4", "distance": 0.6}]
    kw = [{"chunk_id": "c2", "distance": None}, {"chunk_id": "c1", "distance": None}]
    fused = reciprocal_rank_fusion(vec, kw, top_k=3)
    assert fused[0]["chunk_id"] == "c1" and fused[0]["found_by"] == "both" and fused[0]["distance"] == 0.2
    by_id = {h["chunk_id"]: h for h in fused}
    assert by_id["c2"]["found_by"] == "keyword" and by_id["c3"]["found_by"] == "meaning"


# ---------------------------------------------------------------- through the real pipeline + ChromaDB
class MeaningOnlyEmbedder:
    """Fake embeddings that know 'leave' but have no idea what HR-POL-017 is,
    like a real embedding model that has never seen that code."""

    def embed_query(self, q):
        return [1.0, 0.0, 0.1] if "leave" in q.lower() else [0.0, 1.0, 0.0]


@pytest.fixture
def pipeline(tmp_path):
    import rag_pipeline
    from document import Chunk
    from vector_store import ChromaVectorStore
    store = ChromaVectorStore(persist_dir=str(tmp_path / "db"), collection_name="hybrid_test")
    vectors = {"c1": [1.0, 0.0, 0.0], "c2": [0.0, 0.0, 1.0], "c3": [0.9, 0.1, 0.0], "c4": [0.0, 1.0, 0.1]}
    chunks = []
    for cid, text, meta in CHUNKS:
        c = Chunk(content=text, metadata=meta, chunk_id=cid)
        c.embedding = vectors[cid]
        chunks.append(c)
    store.add_chunks(chunks)
    pipe = object.__new__(rag_pipeline.RAGPipeline)
    pipe.vector_store, pipe.embedder, pipe._keyword_index = store, MeaningOnlyEmbedder(), None
    return pipe


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_hybrid_finds_the_code_that_vector_search_misses(pipeline, monkeypatch):
    monkeypatch.setattr(config, "HYBRID_SEARCH", False)
    plain = pipeline.retrieve("What does HR-POL-017 say about remote work?", top_k=1)
    monkeypatch.setattr(config, "HYBRID_SEARCH", True)
    hybrid = pipeline.retrieve("What does HR-POL-017 say about remote work?", top_k=1)
    assert plain[0]["chunk_id"] != "c2"
    assert hybrid[0]["chunk_id"] == "c2" and hybrid[0]["found_by"] in ("keyword", "both")


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_hybrid_still_finds_by_meaning(pipeline):
    hits = pipeline.retrieve("How much leave do I get?", top_k=2)
    assert hits[0]["chunk_id"] == "c1" and hits[0]["found_by"] == "both"


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_hybrid_with_person_filter_and_more_candidates_than_chunks(pipeline):
    hits = pipeline.retrieve("dashboard", top_k=4, where={"candidate_name": "Anirudh Kulkarni"})
    assert [h["chunk_id"] for h in hits] == ["c4"]


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_keyword_index_is_rebuilt_after_ingest(pipeline):
    assert len(pipeline.keyword_index) == 4
    pipeline._keyword_index = None            # what _ingest_documents does after adding chunks
    from document import Chunk
    c = Chunk(content="Maternity leave is 26 weeks.", metadata={"source": "HR.pdf"}, chunk_id="c5")
    c.embedding = [1.0, 0.0, 0.0]
    pipeline.vector_store.add_chunks([c])
    assert pipeline.keyword_index.search("maternity")[0]["chunk_id"] == "c5"
