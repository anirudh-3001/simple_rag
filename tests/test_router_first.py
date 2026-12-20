"""
Router-first design: the router decides from a document catalog before any
document search; retrieval runs only on the rag route; if the documents don't
answer, rag hands the question to web search (or the LLM). Offline, no keys.
"""
import json
from types import SimpleNamespace

import pytest

import graph as graph_module
from catalog import DocumentCatalog
from config import config
from flow_diagram import build_flow_html
from router import Router
from test_trends_route import FakeGroq, FakeTavily

HIT = [{"content": "Annual Leave: 24 days per year. Up to 8 days carry forward.", "distance": 0.31,
        "metadata": {"source": "HR_Leave_Policy.pdf", "page": 3}}]


class FakeCatalog:
    def __init__(self, text="- HR_Leave_Policy.pdf (6 pages): Company leave policy. Topics: annual leave."):
        self.text = text

    def as_prompt_text(self, max_docs=40):
        return self.text

    def __len__(self):
        return 1 if self.text else 0


class Pipeline:
    """Records every document search, so tests can prove when retrieval did NOT run."""

    def __init__(self, groq, rag_answer="You get 24 days of annual leave.", hits=HIT, names=()):
        self.groq_client, self.rag_answer, self.hits = groq, rag_answer, hits
        self.retrieved, self.prompts = [], []
        self.catalog = FakeCatalog()
        self.candidates = SimpleNamespace(known_names=lambda: list(names))

    def retrieve_smart(self, question, top_k=4):
        self.retrieved.append(question)
        return self.hits, []

    def _build_context(self, hits):
        return "\n".join(h["content"] for h in hits)

    def _generate_answer(self, question, context, system_prompt=None):
        self.prompts.append(system_prompt)
        return self.rag_answer


class RecordingRouter:
    def __init__(self, route):
        self.route, self.calls = route, []

    def decide(self, question, catalog, matched_candidates=None):
        self.calls.append((question, catalog, matched_candidates))
        return {"route": self.route, "reason": f"Router picked {self.route}."}


def make(route, tavily_on=True, **pipeline_kwargs):
    groq = FakeGroq("fallback answer")
    pipeline = Pipeline(groq, **pipeline_kwargs)
    router = RecordingRouter(route)
    g = graph_module.RAGRouterGraph(pipeline=pipeline, web_search=FakeTavily(enabled=tavily_on), router=router)
    return g, pipeline, router, groq


# ---------------------------------------------------------------- no search unless rag
@pytest.mark.parametrize("route", ["web", "llm", "trends"])
def test_documents_are_not_searched_off_the_rag_route(route):
    g, pipeline, *_ = make(route, tavily_on=False)
    nodes = [n for n, _ in g.run_streaming("question")]
    assert "retrieve" not in nodes and pipeline.retrieved == []


def test_rag_route_searches_then_answers():
    g, pipeline, *_ = make("rag")
    nodes = [n for n, _ in g.run_streaming("How many leave days?")]
    assert nodes == ["input_guard", "router", "retrieve", "rag", "output_guard"]
    result = g.run("How many leave days?")
    assert result["route"] == "rag" and "24 days" in result["answer"] and not result["rag_fallback"]
    assert "NOT_FOUND" in pipeline.prompts[0]          # rag is asked to signal "not in the documents"


def test_router_gets_catalog_and_named_people():
    g, pipeline, router, _ = make("llm", names=["Anirudh Kulkarni"])
    result = g.run("What are Anirudh Kulkarni's projects?")
    question, catalog, matched = router.calls[0]
    assert "HR_Leave_Policy.pdf" in catalog and matched == ["Anirudh Kulkarni"]
    assert result["catalog_docs"] == 1


# ---------------------------------------------------------------- fallback
def test_not_found_falls_back_to_web():
    g, *_ = make("rag", rag_answer="NOT_FOUND")
    nodes = [n for n, _ in g.run_streaming("What is the CEO's salary?")]
    assert nodes == ["input_guard", "router", "retrieve", "rag", "web", "output_guard"]
    result = g.run("What is the CEO's salary?")
    assert result["route"] == "web" and result["rag_fallback"] is True
    assert "didn't answer" in result["route_reason"] and result["answer"] == "fallback answer"
    assert result["sources"] and result["sources"][0]["detail"] == "https://example.com/groq"


def test_not_found_without_tavily_falls_back_to_llm():
    g, *_ = make("rag", tavily_on=False, rag_answer="**NOT_FOUND**")
    result = g.run("Explain the claim process")
    assert result["route"] == "llm" and result["rag_fallback"] and "general knowledge" in result["route_reason"]


def test_empty_search_falls_back_without_a_groq_rag_call():
    g, pipeline, _, groq = make("rag", hits=[])
    result = g.run("anything")
    assert result["route"] == "web" and pipeline.prompts == []


def test_named_person_never_falls_back_to_the_web():
    g, *_ = make("rag", rag_answer="NOT_FOUND", names=["Anirudh Kulkarni"])
    result = g.run("What is Anirudh Kulkarni's CGPA?")
    assert result["route"] == "rag" and result["answer"] == "I couldn't find that in your documents."


def test_fallback_can_be_switched_off(monkeypatch):
    monkeypatch.setattr(config, "RAG_FALLBACK_ENABLED", False)
    g, *_ = make("rag", rag_answer="NOT_FOUND")
    result = g.run("What is the CEO's salary?")
    assert result["route"] == "rag" and "couldn't find" in result["answer"]


# ---------------------------------------------------------------- router
def test_router_prompt_shows_catalog_not_chunks():
    groq = FakeGroq(json.dumps({"route": "rag", "reason": "Leave policy is catalogued."}))
    decision = Router(groq, True).decide("How many leave days?", FakeCatalog().text)
    user = groq.calls[0]["messages"][-1]["content"]
    system = groq.calls[0]["messages"][0]["content"]
    assert decision["route"] == "rag" and "Document catalog:" in user and "HR_Leave_Policy.pdf" in user
    assert "CATALOG" in system and "Excerpt" not in user


def test_router_cannot_pick_rag_with_no_documents():
    groq = FakeGroq(json.dumps({"route": "rag", "reason": "x"}))
    assert Router(groq, True).decide("leave days?", "")["route"] == "llm"


# ---------------------------------------------------------------- catalog
def describe_reply(kwargs):
    return json.dumps({"summary": "Company leave policy covering annual and sick leave.",
                       "topics": ["annual leave", "sick leave", "carry forward"]})


def test_catalog_describes_once_caches_and_persists(tmp_path):
    path = tmp_path / "catalog.json"
    groq = FakeGroq(describe_reply)
    cat = DocumentCatalog(str(path))
    cat.add("HR_Leave_Policy.pdf", "Leave policy text", groq, owner="Unknown", pages=6)
    cat.add("HR_Leave_Policy.pdf", "Leave policy text", groq, owner="Unknown", pages=6)
    assert len(groq.calls) == 1                                   # second add is a cache hit
    again = DocumentCatalog(str(path))                            # reloaded from disk
    text = again.as_prompt_text()
    assert "HR_Leave_Policy.pdf (6 pages): Company leave policy" in text and "sick leave" in text
    again.reset()
    assert len(again) == 0 and not path.exists()


def test_catalog_falls_back_when_groq_fails(tmp_path):
    cat = DocumentCatalog(str(tmp_path / "c.json"))
    entry = cat.add("NDA.pdf", "This Non-Disclosure Agreement is made between...", FakeGroq(fail=True),
                    owner="Anirudh Kulkarni", pages=3)
    assert "NDA.pdf" in entry["summary"] and "Non-Disclosure" in entry["summary"]
    assert "owner: Anirudh Kulkarni" in cat.as_prompt_text()


def test_large_catalog_is_capped(tmp_path):
    cat = DocumentCatalog(str(tmp_path / "c.json"))
    cat._map = {f"doc{i:03}.pdf": {"summary": "s", "topics": ["claims" if i % 2 else "leave"], "owner": "", "pages": 1}
                for i in range(500)}
    text = cat.as_prompt_text(max_docs=40)
    assert len(text.splitlines()) == 41 and "460 more documents" in text and "claims" in text


def test_ingest_adds_each_file_to_the_catalog(tmp_path):
    import rag_pipeline
    pipe = object.__new__(rag_pipeline.RAGPipeline)
    pipe.groq_client = FakeGroq(describe_reply)
    pipe.candidates = SimpleNamespace(get_or_identify=lambda source, text, groq: "Unknown")
    pipe.catalog = DocumentCatalog(str(tmp_path / "c.json"))
    docs = [SimpleNamespace(content=f"page {p} of the leave policy", metadata={"source": "HR.pdf", "page": p})
            for p in (1, 2, 3)]
    pipe._assign_candidate_names(docs)
    assert pipe.catalog.entries()["HR.pdf"]["pages"] == 3


# ---------------------------------------------------------------- flow diagram
def test_flow_diagram_shows_rag_tried_then_web():
    html = build_flow_html("q", 4, 0.42, [], "web", "reason", searched_docs=True, rag_fallback=True)
    assert "RAG — tried" in html and "didn't answer" in html and "Web Search  ✓ taken" in html
    assert "Retrieve" not in html.split("Router")[0]               # no search box before the router


@pytest.mark.filterwarnings("ignore::DeprecationWarning")  # raised inside chromadb with newer pydantic
def test_existing_collection_gets_a_catalog(tmp_path):
    """A chroma_db ingested before the catalog existed must still be routable to rag."""
    import rag_pipeline
    from vector_store import ChromaVectorStore
    from document import Chunk
    store = ChromaVectorStore(persist_dir=str(tmp_path / "db"), collection_name="test_docs")
    chunks = []
    for src, owner, n in [("HR_Leave_Policy.pdf", "Unknown", 3), ("resume.pdf", "Anirudh Kulkarni", 2)]:
        for page in range(1, n + 1):
            c = Chunk(content=f"{src} page {page} text", metadata={"source": src, "page": page, "candidate_name": owner},
                      chunk_id=f"{src}-{page}")
            c.embedding = [0.1 * page, 0.2, 0.3]
            chunks.append(c)
    store.add_chunks(chunks)
    pipe = object.__new__(rag_pipeline.RAGPipeline)
    pipe.vector_store, pipe.groq_client = store, FakeGroq(describe_reply)
    pipe.catalog = DocumentCatalog(str(tmp_path / "catalog.json"))
    assert pipe.ensure_catalog() == 2 and pipe.ensure_catalog() == 0      # second run: nothing missing
    entries = pipe.catalog.entries()
    assert entries["HR_Leave_Policy.pdf"]["pages"] == 3 and entries["resume.pdf"]["owner"] == "Anirudh Kulkarni"
