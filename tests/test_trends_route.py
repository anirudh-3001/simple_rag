"""
Tests for the 4-way router (rag / web / llm / trends) and the Insurance Trend
Analyzer node. Everything external is faked: no API keys, no network, no models.

Run:  python -m pytest tests -q
"""
import json
from datetime import date, timedelta
from email.utils import format_datetime
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

import trend_node
from config import config
from router import Router
from trend_node import TrendAnalyzer, results_to_posts

ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------- fakes
class FakeGroq:
    """Mimics groq_client.chat.completions.create(); replies from a list or a function."""

    def __init__(self, reply="ok", fail=False):
        self.reply, self.fail, self.calls = reply, fail, []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        if self.fail:
            raise RuntimeError("groq down")
        text = self.reply(kwargs) if callable(self.reply) else self.reply
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text))])


def news_results(n=60):
    """Tavily-style news results built from the trend analyzer's own sample posts,
    dated over the last 3 weeks so growth can be measured."""
    posts = json.loads((ROOT / "insurance_trends" / "sample_data" / "posts.json").read_text(encoding="utf-8"))
    results = []
    for i, p in enumerate(posts[:n]):
        day = datetime.now(timezone.utc) - timedelta(days=i % 21)
        results.append({"title": p["text"][:60], "url": f"https://news.example.com/a{i}",
                        "content": p["text"], "score": 0.5 + (i % 5) / 10,
                        "published_date": format_datetime(day)})
    return results


class FakeTavily:
    def __init__(self, results=None, enabled=True):
        self.enabled, self._results, self.queries = enabled, results or [], []

    def search_detailed(self, query, **kwargs):
        self.queries.append((query, kwargs))
        # spread the results across the calls so dedupe + collection are exercised
        return self._results if len(self.queries) == 1 else self._results[:5]

    def search(self, query, **kwargs):
        return [{"title": "Groq news", "url": "https://example.com/groq", "content": "Groq launched a model."}]


# ---------------------------------------------------------------- router
def router_reply(route, reason="because"):
    return FakeGroq(reply=json.dumps({"route": route, "reason": reason}))


HIT = [{"content": "Annual leave policy: employees get 24 days.", "distance": 0.4, "metadata": {}}]
CATALOG = "- HR_Leave_Policy.pdf (6 pages): Company leave policy. Topics: annual leave, sick leave."


@pytest.mark.parametrize("route", ["rag", "web", "llm", "trends"])
def test_router_accepts_all_four_routes(route):
    decision = Router(router_reply(route), web_search_enabled=True).decide("q", CATALOG)
    assert decision["route"] == route


def test_router_unknown_route_falls_back_to_llm():
    assert Router(router_reply("banana"), True).decide("q", CATALOG)["route"] == "llm"


def test_router_prompt_describes_trends():
    groq = router_reply("trends")
    Router(groq, True).decide("what's trending in insurance?", CATALOG)
    system = groq.calls[0]["messages"][0]["content"]
    assert '"trends"' in system and "FOUR" in system


def test_router_trends_without_tavily_explains_sample_data():
    decision = Router(router_reply("trends"), web_search_enabled=False).decide("q", CATALOG)
    assert decision["route"] == "trends" and "sample dataset" in decision["reason"]


def test_named_person_shortcut_still_wins():
    decision = Router(router_reply("trends"), True).decide("q", CATALOG, matched_candidates=["Anirudh"])
    assert decision["route"] == "rag"


# ---------------------------------------------------------------- Tavily -> posts
def test_results_to_posts_maps_platform_date_and_dedupes():
    results = [
        {"title": "Claim rejected", "url": "https://www.reddit.com/r/Insurance/x", "content": "My claim was rejected",
         "score": 0.83, "published_date": "Tue, 11 Mar 2025 17:00:00 GMT"},
        {"title": "Dup", "url": "https://www.reddit.com/r/Insurance/x", "content": "same url"},
        {"title": "Premium hike", "url": "https://news.site.in/p", "content": "Premiums rise",
         "score": 0.5, "published_date": "2026-11-01T10:00:00Z"},
        {"title": "No date", "url": "https://x.com/u/1", "content": "scam call otp"},
    ]
    posts = results_to_posts(results)
    assert [p["platform"] for p in posts] == ["reddit", "news", "twitter"]
    assert posts[0]["timestamp"] == "2025-03-11" and posts[0]["engagement"] == 83
    assert posts[1]["timestamp"] == "2026-11-01"
    assert posts[2]["timestamp"] == date.today().isoformat()
    assert posts[0]["source"].startswith("https://")


# ---------------------------------------------------------------- trend node
def test_trend_node_with_live_tavily_results():
    groq, tavily = FakeGroq(reply="Here are the insurance trends."), FakeTavily(news_results())
    out = TrendAnalyzer(groq, tavily).run("What's trending in insurance?")
    assert "live Tavily" in out["trend_data_source"]
    assert len(out["trends"]) >= 3
    assert out["answer"].startswith("Here are the insurance trends.")
    assert "| # | Trend |" in out["answer"]                       # trend table appended
    assert out["sources"] and all(s["detail"].startswith("https://") for s in out["sources"])
    # searches: the question + every configured topic + one reddit search
    assert len(tavily.queries) == 1 + len(config.TRENDS_QUERIES) + int(config.TRENDS_INCLUDE_REDDIT)
    assert tavily.queries[0][0] == "What's trending in insurance?"
    assert tavily.queries[-1][1].get("include_domains") == ["reddit.com"]
    # exactly one Groq call (rule-based engine), grounded in the report
    assert len(groq.calls) == 1
    assert "Data source: live Tavily" in groq.calls[0]["messages"][1]["content"]


def test_trend_node_without_tavily_uses_sample_data():
    out = TrendAnalyzer(FakeGroq("ok"), FakeTavily(enabled=False)).run("insurance trends?")
    assert out["trend_data_source"].startswith("offline sample dataset")
    assert len(out["trends"]) == 9


def test_trend_node_too_few_results_falls_back():
    out = TrendAnalyzer(FakeGroq("ok"), FakeTavily(news_results(3))).run("trends")
    assert "only" in out["trend_data_source"] and len(out["trends"]) == 9


def test_trend_node_groq_failure_still_answers():
    out = TrendAnalyzer(FakeGroq(fail=True), FakeTavily(enabled=False)).run("trends")
    assert "found 9 trends" in out["answer"] and "HIGH-risk" in out["answer"]
    assert "| # | Trend |" in out["answer"]


def test_trend_node_never_raises(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("pipeline exploded")
    monkeypatch.setattr(trend_node, "run_pipeline", boom)
    out = TrendAnalyzer(FakeGroq("ok"), FakeTavily(enabled=False)).run("trends")
    assert "failed" in out["answer"] and out["trends"] == []


# ---------------------------------------------------------------- the whole graph
class FakePipeline:
    def __init__(self, groq):
        self.groq_client = groq

    def retrieve_smart(self, question, top_k=4):
        return HIT, []

    def _build_context(self, hits):
        return hits[0]["content"]

    def _generate_answer(self, question, context, system_prompt=None):
        return "From your documents: 24 days."


class FixedRouter:
    def __init__(self, route):
        self.route = route

    def decide(self, question, catalog, matched_candidates=None):
        return {"route": self.route, "reason": f"test routes to {self.route}"}


def build_graph(route):
    from graph import RAGRouterGraph
    groq = FakeGroq(reply="answer text")
    tavily = FakeTavily(enabled=False)
    tavily.enabled = True  # web path uses search(); trend path gets [] -> sample data
    tavily._results = []
    return RAGRouterGraph(pipeline=FakePipeline(groq), web_search=tavily, router=FixedRouter(route))


@pytest.mark.parametrize("route,expect", [
    ("rag", "From your documents"), ("web", "answer text"), ("llm", "answer text"), ("trends", "Trend overview")])
def test_graph_runs_each_route(route, expect):
    graph = build_graph(route)
    nodes = [name for name, _ in graph.run_streaming("question")]
    expected = ["input_guard", "router", "retrieve", "rag"] if route == "rag" else ["input_guard", "router", route]
    assert nodes == expected + ["output_guard"]
    result = graph.run("question")
    assert result["route"] == route and expect in result["answer"]
    if route == "trends":
        assert len(result["trends"]) == 9 and result["trend_data_source"]


def test_graph_structure_has_four_branches():
    mermaid = build_graph("llm").get_mermaid()
    for edge in ["router -. &nbsp;rag&nbsp; .-> retrieve", "retrieve --> rag", "router -.-> web",
                 "router -.-> llm", "router -.-> trends", "rag -.-> web", "rag -.-> llm",
                 "trends --> output_guard", "output_guard --> __end__"]:
        assert edge in mermaid


# ---------------------------------------------------------------- the packaged analyzer
def test_packaged_analyzer_reproduces_standalone_results():
    from insurance_trends.pipeline import run_pipeline
    out, _ = run_pipeline(engine="rule-based")
    assert [(t["industry_tag"], t["volume"]) for t in out["trends"]][:3] == [
        ("Claims Experience", 81), ("Premium & Pricing", 49), ("Regulatory/Policy Update", 36)]


def test_knowledge_bundle_is_found_and_valid():
    from insurance_trends.knowledge import insurance_kb as kb
    from insurance_trends.knowledge.okf import validate_bundle
    errors, warnings = validate_bundle(kb.bundle_dir())
    assert errors == [] and warnings == [] and len(kb.categories()) == 10


def test_llm_client_works_with_pinned_groq_sdk():
    """groq==0.13.1 has no reasoning_effort kwarg: it must travel in extra_body."""
    from insurance_trends.agents.llm_client import GroqClient
    from insurance_trends.agents.trend_intelligence_agent import TREND_SCHEMA
    args = GroqClient(api_key="x")._request_args("openai/gpt-oss-120b", "p", TREND_SCHEMA)
    assert "reasoning_effort" not in args and args["extra_body"]["reasoning_effort"] == "low"
    import inspect, groq
    params = inspect.signature(groq.Groq(api_key="x").chat.completions.create).parameters
    for key in args:                       # every argument we send is accepted by this SDK version
        assert key in params or key == "extra_body"


def test_search_detailed_sends_only_params_tavily_accepts():
    import inspect
    from tavily import TavilyClient
    from web_search import TavilySearch
    ts = TavilySearch(api_key="tvly-test")
    sent = {}

    def fake_search(**kwargs):
        sent.update(kwargs)
        return {"results": [{"title": "T", "url": "https://a.b/c", "content": "C", "score": 0.7,
                             "published_date": "Tue, 11 Mar 2025 17:00:00 GMT"}]}

    ts.client.search = fake_search
    out = ts.search_detailed("insurance scam", max_results=10, topic="general",
                             time_range="month", include_domains=["reddit.com"])
    accepted = inspect.signature(TavilyClient.search).parameters
    assert all(k in accepted for k in sent)
    assert sent["include_domains"] == ["reddit.com"] and sent["topic"] == "general"
    assert out[0]["published_date"].startswith("Tue") and out[0]["score"] == 0.7
