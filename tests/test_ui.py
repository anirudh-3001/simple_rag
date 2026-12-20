"""The themed UI helpers and the structured source fields they rely on. Offline."""
import graph as graph_module
import ui_components as ui
from test_trends_route import FakeGroq, FakeTavily
from test_router_first import Pipeline, RecordingRouter


def test_growth_handles_missing_history_and_rounds():
    assert "n/a" in ui.growth(None)
    assert "+67%" in ui.growth(66.6) and "−27%" in ui.growth(-27.4)


def test_pii_rules_accept_every_strategy():
    out = ui.pii_rules([("Email", "redact"), ("PAN", "hash"), ("Card", "block"), ("Phone", "keep")])
    assert "HASH" in out and "ia-act--hash" in out and "KEEP" in out


def test_snippets_are_single_line_html():
    """Streamlit's markdown breaks HTML at blank lines and indented lines."""
    rows = [{"trend": "OTP scams", "category": "Fraud", "posts": 6, "growth": None, "mood": -0.7, "risk": "HIGH"}]
    for snippet in (ui.trend_table(rows), ui.timeline([{"state": "done", "title": "Router"}]),
                    ui.routing_diagram("q", "web", tried="documents")):
        assert "\n" not in snippet


def test_sources_carry_card_fields_and_every_text_field_is_masked():
    hits = [{"content": "HR desk: ravi.kumar@example.com", "distance": 0.3, "found_by": "both",
             "metadata": {"source": "HR.pdf", "page": 3}}]
    g = graph_module.RAGRouterGraph(pipeline=Pipeline(FakeGroq("x"), rag_answer="Ask HR.", hits=hits),
                                    web_search=FakeTavily(enabled=False), router=RecordingRouter("rag"))
    src = g.run("leave?")["sources"][0]
    assert src["kind"] == "pdf" and src["title"] == "HR.pdf" and src["meta"] == "p. 3" and src["found_by"] == "both"
    assert "ravi.kumar@example.com" not in str(src)
