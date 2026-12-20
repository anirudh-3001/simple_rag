"""PII guardrails: detectors, strategies, and how the graph uses them. Offline, no keys."""
import pytest

import graph as graph_module
from config import config
from guardrails import describe, detect, guard_text, luhn_ok, verhoeff_check_digit, verhoeff_ok

AADHAAR = "23456789012" + verhoeff_check_digit("23456789012")   # valid test number, not a real person
CARD = "4111 1111 1111 1111"                                    # standard Visa test number


# ---------------------------------------------------------------- detectors
@pytest.mark.parametrize("text,expected", [
    ("mail priya.sharma@example.co.in now", [("email", "priya.sharma@example.co.in")]),
    (f"card {CARD} please", [("credit_card", CARD)]),
    (f"aadhaar {AADHAAR[:4]} {AADHAAR[4:8]} {AADHAAR[8:]}", [("aadhaar", f"{AADHAAR[:4]} {AADHAAR[4:8]} {AADHAAR[8:]}")]),
    ("PAN ABCPE1234F filed", [("pan", "ABCPE1234F")]),
    ("call +91 98765 43210", [("phone", "+91 98765 43210")]),
    ("call 9876543210", [("phone", "9876543210")]),
    ("call +1 415 555 0101", [("phone", "+1 415 555 0101")]),
    ("server 192.168.1.20 down", [("ip", "192.168.1.20")]),
])
def test_detects(text, expected):
    assert [(f.pii_type, f.value) for f in detect(text)] == expected


@pytest.mark.parametrize("text", [
    "order id 4111111111111112",          # fails Luhn
    "ref 234567890123",                   # fails Verhoeff
    "premium Rs 12,000 for 1 crore cover",
    "policy no 784512 issued 2026-11-19",
    "ip 10.0.0.256 is invalid",
    "lowercase abcpe1234f is not a PAN",
    "we got 24 days of annual leave in 2026",
])
def test_no_false_positives(text):
    assert detect(text) == []


def test_checksums():
    assert luhn_ok(CARD) and not luhn_ok("4111 1111 1111 1112")
    assert verhoeff_ok(AADHAAR) and not verhoeff_ok(AADHAAR[:-1] + str((int(AADHAAR[-1]) + 1) % 10))


# ---------------------------------------------------------------- strategies
def test_strategies():
    text = f"x priya@example.com y {CARD} z ABCPE1234F w 9876543210"
    r = guard_text(text, {"email": "redact", "credit_card": "mask", "pan": "hash", "phone": "mask"})
    assert "[REDACTED_EMAIL]" in r.text
    assert "****-****-****-1111" in r.text
    assert "<pan:" in r.text and "ABCPE1234F" not in r.text
    assert "******3210" in r.text and not r.blocked


def test_mask_formats():
    assert guard_text("a priya@example.com", {"email": "mask"}).text == "a p***@example.com"
    assert guard_text(f"{AADHAAR}", {"aadhaar": "mask"}).text == f"XXXX XXXX {AADHAAR[-4:]}"


def test_hash_is_deterministic():
    one = guard_text("priya@example.com", {"email": "hash"}).text
    assert one == guard_text("priya@example.com", {"email": "hash"}).text
    assert one != guard_text("ravi@example.com", {"email": "hash"}).text


def test_block_and_keep():
    r = guard_text(f"pay with {CARD}", {"credit_card": "block"})
    assert r.blocked and CARD not in r.text
    assert guard_text("priya@example.com", {"email": "keep"}).text == "priya@example.com"
    assert guard_text("priya@example.com", {"phone": "mask"}).text == "priya@example.com"  # type not in rules


def test_describe():
    r = guard_text("a@b.com c@d.com 9876543210", {"email": "redact", "phone": "mask"})
    assert describe(r.findings) == "redacted 2 emails, masked 1 phone number"


# ---------------------------------------------------------------- in the graph
from test_trends_route import FakeGroq, FakePipeline, FakeTavily  # noqa: E402


class RecordingRouter:
    def __init__(self, route):
        self.route, self.questions = route, []

    def decide(self, question, catalog, matched_candidates=None):
        self.questions.append(question)
        return {"route": self.route, "reason": "test"}


class RecordingPipeline(FakePipeline):
    def __init__(self, groq, answer):
        super().__init__(groq)
        self.answer, self.retrieved = answer, []

    def retrieve_smart(self, question, top_k=4):
        self.retrieved.append(question)
        return [{"content": "Contact: ravi.kumar@example.com, +91 98765 43210", "distance": 0.3,
                 "metadata": {"source": "resume.pdf", "page": 1}}], []

    def _generate_answer(self, question, context, system_prompt=None):
        return self.answer


def make(route="rag", answer="Ravi's email is ravi.kumar@example.com and phone 9876543210."):
    groq = FakeGroq("llm answer")
    pipeline = RecordingPipeline(groq, answer)
    router = RecordingRouter(route)
    g = graph_module.RAGRouterGraph(pipeline=pipeline, web_search=FakeTavily(enabled=False), router=router)
    return g, pipeline, router, groq


def test_card_number_blocks_before_anything_runs():
    g, pipeline, router, groq = make()
    nodes = [n for n, _ in g.run_streaming(f"my card is {CARD}, what plan suits me?")]
    assert nodes == ["input_guard"]                       # straight to END
    result = g.run(f"my card is {CARD}, what plan suits me?")
    assert result["route"] == "blocked" and result["guard_blocked"] is True
    assert "didn't process" in result["answer"]
    assert pipeline.retrieved == [] and router.questions == [] and groq.calls == []


def test_question_is_redacted_before_retrieval_router_and_llm():
    g, pipeline, router, groq = make(route="llm")
    result = g.run("I'm priya@example.com, PAN ABCPE1234F. What is a term plan?")
    g2, pipeline2, *_ = make(route="rag", answer="A term plan is cover for a fixed period.")
    g2.run("I'm priya@example.com, PAN ABCPE1234F. What is a term plan?")
    for seen in (pipeline2.retrieved[0], router.questions[0], groq.calls[0]["messages"][-1]["content"]):
        assert "priya@example.com" not in seen and "ABCPE1234F" not in seen
        assert "[REDACTED_EMAIL]" in seen and "[REDACTED_PAN]" in seen
    assert {"type": "email", "action": "redact", "count": 1} in result["guard_input"]


def test_answer_and_sources_are_masked():
    g, *_ = make(route="rag")
    result = g.run("What is Ravi's contact?")
    assert "ravi.kumar@example.com" not in result["answer"] and "r***@example.com" in result["answer"]
    assert "******3210" in result["answer"]
    assert all("ravi.kumar@example.com" not in s["detail"] for s in result["sources"])
    assert any(f["type"] == "email" and f["action"] == "mask" for f in result["guard_output"])


def test_clean_question_passes_untouched():
    g, pipeline, *_ = make(route="llm")
    result = g.run("hi, how are you?")
    assert pipeline.retrieved == []          # router-first: no document search for small talk
    assert result["guard_input"] == [] and result["guard_blocked"] is False


def test_guardrails_can_be_switched_off(monkeypatch):
    monkeypatch.setattr(config, "GUARDRAILS_ENABLED", False)
    g, pipeline, *_ = make(route="rag")
    result = g.run(f"card {CARD}")
    assert pipeline.retrieved == [f"card {CARD}"] and "ravi.kumar@example.com" in result["answer"]
