"""
guardrails.py
-------------
PII (personally identifiable information) guardrails for the LangGraph router.

Two graph nodes use this module (see graph.py):

    START -> [input_guard] -> retrieve -> router -> {rag|web|llm|trends} -> [output_guard] -> END
                  |
                  +-- blocked -> END   (e.g. someone pastes a card number)

- input_guard runs BEFORE anything else, so personal data in a question is
  removed before it reaches Groq, Tavily or ChromaDB.
- output_guard runs on every answer (and its sources), so personal data from
  your PDFs or from web pages isn't shown in full.

Strategies match LangChain's PIIMiddleware (which only plugs into
langchain's create_agent, not into a hand-built StateGraph like this one):

    redact  -> [REDACTED_EMAIL]
    mask    -> keep a small hint, hide the rest:  a***@gmail.com, ****-****-****-1234
    hash    -> <email:5f2a9c1b>  (same value -> same hash, so it can still be compared)
    block   -> input: stop and refuse the question. output: withhold the answer.
    keep    -> leave as is

Detected types: email, credit_card (Luhn-checked), aadhaar (Verhoeff-checked),
pan, phone (Indian mobile and +country-code numbers), ip (IPv4).
The checksums keep false positives low: a random 12-digit or 16-digit number is
only treated as Aadhaar / a card if its check digit is valid.

Deterministic regex + checksum rules: no extra API call, no extra latency, and
the same input always gives the same result.
"""

import hashlib
import re
from dataclasses import dataclass

# ----------------------------------------------------------------------
# Detectors
# ----------------------------------------------------------------------
EMAIL_RE = re.compile(r"(?<![\w.+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}\b")
CARD_RE = re.compile(r"(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)")
AADHAAR_RE = re.compile(r"(?<!\d)[2-9]\d{3}[ -]?\d{4}[ -]?\d{4}(?!\d)")
PAN_RE = re.compile(r"\b[A-Z]{3}[ABCFGHLJPT][A-Z]\d{4}[A-Z]\b")
PHONE_RE = re.compile(
    r"(?<![\w+])(?:"
    r"(?:\+91|0091|91)[ -]?[6-9]\d{4}[ -]?\d{5}"        # +91 98765 43210
    r"|0?[6-9]\d{4}[ -]?\d{5}"                           # 98765 43210 / 09876543210
    r"|\+(?!91)\d{1,3}[ -]?\(?\d{1,4}\)?(?:[ -]?\d{2,4}){2,4}"  # +1 415 555 0101
    r")(?![\d])"
)
IP_RE = re.compile(r"(?<![\d.])(?:(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.){3}(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)(?![\d.])")


def _digits(s: str) -> str:
    return re.sub(r"\D", "", s)


def luhn_ok(number: str) -> bool:
    digits = [int(d) for d in _digits(number)]
    if not 13 <= len(digits) <= 19:
        return False
    total = 0
    for i, d in enumerate(reversed(digits)):
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


# Verhoeff tables (Aadhaar's check digit algorithm)
_D = [[0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 2, 3, 4, 0, 6, 7, 8, 9, 5], [2, 3, 4, 0, 1, 7, 8, 9, 5, 6],
      [3, 4, 0, 1, 2, 8, 9, 5, 6, 7], [4, 0, 1, 2, 3, 9, 5, 6, 7, 8], [5, 9, 8, 7, 6, 0, 4, 3, 2, 1],
      [6, 5, 9, 8, 7, 1, 0, 4, 3, 2], [7, 6, 5, 9, 8, 2, 1, 0, 4, 3], [8, 7, 6, 5, 9, 3, 2, 1, 0, 4],
      [9, 8, 7, 6, 5, 4, 3, 2, 1, 0]]
_P = [[0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 5, 7, 6, 2, 8, 3, 0, 9, 4], [5, 8, 0, 3, 7, 9, 6, 1, 4, 2],
      [8, 9, 1, 6, 0, 4, 3, 5, 2, 7], [9, 4, 5, 3, 1, 2, 6, 8, 7, 0], [4, 2, 8, 6, 5, 7, 3, 9, 0, 1],
      [2, 7, 9, 3, 8, 0, 6, 4, 1, 5], [7, 0, 4, 6, 9, 1, 3, 2, 5, 8]]
_INV = [0, 4, 3, 2, 1, 5, 6, 7, 8, 9]


def verhoeff_ok(number: str) -> bool:
    c = 0
    for i, ch in enumerate(reversed(_digits(number))):
        c = _D[c][_P[i % 8][int(ch)]]
    return c == 0


def verhoeff_check_digit(number: str) -> str:
    """Check digit to append to `number` (used by tests to build valid sample IDs)."""
    c = 0
    for i, ch in enumerate(reversed(_digits(number))):
        c = _D[c][_P[(i + 1) % 8][int(ch)]]
    return str(_INV[c])


@dataclass
class Finding:
    pii_type: str
    start: int
    end: int
    value: str


# Order = priority when matches overlap (a card number contains phone-like digit runs, etc.)
DETECTORS = [
    ("credit_card", CARD_RE, luhn_ok),
    ("aadhaar", AADHAAR_RE, lambda v: len(_digits(v)) == 12 and verhoeff_ok(v)),
    ("email", EMAIL_RE, None),
    ("pan", PAN_RE, None),
    ("ip", IP_RE, None),
    ("phone", PHONE_RE, lambda v: 10 <= len(_digits(v)) <= 15),
]


def detect(text: str, types=None) -> list[Finding]:
    """All PII in `text`, non-overlapping, in reading order."""
    findings: list[Finding] = []
    for pii_type, regex, validate in DETECTORS:
        if types is not None and pii_type not in types:
            continue
        for m in regex.finditer(text or ""):
            value = m.group(0)
            if validate and not validate(value):
                continue
            if any(m.start() < f.end and f.start < m.end() for f in findings):
                continue  # already covered by a higher-priority match
            findings.append(Finding(pii_type, m.start(), m.end(), value))
    return sorted(findings, key=lambda f: f.start)


# ----------------------------------------------------------------------
# Strategies
# ----------------------------------------------------------------------
def _mask(pii_type: str, value: str) -> str:
    if pii_type == "email":
        local, _, domain = value.partition("@")
        return f"{local[:1]}***@{domain}"
    if pii_type == "credit_card":
        return f"****-****-****-{_digits(value)[-4:]}"
    if pii_type == "aadhaar":
        return f"XXXX XXXX {_digits(value)[-4:]}"
    if pii_type == "ip":
        return "***.***.***." + value.split(".")[-1]
    # pan, phone, anything else: keep the last 4 characters
    keep = 4
    hidden = re.sub(r"[A-Za-z0-9]", "*", value[:-keep])
    return hidden + value[-keep:]


def apply_strategy(pii_type: str, value: str, strategy: str) -> str:
    if strategy == "redact":
        return f"[REDACTED_{pii_type.upper()}]"
    if strategy == "mask":
        return _mask(pii_type, value)
    if strategy == "hash":
        return f"<{pii_type}:{hashlib.sha256(value.encode()).hexdigest()[:8]}>"
    return value  # keep (block is handled by the caller)


@dataclass
class GuardResult:
    text: str
    blocked: bool
    findings: list[dict]   # [{"type": "email", "action": "redact", "count": 1}]


def guard_text(text: str, rules: dict[str, str]) -> GuardResult:
    """Applies `rules` ({pii_type: strategy}) to `text`. Types not in `rules` are ignored."""
    findings = detect(text, types=set(rules))
    if not findings:
        return GuardResult(text, False, [])

    summary: dict[tuple, int] = {}
    blocked = False
    out, last = [], 0
    for f in findings:
        strategy = rules.get(f.pii_type, "keep")
        summary[(f.pii_type, strategy)] = summary.get((f.pii_type, strategy), 0) + 1
        if strategy == "block":
            blocked = True
        out.append(text[last:f.start])
        out.append(apply_strategy(f.pii_type, f.value, strategy) if strategy != "block"
                   else f"[REDACTED_{f.pii_type.upper()}]")
        last = f.end
    out.append(text[last:])
    return GuardResult("".join(out), blocked,
                       [{"type": t, "action": a, "count": n} for (t, a), n in summary.items()])


def describe(findings: list[dict]) -> str:
    """'redacted 1 email, masked 2 phone numbers' (for the UI status line)."""
    verbs = {"redact": "redacted", "mask": "masked", "hash": "hashed", "block": "blocked", "keep": "kept"}
    names = {"email": "email", "phone": "phone number", "credit_card": "card number", "aadhaar": "Aadhaar number",
             "pan": "PAN", "ip": "IP address"}
    parts = []
    for f in findings:
        name = names.get(f["type"], f["type"])
        parts.append(f"{verbs.get(f['action'], f['action'])} {f['count']} {name}{'s' if f['count'] > 1 else ''}")
    return ", ".join(parts)


if __name__ == "__main__":
    # Quick manual test: python guardrails.py
    sample = ("Mail me at priya.sharma@example.com or call +91 98765 43210. "
              "PAN ABCPE1234F, card 4111 1111 1111 1111, server 192.168.1.20")
    rules = {"email": "redact", "phone": "mask", "pan": "hash", "credit_card": "mask", "ip": "redact"}
    r = guard_text(sample, rules)
    print(r.text)
    print(describe(r.findings))
