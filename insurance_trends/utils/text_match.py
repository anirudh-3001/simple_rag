import re


def contains_term(text, term):
    """Whole-word / whole-phrase match. Avoids false hits like 'app' in 'happy'."""
    pattern = r"(?<![a-z0-9])" + re.escape(term) + r"(?![a-z0-9])"
    return re.search(pattern, text) is not None


def matched_terms(text, terms):
    return [t for t in terms if contains_term(text, t)]
