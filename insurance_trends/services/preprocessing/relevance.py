from insurance_trends.services.insurance_rules.taxonomy import INSURANCE_TAXONOMY
from insurance_trends.utils.text_match import contains_term

from insurance_trends.knowledge import insurance_kb as kb

# General insurance words (knowledge/vocabulary/insurance-terms.md), on top of every category keyword.
INSURANCE_VOCABULARY = kb.vocabulary()

RELEVANCE_TERMS = sorted(
    set(INSURANCE_VOCABULARY) | {k for kws in INSURANCE_TAXONOMY.values() for k in kws}
)


def is_relevant(clean_text):
    return any(contains_term(clean_text, term) for term in RELEVANCE_TERMS)


def filter_relevant(posts):
    """Drops posts with no insurance signal (sports, traffic, hiring...),
    so off-topic chatter does not form or pollute trend clusters."""
    return [p for p in posts if is_relevant(p["clean_text"])]
