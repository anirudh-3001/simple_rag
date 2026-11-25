"""
Insurance domain knowledge, read from the OKF bundle in /knowledge.

The bundle is the single source of truth for:
  - trend categories (keywords, trend type, labels, templates, guidance)
  - compliance risk levels (trigger terms, reason text, required action)
  - the general insurance vocabulary used by the relevance filter
  - campaign compliance rules (given to the LLM)

Edit the markdown files in insurance_trends/knowledge_bundle/ to change the rules.
Set INSURANCE_KNOWLEDGE_DIR to use a different bundle.
"""
import os
from functools import lru_cache
from pathlib import Path

from insurance_trends.knowledge.okf import load_bundle, trust_tier

DEFAULT_DIR = Path(__file__).resolve().parents[1] / "knowledge_bundle"
OTHER = "other"


class KnowledgeError(RuntimeError):
    pass


def bundle_dir():
    return Path(os.getenv("INSURANCE_KNOWLEDGE_DIR", DEFAULT_DIR))


@lru_cache(maxsize=1)
def _concepts():
    root = bundle_dir()
    if not root.is_dir():
        raise KnowledgeError(f"Knowledge bundle not found at {root}")
    return load_bundle(root)


def reload():
    """Forget cached knowledge (after editing the bundle at runtime)."""
    _concepts.cache_clear()
    categories.cache_clear()
    risk_levels.cache_clear()
    vocabulary.cache_clear()


def _of_type(type_name):
    return [c for c in _concepts().values() if c.type == type_name]


@lru_cache(maxsize=1)
def categories():
    """{category_id: Concept}, ordered by priority (lower first). Order matters:
    the classifier keeps the first category on ties."""
    found = sorted(_of_type("Trend Category"), key=lambda c: c.frontmatter.get("priority", 999))
    result = {}
    for c in found:
        cid = c.frontmatter.get("category_id")
        for key in ("category_id", "title", "trend_type", "trend_label"):
            if not c.frontmatter.get(key):
                raise KnowledgeError(f"{c.concept_id}: missing '{key}'")
        if cid in result:
            raise KnowledgeError(f"duplicate category_id '{cid}'")
        result[cid] = c
    if OTHER not in result:
        raise KnowledgeError("the bundle needs an 'other' fallback category")
    return result


def taxonomy():
    """{category_id: [keywords]} for every category except the 'other' fallback."""
    return {cid: list(c.frontmatter.get("keywords") or [])
            for cid, c in categories().items() if cid != OTHER}


def trend_mapping():
    return {cid: {"industry_tag": c.frontmatter["title"], "trend_type": c.frontmatter["trend_type"]}
            for cid, c in categories().items()}


def trend_labels():
    return {cid: c.frontmatter["trend_label"] for cid, c in categories().items()}


def templates():
    """Rule-based trend text per category (used when no LLM is available)."""
    return {cid: {"trend_name": c.frontmatter["trend_label"],
                  "summary": c.section("Rule-based summary"),
                  "business_impact": c.section("Business impact")}
            for cid, c in categories().items()}


@lru_cache(maxsize=1)
def risk_levels():
    """[{level, terms, reason_prefix, action, concept}] in priority order (HIGH first)."""
    levels = []
    for c in sorted(_of_type("Risk Level"), key=lambda c: c.frontmatter.get("priority", 999)):
        fm = c.frontmatter
        levels.append({"level": fm["level"], "terms": list(fm.get("terms") or []),
                       "reason_prefix": fm["reason_prefix"], "action": fm["action"], "concept": c})
    if not levels:
        raise KnowledgeError("the bundle has no 'Risk Level' concepts")
    return levels


def risk_terms(level):
    for r in risk_levels():
        if r["level"] == level:
            return r["terms"]
    return []


@lru_cache(maxsize=1)
def vocabulary():
    terms = []
    for c in _of_type("Vocabulary"):
        terms.extend(c.frontmatter.get("terms") or [])
    return terms


def guidance_for_llm(category_id, risk_level=None, max_chars=1800):
    """Short excerpt of the bundle for the LLM prompt: the category definition and
    marketing guidance, the risk level's required action, and the compliance rules.
    Capped in length to respect Groq free-plan token limits."""
    parts = []
    cat = categories().get(category_id) or categories()[OTHER]
    parts.append(f"Category '{cat.frontmatter['title']}': {cat.section('Definition')}")
    guidance = cat.section("Marketing guidance")
    if guidance:
        parts.append(f"Marketing guidance for this category:\n{guidance}")
    for r in risk_levels():
        if r["level"] == risk_level:
            parts.append(f"{risk_level} risk - required action:\n{r['concept'].section('Required action')}")
    for c in _of_type("Policy"):
        rules = c.section("Rules")
        if rules:
            parts.append(f"{c.frontmatter.get('title', 'Policy')}:\n{rules}")
    text = "\n\n".join(parts)
    return text if len(text) <= max_chars else text[:max_chars].rsplit("\n", 1)[0] + "\n..."


def summary():
    """Counts and trust tiers, for the dashboard and docs."""
    concepts = list(_concepts().values())
    tiers = {}
    for c in concepts:
        tiers[trust_tier(c)] = tiers.get(trust_tier(c), 0) + 1
    return {"path": str(bundle_dir()), "concepts": len(concepts),
            "categories": len(categories()), "risk_levels": len(risk_levels()),
            "trust_tiers": tiers}
