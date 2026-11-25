from insurance_trends.utils.text_match import matched_terms

from insurance_trends.knowledge import insurance_kb as kb

# Trigger terms per level, from knowledge/risk/*.md
HIGH_RISK_TERMS = kb.risk_terms("HIGH")
MEDIUM_RISK_TERMS = kb.risk_terms("MEDIUM")
LOW_RISK_TERMS = kb.risk_terms("LOW")


class RiskEngine:
    """Checks risk levels in the bundle's priority order (HIGH, MEDIUM, LOW).
    The first level whose terms appear in the cluster wins."""

    def __init__(self, levels=None):
        self.levels = levels or kb.risk_levels()

    def assess_risk(self, cluster_posts):

        combined_text = " ".join(p["clean_text"] for p in cluster_posts)

        for level in self.levels:
            found = matched_terms(combined_text, level["terms"])
            if found:
                return {
                    "risk_flag": True,
                    "risk_level": level["level"],
                    "risk_reason": f"{level['reason_prefix']} ({', '.join(found[:3])}). {level['action']}",
                }

        return {"risk_flag": False, "risk_level": "NONE", "risk_reason": None}
