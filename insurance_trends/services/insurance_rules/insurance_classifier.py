from insurance_trends.services.insurance_rules.taxonomy import INSURANCE_TAXONOMY
from insurance_trends.utils.text_match import matched_terms


class InsuranceClassifier:

    def __init__(self, min_score=2):
        # A cluster needs at least `min_score` keyword hits to get a category.
        self.min_score = min_score

    def score(self, cluster_posts):
        scores = {}
        for category, keywords in INSURANCE_TAXONOMY.items():
            scores[category] = sum(
                len(matched_terms(p["clean_text"], keywords))
                for p in cluster_posts
            )
        return scores

    def classify_with_confidence(self, cluster_posts):
        scores = self.score(cluster_posts)
        total = sum(scores.values())
        # max() keeps the first category on ties (taxonomy order = priority order)
        best = max(scores, key=scores.get)
        if scores[best] < self.min_score:
            return "other", 0.5
        share = scores[best] / total
        confidence = round(0.5 + 0.45 * share, 2)  # capped at 0.95
        return best, confidence

    def classify(self, cluster_posts):
        return self.classify_with_confidence(cluster_posts)[0]
