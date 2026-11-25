"""
OPTIONAL: Laya (convaiinnovations/laya) as the cluster classifier.

Off by default. Enable with environment variable USE_LAYA=true.
If anything fails (package missing, model not downloaded, API mismatch),
load_laya_classifier() returns None and the keyword classifier is used.

IMPORTANT: the model-calling code inside _ask_choice() must be written
from the official Hugging Face model card. Do not guess the API.
Laya's zero-shot accuracy is near random; fine-tune it on labelled
insurance posts and calibrate it before trusting it.
"""
import os
from collections import Counter

from insurance_trends.services.insurance_rules.taxonomy import INSURANCE_TAXONOMY

CATEGORY_OPTIONS = list(INSURANCE_TAXONOMY.keys()) + ["other"]
QUESTION = "Which insurance topic is this social media post mainly about?"


class LayaClassifier:

    def __init__(self, model_id=None):
        self.model_id = model_id or os.getenv("LAYA_MODEL_ID", "convaiinnovations/laya")
        self.model = self._load_model()

    def _load_model(self):
        # TODO: load the model exactly as shown on the model card.
        raise NotImplementedError("Implement from the Laya model card")

    def _ask_choice(self, text, question, options):
        # TODO: one Choice question -> return {option: probability}
        raise NotImplementedError("Implement from the Laya model card")

    def classify_with_confidence(self, cluster_posts):
        votes = Counter()
        for post in cluster_posts:
            # English checkpoint has a 512-token limit: classify one post at a time
            probs = self._ask_choice(post["clean_text"][:1000], QUESTION, CATEGORY_OPTIONS)
            best = max(probs, key=probs.get)
            votes[best] += probs[best]
        category, weight = votes.most_common(1)[0]
        confidence = round(weight / max(len(cluster_posts), 1), 2)
        return category, confidence


def load_laya_classifier():
    if os.getenv("USE_LAYA", "false").lower() != "true":
        return None
    try:
        return LayaClassifier()
    except Exception as exc:  # fall back to keywords on any failure
        print(f"[laya] disabled, falling back to keyword classifier: {exc}")
        return None
