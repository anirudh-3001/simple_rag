from insurance_trends.utils.text_match import contains_term


class SentimentService:

    def __init__(self):

        self.positive_terms = {
            "settled my claim": 0.6, "claim approved": 0.5, "quick settlement": 0.5,
            "hassle-free": 0.5, "smooth": 0.4, "helpful": 0.4, "recommend": 0.4,
            "affordable": 0.3, "transparent": 0.3, "saved": 0.3, "grateful": 0.5,
            "great": 0.3, "easy": 0.3, "fast": 0.3, "instant": 0.2, "love": 0.4,
            "trending": 0.2, "popular": 0.2, "rising": 0.2, "growing": 0.2,
            "useful": 0.3, "finally": 0.2, "impressed": 0.4, "thank you": 0.4
        }

        self.negative_terms = {
            "rejected": -0.5, "denied": -0.5, "delay": -0.4, "delayed": -0.4,
            "stuck": -0.4, "pending": -0.2, "scam": -0.6, "fraud": -0.6,
            "fake": -0.5, "mis-sold": -0.6, "cheated": -0.6, "worst": -0.6,
            "frustrated": -0.5, "angry": -0.5, "hike": -0.4, "doubled": -0.4,
            "jumped": -0.3, "expensive": -0.4, "costlier": -0.4,
            "no response": -0.5, "poor service": -0.5, "deductions": -0.3,
            "complaint": -0.3, "beware": -0.4, "flood": -0.3, "damage": -0.3,
            "penalty": -0.3, "unfair": -0.4
        }

    def get_sentiment_score(self, text):

        score = 0
        for term, value in self.positive_terms.items():
            if contains_term(text, term):
                score += value
        for term, value in self.negative_terms.items():
            if contains_term(text, term):
                score += value

        score = max(min(score, 1), -1)
        return round(score, 3)
