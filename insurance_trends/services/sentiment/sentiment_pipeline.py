from insurance_trends.services.sentiment.sentiment_service import (
    SentimentService
)


def attach_sentiment(posts):

    service = SentimentService()

    for post in posts:

        score = service.get_sentiment_score(
            post["clean_text"]
        )

        post["sentiment_score"] = score

        if score > 0.2:

            post["sentiment_label"] = "Positive"

        elif score < -0.2:

            post["sentiment_label"] = "Negative"

        else:

            post["sentiment_label"] = "Neutral"

    return posts