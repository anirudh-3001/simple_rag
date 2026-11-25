from datetime import date


def normalize_posts(posts, default_source="mock_data"):
    """Converts posts from any source into the pipeline's standard shape.
    Posts without text are skipped; missing fields get safe defaults so that
    custom/uploaded posts work too."""

    today = date.today().isoformat()
    normalized_posts = []

    for post in posts or []:
        text = str(post.get("text") or "").strip()
        if not text:
            continue
        try:
            engagement = int(post.get("engagement") or 0)
        except (TypeError, ValueError):
            engagement = 0

        normalized_posts.append({
            "post_id": post.get("post_id"),
            "platform": str(post.get("platform") or "twitter").lower(),
            "text": text,
            "engagement": engagement,
            "timestamp": str(post.get("timestamp") or today)[:10],
            "source": post.get("source", default_source),
        })

    return normalized_posts
