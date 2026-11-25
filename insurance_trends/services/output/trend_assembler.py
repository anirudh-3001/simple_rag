from collections import Counter

from insurance_trends.services.clustering.group_clusters import group_clusters
from insurance_trends.services.metrics.growth import (
    calculate_growth_rate, parse_date_range, reference_date
)


def assemble_trends(posts, agent_result, classifications, risks, date_range="7d"):

    clusters = group_clusters(posts)
    window_days = parse_date_range(date_range)
    ref_date = reference_date(posts)
    trends = []

    for agent_output in agent_result:

        cluster_id = agent_output["cluster_id"]
        cluster_posts = clusters[cluster_id]
        classification = next(c for c in classifications if c["cluster_id"] == cluster_id)
        risk = next(r for r in risks if r["cluster_id"] == cluster_id)

        avg_sentiment = round(
            sum(p["sentiment_score"] for p in cluster_posts) / len(cluster_posts), 3
        )

        # Most common platform in the cluster, not just the first post's
        platform = Counter(p["platform"] for p in cluster_posts).most_common(1)[0][0]

        # Most-engaged posts, in their original (readable) text
        top_posts = sorted(cluster_posts, key=lambda p: p.get("engagement", 0), reverse=True)

        trends.append({
            "trend_name": agent_output["trend_name"],
            "summary": agent_output["summary"],
            "business_impact": agent_output["business_impact"],
            "confidence": agent_output["confidence"],
            "trend_type": classification["trend_type"],
            "platform": platform,
            "sentiment_score": avg_sentiment,
            "volume": len(cluster_posts),
            "growth_rate": calculate_growth_rate(cluster_posts, ref_date, window_days),
            "industry_tag": classification["industry_tag"],
            "risk_flag": risk["risk_flag"],
            "risk_reason": risk["risk_reason"],
            "sample_posts": [p["text"] for p in top_posts[:3]],
            "risk_level": risk.get("risk_level"),
            "engine": agent_output.get("engine"),
            "engine_error": agent_output.get("engine_error"),
        })

    # Highest-volume trends first
    trends.sort(key=lambda t: t["volume"], reverse=True)
    return trends
