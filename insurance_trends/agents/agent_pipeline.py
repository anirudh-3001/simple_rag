from concurrent.futures import ThreadPoolExecutor

from insurance_trends.agents.trend_intelligence_agent import TrendIntelligenceAgent
from insurance_trends.services.clustering.group_clusters import group_clusters

# Low on purpose: Groq free-plan token-per-minute limits; the SDK retries 429s
MAX_PARALLEL_LLM_CALLS = 2


def generate_trend_intelligence(posts, classifications, risks=None,
                                engine="auto", api_key=None, model=None, llm_client=None):
    """One analysis per cluster. Groq calls run in parallel (max 2 at a time)."""

    grouped = group_clusters(posts)
    by_cluster = {c["cluster_id"]: c for c in classifications}
    risk_by_cluster = {r["cluster_id"]: r for r in (risks or [])}
    agent = TrendIntelligenceAgent(engine=engine, api_key=api_key, model=model, llm_client=llm_client)

    def analyze(item):
        cluster_id, cluster_posts = item
        analysis = agent.analyze_cluster(
            cluster_posts,
            by_cluster.get(cluster_id, {}),
            risk_by_cluster.get(cluster_id),
        )
        return {"cluster_id": cluster_id, **analysis}

    items = list(grouped.items())
    if agent.engine == "groq" and len(items) > 1:
        with ThreadPoolExecutor(max_workers=MAX_PARALLEL_LLM_CALLS) as pool:
            return list(pool.map(analyze, items))
    return [analyze(item) for item in items]
