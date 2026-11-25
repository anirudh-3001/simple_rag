"""
The whole trend analysis pipeline in one function.
Copied from the Insurance Trend Analyzer project (github.com/anirudh-3001/trend).
In this project it is called by the LangGraph "trends" node (trend_node.py).
"""
from insurance_trends.agents.agent_pipeline import generate_trend_intelligence
from insurance_trends.services.clustering.clustering_pipeline import attach_cluster_labels
from insurance_trends.services.data_collection.collector import collect_posts
from insurance_trends.services.embeddings.embedding_service import EmbeddingService
from insurance_trends.services.insurance_rules.insurance_pipeline import classify_clusters
from insurance_trends.services.output.json_builder import JsonBuilder
from insurance_trends.services.output.trend_assembler import assemble_trends
from insurance_trends.services.preprocessing.preprocess_pipeline import preprocess
from insurance_trends.services.preprocessing.relevance import filter_relevant
from insurance_trends.services.risk.risk_pipeline import detect_risks
from insurance_trends.services.sentiment.sentiment_pipeline import attach_sentiment


def run_pipeline(platforms=None, date_range="7d", brand_or_product=None,
                 source="mock", custom_posts=None, extra_posts=None,
                 engine="auto", api_key=None, model=None, llm_client=None):
    """Returns (response_dict, processed_posts)."""

    # 1. Ingest
    posts, source_used = collect_posts(platforms, brand_or_product, source, custom_posts, extra_posts)
    posts = preprocess(posts)
    posts = filter_relevant(posts)          # drop off-topic posts before clustering

    builder = JsonBuilder()
    if len(posts) < 2:                      # clustering needs at least 2 posts
        return builder.build_output([], date_range, source_used, brand_or_product), posts

    # 2. Measure + 3. Group
    posts = attach_sentiment(posts)
    embeddings = EmbeddingService().generate_embeddings([p["clean_text"] for p in posts])
    posts = attach_cluster_labels(posts, embeddings)

    # 4. Interpret: rules decide category and risk; the agent (Groq LLM or rules) writes the text
    classifications = classify_clusters(posts)
    risks = detect_risks(posts)
    agent_results = generate_trend_intelligence(
        posts, classifications, risks,
        engine=engine, api_key=api_key, model=model, llm_client=llm_client,
    )

    # 5. Output
    trends = assemble_trends(posts, agent_results, classifications, risks, date_range)
    return builder.build_output(trends, date_range, source_used, brand_or_product), posts
