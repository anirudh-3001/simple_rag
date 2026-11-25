"""
insurance_trends
----------------
The Insurance Trend Analyzer pipeline (github.com/anirudh-3001/trend), packaged
so the LangGraph router in this project can call it as its "trends" node.

Renamed from the original `app` package because this project already has an
app.py (the Streamlit UI): `import app` would be ambiguous.

    from insurance_trends.pipeline import run_pipeline
    output, posts = run_pipeline(source="custom", custom_posts=[...], engine="rule-based")

The domain rules live in knowledge_bundle/ (Open Knowledge Format v0.2).
sample_data/posts.json is the 381-post mock dataset, used when Tavily is off.
"""
