from pathlib import Path

from insurance_trends.services.data_collection.input_adapter import normalize_posts
from insurance_trends.services.data_collection.live_collectors import all_collectors
from insurance_trends.services.data_collection.mock_loader import load_posts

# Resolved from this file's location, so it works from any working directory
SAMPLE_DATA_PATH = Path(__file__).resolve().parents[2] / "sample_data" / "posts.json"


def collect_posts(platforms=None, brand_or_product=None, source="mock", custom_posts=None,
                  extra_posts=None):
    """Returns (posts, source_used).

    source = "mock"   -> sample_data/posts.json
             "custom" -> custom_posts passed in (API body, dashboard upload)
             "live"   -> every configured live collector; falls back to mock
                         data (and says so in source_used) if none is configured
    extra_posts: posts added on top of any source (the dashboard's "add a post")
    """
    if source == "custom":
        posts, source_used = normalize_posts(custom_posts, "custom"), "custom"

    elif source == "live":
        raw = []
        for collector in all_collectors():
            if collector.is_configured():
                raw.extend(collector.collect())
        if raw:
            posts, source_used = normalize_posts(raw, "live"), "live"
        else:
            posts, source_used = normalize_posts(load_posts(SAMPLE_DATA_PATH)), "mock (no live API configured)"

    else:
        posts, source_used = normalize_posts(load_posts(SAMPLE_DATA_PATH)), "mock"

    if extra_posts:
        posts = posts + normalize_posts(extra_posts, "added")
        source_used += f" + {len(extra_posts)} added"

    if platforms:
        posts = [p for p in posts if p["platform"] in platforms]

    # Optional: focus on one brand/product (simple case-insensitive text match)
    if brand_or_product:
        term = brand_or_product.lower()
        posts = [p for p in posts if term in p["text"].lower()]

    return posts, source_used
