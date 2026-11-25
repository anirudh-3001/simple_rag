"""
Live social media connectors.

YouTubeCollector is implemented (YouTube Data API v3 is free with an API key:
10,000 quota units/day; a search costs 100 units, a page of 100 comments 1 unit).
The others are placeholders: they report whether credentials are configured and
return no posts until implemented (X has no free tier; Instagram/LinkedIn need
business app approval; Reddit needs approval for commercial use).

Every collector returns posts in the standard shape:
{"platform", "text", "engagement", "timestamp", "source"}
"""
import os
from datetime import datetime, timedelta, timezone

import requests

INSURANCE_QUERIES = [
    "health insurance claim rejected",
    "term insurance india",
    "insurance premium hike",
    "insurance scam call",
]


class YouTubeCollector:
    """Comments on recent insurance videos. Requires YOUTUBE_API_KEY."""

    platform = "youtube"
    BASE = "https://www.googleapis.com/youtube/v3"

    def __init__(self, api_key=None, session=None):
        self.api_key = api_key or os.getenv("YOUTUBE_API_KEY")
        self.session = session or requests.Session()

    def is_configured(self):
        return bool(self.api_key)

    def _get(self, endpoint, **params):
        params["key"] = self.api_key
        response = self.session.get(f"{self.BASE}/{endpoint}", params=params, timeout=20)
        response.raise_for_status()
        return response.json()

    def collect(self, queries=None, days=14, videos_per_query=3, comments_per_video=50):
        if not self.is_configured():
            return []
        since = (datetime.now(timezone.utc) - timedelta(days=days)).strftime("%Y-%m-%dT%H:%M:%SZ")
        posts = []
        for query in queries or INSURANCE_QUERIES:
            search = self._get("search", part="snippet", q=query, type="video",
                               maxResults=videos_per_query, publishedAfter=since,
                               relevanceLanguage="en", regionCode="IN")
            for item in search.get("items", []):
                video_id = item.get("id", {}).get("videoId")
                if not video_id:
                    continue
                try:
                    threads = self._get("commentThreads", part="snippet", videoId=video_id,
                                        maxResults=min(comments_per_video, 100),
                                        order="relevance", textFormat="plainText")
                except requests.HTTPError:
                    continue  # comments disabled, private video, etc.
                for thread in threads.get("items", []):
                    c = thread["snippet"]["topLevelComment"]["snippet"]
                    posts.append({
                        "platform": self.platform,
                        "text": c.get("textOriginal") or c.get("textDisplay", ""),
                        "engagement": int(c.get("likeCount", 0)),
                        "timestamp": c.get("publishedAt", "")[:10],
                        "source": f"youtube:{video_id}",
                    })
        return posts


class _PlaceholderCollector:
    platform = ""
    env_vars = ()
    note = ""

    def is_configured(self):
        return all(os.getenv(v) for v in self.env_vars)

    def collect(self, **kwargs):
        # TODO: implement once API access is approved. Return posts in the standard shape.
        return []


class TwitterCollector(_PlaceholderCollector):
    platform = "twitter"
    env_vars = ("TWITTER_BEARER_TOKEN",)
    note = "X API v2 recent search; pay-per-use, no free tier"


class RedditCollector(_PlaceholderCollector):
    platform = "reddit"
    env_vars = ("REDDIT_CLIENT_ID", "REDDIT_CLIENT_SECRET")
    note = "r/Insurance, r/IndiaInvestments; commercial use needs Reddit approval"


class InstagramCollector(_PlaceholderCollector):
    platform = "instagram"
    env_vars = ("INSTAGRAM_ACCESS_TOKEN",)
    note = "Instagram Graph API hashtag search; needs business app review"


class LinkedInCollector(_PlaceholderCollector):
    platform = "linkedin"
    env_vars = ("LINKEDIN_ACCESS_TOKEN",)
    note = "No public post search; needs partner access"


def all_collectors():
    return [YouTubeCollector(), TwitterCollector(), RedditCollector(),
            InstagramCollector(), LinkedInCollector()]
