"""
web_search.py
-------------
Wraps Tavily's search API -- a search engine built specifically for feeding
results to LLMs (it returns clean, pre-summarized snippets rather than raw
HTML search result pages). This is the "web" path in the LangGraph router:
used when a question isn't well covered by the ingested PDFs and needs
current/general information from the live web instead.

Flow:  question --(TavilySearch.search)--> list of {title, url, content}

The "trends" node uses search_detailed() instead: same API, but it also asks
for news-style results with a publish date and relevance score, which the
Insurance Trend Analyzer needs to measure growth and pick top posts.
"""

from config import config

try:
    from tavily import TavilyClient
except ImportError:  # pragma: no cover
    TavilyClient = None


class TavilySearch:
    """Thin wrapper around the Tavily API. Safely no-ops if no key is configured."""

    def __init__(self, api_key: str = config.TAVILY_API_KEY):
        self.enabled = bool(api_key) and TavilyClient is not None
        self.client = TavilyClient(api_key=api_key) if self.enabled else None

    def search(self, query: str, max_results: int = config.TAVILY_MAX_RESULTS) -> list[dict]:
        """
        Run a web search. Returns a list of dicts: {title, url, content}.
        Returns an empty list (never raises) if Tavily isn't configured or
        the search itself fails -- callers should treat that as "no results"
        rather than crash the whole graph over a missing API key or a
        transient network error.
        """
        if not self.enabled:
            return []

        try:
            response = self.client.search(
                query=query,
                max_results=max_results,
                search_depth="basic",
            )
        except Exception:
            return []

        results = []
        for r in response.get("results", []):
            results.append({
                "title": r.get("title", "Untitled"),
                "url": r.get("url", ""),
                "content": r.get("content", ""),
            })
        return results


    def search_detailed(self, query: str, max_results: int = 10, topic: str = "news",
                        time_range: str = "month", include_domains: list[str] | None = None) -> list[dict]:
        """
        Like search(), but returns {title, url, content, score, published_date} and
        lets the caller pick the topic ("news" includes publish dates), the time
        window, and optional domains (e.g. ["reddit.com"]). Never raises: returns
        [] if Tavily is off or the call fails.
        """
        if not self.enabled:
            return []
        params = {"query": query, "max_results": max_results, "search_depth": "basic",
                  "topic": topic, "time_range": time_range}
        if include_domains:
            params["include_domains"] = include_domains
        try:
            response = self.client.search(**params)
        except Exception:
            return []
        return [{
            "title": r.get("title") or "Untitled",
            "url": r.get("url", ""),
            "content": r.get("content", ""),
            "score": r.get("score") or 0.0,
            "published_date": r.get("published_date"),
        } for r in response.get("results", [])]


if __name__ == "__main__":
    # Quick manual test: python web_search.py
    searcher = TavilySearch()
    if not searcher.enabled:
        print("TAVILY_API_KEY not set -- add it to .env to test this file.")
    else:
        results = searcher.search("current weather in Bengaluru")
        for r in results:
            print(f"- {r['title']} ({r['url']})")
            print(f"  {r['content'][:150]}...")
