"""
trend_node.py
-------------
The "trends" path of the LangGraph router: answers questions like
"what's trending in insurance right now?" or "are there any scams going
around about insurers?" by running the Insurance Trend Analyzer
(the insurance_trends package) on FRESH content collected with Tavily.

Flow for one question:

    question
      |-- 1. collect:  Tavily news searches (+ one reddit.com search) for a set of
      |                insurance topics plus the question itself  -> ~50-90 articles/posts
      |                (no Tavily key / too few results -> the 381-post mock dataset)
      |-- 2. convert:  each result -> a "post" {platform, text, engagement, timestamp}
      |-- 3. analyze:  insurance_trends.run_pipeline(): clean -> drop off-topic ->
      |                sentiment -> TF-IDF -> KMeans clusters -> category + risk
      |                (from the OKF rulebook) -> growth, volume -> trends
      |-- 4. answer:   ONE Groq call writes a chat answer to the user's question,
                       grounded only in that trend report; a trend table is appended.

Why Tavily results are a reasonable stand-in for social posts: the analyzer only
needs short texts with a date. News headlines + snippets carry the same topics
(claim rejections, premium hikes, scam warnings...). They are not the same as
social chatter, though: "volume" means "articles", not "people posting", and the
answer says which data source was used.
"""

from datetime import date, datetime
from email.utils import parsedate_to_datetime
from urllib.parse import urlparse

from config import config

from insurance_trends.pipeline import run_pipeline

PLATFORM_BY_DOMAIN = {
    "reddit.com": "reddit", "x.com": "twitter", "twitter.com": "twitter",
    "linkedin.com": "linkedin", "instagram.com": "instagram", "youtube.com": "youtube",
}

TRENDS_SYSTEM_PROMPT = """You are an insurance social-media trend analyst helping a marketing team.
Answer the user's question using ONLY the trend report below. Do not use outside knowledge.

Rules:
- Lead with a direct answer to the question, then the 3-5 most relevant trends.
- For each trend you mention, give its size, growth and mood, and its compliance risk.
- HIGH-risk trends: say clearly they must not be used in campaigns and should go to compliance.
- MEDIUM-risk trends: say legal/compliance review is needed first.
- Mention what the data source was (live web/news results vs the offline sample dataset).
- If the report does not answer the question, say so.
- Be concise. Use short bullet points.
"""


def _domain(url: str) -> str:
    host = urlparse(url or "").netloc.lower()
    return host[4:] if host.startswith("www.") else host


def _to_iso_date(value) -> str:
    """Tavily dates look like 'Tue, 11 Mar 2025 17:00:00 GMT' (sometimes ISO). Missing -> today."""
    if not value:
        return date.today().isoformat()
    try:
        return parsedate_to_datetime(value).date().isoformat()
    except (TypeError, ValueError):
        pass
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00")).date().isoformat()
    except ValueError:
        return date.today().isoformat()


def results_to_posts(results: list[dict]) -> list[dict]:
    """Tavily results -> the analyzer's post format. Duplicate URLs are dropped."""
    posts, seen = [], set()
    for r in results:
        url = r.get("url", "")
        if not url or url in seen:
            continue
        seen.add(url)
        text = f"{r.get('title', '').strip()}. {r.get('content', '').strip()}".strip(". ")
        if not text:
            continue
        posts.append({
            "platform": PLATFORM_BY_DOMAIN.get(_domain(url), "news"),
            "text": text[:600],
            "engagement": int(round(float(r.get("score") or 0) * 100)),
            "timestamp": _to_iso_date(r.get("published_date")),
            "source": url,
        })
    return posts


class TrendAnalyzer:
    """Runs the insurance trend analysis for one question. Never raises."""

    def __init__(self, groq_client, web_search):
        self.groq_client = groq_client
        self.web_search = web_search  # web_search.TavilySearch

    # --------------------------------------------------------------
    # 1-2. collect posts
    # --------------------------------------------------------------
    def collect(self, question: str) -> tuple[list[dict], str]:
        """Returns (posts, data_source description)."""
        if self.web_search is not None and self.web_search.enabled:
            results = []
            for query in [question, *config.TRENDS_QUERIES]:
                results.extend(self.web_search.search_detailed(
                    query, max_results=config.TRENDS_RESULTS_PER_QUERY,
                    topic="news", time_range=config.TRENDS_TIME_RANGE))
            if config.TRENDS_INCLUDE_REDDIT:
                results.extend(self.web_search.search_detailed(
                    "insurance claim premium scam", max_results=config.TRENDS_RESULTS_PER_QUERY,
                    topic="general", time_range=config.TRENDS_TIME_RANGE,
                    include_domains=["reddit.com"]))
            posts = results_to_posts(results)
            if len(posts) >= config.TRENDS_MIN_POSTS:
                return posts, (f"live Tavily web/news results ({len(posts)} articles and posts "
                               f"from the last {config.TRENDS_TIME_RANGE})")
            reason = f"Tavily returned only {len(posts)} usable results"
        else:
            reason = "Tavily is not configured (no TAVILY_API_KEY)"
        return [], f"offline sample dataset (381 mock posts), because {reason}"

    # --------------------------------------------------------------
    # 3. analyze
    # --------------------------------------------------------------
    def analyze(self, posts: list[dict]) -> dict:
        common = dict(platforms=None, date_range=config.TRENDS_WINDOW, engine=config.TRENDS_ENGINE,
                      api_key=config.GROQ_API_KEY or None)
        if posts:
            output, _ = run_pipeline(source="custom", custom_posts=posts, **common)
        else:
            output, _ = run_pipeline(source="mock", **common)
        return output

    # --------------------------------------------------------------
    # 4. answer
    # --------------------------------------------------------------
    @staticmethod
    def _report(trends: list[dict], data_source: str) -> str:
        lines = [f"Data source: {data_source}", f"Trends found: {len(trends)}", ""]
        for i, t in enumerate(trends, 1):
            growth = "n/a" if t.get("growth_rate") is None else f"{t['growth_rate']:+.0f}%"
            lines.append(
                f"{i}. {t['trend_name']} | category: {t['industry_tag']} | type: {t['trend_type']} | "
                f"posts: {t['volume']} | growth ({config.TRENDS_WINDOW}): {growth} | "
                f"mood: {t['sentiment_score']:+.2f} | risk: {t.get('risk_level', 'n/a')}"
                + (f" ({t['risk_reason']})" if t.get("risk_reason") else ""))
            lines.append(f"   summary: {t['summary']}")
            for s in t.get("sample_posts", [])[:2]:
                lines.append(f"   example: {s[:200]}")
        return "\n".join(lines)

    @staticmethod
    def trend_table(trends: list[dict]) -> str:
        rows = ["| # | Trend | Category | Posts | Growth | Mood | Risk |", "|---|---|---|---|---|---|---|"]
        for i, t in enumerate(trends, 1):
            growth = "n/a" if t.get("growth_rate") is None else f"{t['growth_rate']:+.0f}%"
            name = t["trend_name"].replace("|", "/")
            rows.append(f"| {i} | {name} | {t['industry_tag']} | {t['volume']} | {growth} | "
                        f"{t['sentiment_score']:+.2f} | {t.get('risk_level', '')} |")
        return "\n".join(rows)

    def write_answer(self, question: str, trends: list[dict], data_source: str) -> str:
        table = self.trend_table(trends)
        try:
            response = self.groq_client.chat.completions.create(
                model=config.GROQ_MODEL,
                messages=[
                    {"role": "system", "content": TRENDS_SYSTEM_PROMPT},
                    {"role": "user", "content": f"Trend report:\n{self._report(trends, data_source)}\n\n"
                                                f"Question: {question}"},
                ],
                temperature=config.GROQ_TEMPERATURE,
                max_tokens=config.GROQ_MAX_TOKENS,
            )
            text = (response.choices[0].message.content or "").strip()
            if not text:
                raise ValueError("empty answer")
        except Exception:
            high = [t for t in trends if t.get("risk_level") == "HIGH"]
            text = (f"I analysed {sum(t['volume'] for t in trends)} insurance items "
                    f"({data_source}) and found {len(trends)} trends.")
            if high:
                text += (" HIGH-risk trends that must not be used in campaigns: "
                         + ", ".join(t["industry_tag"] for t in high) + ".")
        return f"{text}\n\n**Trend overview** ({data_source})\n\n{table}"

    # --------------------------------------------------------------
    def run(self, question: str) -> dict:
        posts, data_source = self.collect(question)
        try:
            output = self.analyze(posts)
        except Exception as exc:  # never break the chat
            return {"answer": f"The trend analysis failed: {exc}", "sources": [], "trends": [],
                    "trend_data_source": data_source}
        trends = output.get("trends", [])
        if not trends:
            return {"answer": "I couldn't find enough insurance-related content to detect trends "
                              f"({data_source}).", "sources": [], "trends": [],
                    "trend_data_source": data_source}

        answer = self.write_answer(question, trends, data_source)

        # Sources: the articles behind the top trends' sample posts (live data only)
        url_by_text = {p["text"]: p["source"] for p in posts}
        sources, seen = [], set()
        for t in trends:
            for text in t.get("sample_posts", []):
                url = url_by_text.get(text)
                if url and url not in seen:
                    seen.add(url)
                    sources.append({"label": f"{t['industry_tag']}: {text[:90]}", "detail": url,
                                    "kind": "web", "title": t["industry_tag"], "url": url, "snippet": text[:300]})
        return {"answer": answer, "sources": sources[:12], "trends": trends,
                "trend_data_source": data_source}
