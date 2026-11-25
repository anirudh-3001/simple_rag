from datetime import date, timedelta


def parse_date_range(date_range):
    """'7d' -> 7, '14d' -> 14. Falls back to 7."""
    try:
        return int(str(date_range).lower().rstrip("d"))
    except ValueError:
        return 7


def _to_date(ts):
    return date.fromisoformat(str(ts)[:10])


def reference_date(all_posts):
    """Latest post date in the dataset. With live data, use date.today() instead."""
    return max(_to_date(p["timestamp"]) for p in all_posts)


def calculate_growth_rate(cluster_posts, ref_date, window_days):
    """% change in post count: current window vs the window before it.
    Returns None when the previous window has no posts."""
    current_start = ref_date - timedelta(days=window_days)
    previous_start = ref_date - timedelta(days=2 * window_days)

    current = sum(1 for p in cluster_posts if current_start < _to_date(p["timestamp"]) <= ref_date)
    previous = sum(1 for p in cluster_posts if previous_start < _to_date(p["timestamp"]) <= current_start)

    if previous == 0:
        return None
    return round((current - previous) / previous * 100, 1)
