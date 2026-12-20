"""Charts under a trends answer: category pie and compliance-risk donut."""
import trend_charts

TRENDS = [
    {"trend_name": "Claims delays", "industry_tag": "Claims Experience", "volume": 15, "risk_level": "LOW"},
    {"trend_name": "Claim rejections", "industry_tag": "Claims Experience", "volume": 5, "risk_level": "LOW"},
    {"trend_name": "OTP scams", "industry_tag": "Fraud & Mis-selling Signal", "volume": 6, "risk_level": "HIGH"},
    {"trend_name": "AI apps", "industry_tag": "InsurTech & Digital", "volume": 4, "risk_level": None},
]


def test_chart_rows_keep_only_what_the_charts_need():
    rows = trend_charts.chart_rows(TRENDS)
    assert rows[2] == {"Trend": "OTP scams", "Category": "Fraud & Mis-selling Signal", "Posts": 6, "Risk": "HIGH"}
    assert rows[3]["Risk"] == "NONE"


def test_pie_sums_posts_per_category():
    spec = trend_charts.category_pie(trend_charts.chart_rows(TRENDS)).to_dict()
    data = next(iter(spec["datasets"].values()))
    by_cat = {d["Category"]: (d["Posts"], d["Share"]) for d in data}
    assert by_cat["Claims Experience"] == (20, 66.7) and spec["mark"]["type"] == "arc"


def test_risk_donut_counts_trends_with_fixed_colours():
    spec = trend_charts.risk_donut(trend_charts.chart_rows(TRENDS)).to_dict()
    data = {d["Risk"]: d["Trends"] for d in next(iter(spec["datasets"].values()))}
    assert data == {"HIGH": 1, "LOW": 2, "NONE": 1}
    assert spec["encoding"]["color"]["scale"]["range"][0] == "#B8461A"


def test_render_does_nothing_without_data():
    class NoStreamlit:  # any call would fail
        pass
    trend_charts.render(NoStreamlit(), [])
