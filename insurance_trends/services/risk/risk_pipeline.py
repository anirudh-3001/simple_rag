from insurance_trends.services.clustering.group_clusters import (
    group_clusters
)

from insurance_trends.services.risk.risk_engine import (
    RiskEngine
)


def detect_risks(posts):

    grouped = group_clusters(posts)

    engine = RiskEngine()

    risk_results = []

    for cluster_id, cluster_posts in grouped.items():

        risk = engine.assess_risk(
            cluster_posts
        )

        risk_results.append({

            "cluster_id":
                cluster_id,

            **risk
        })

    return risk_results