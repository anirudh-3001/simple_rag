from insurance_trends.services.metrics.metrics_service import (
    MetricsService
)

from insurance_trends.services.clustering.group_clusters import (
    group_clusters
)


def calculate_metrics(posts):

    clusters = group_clusters(posts)

    metrics_service = MetricsService()

    cluster_metrics = []

    for cluster_id, cluster_posts in clusters.items():

        volume = (
            metrics_service
            .calculate_volume(
                cluster_posts
            )
        )

        engagement = (
            metrics_service
            .calculate_engagement(
                cluster_posts
            )
        )

        cluster_metrics.append({

            "cluster_id":
                cluster_id,

            "volume":
                volume,

            "engagement":
                engagement
        })

    return cluster_metrics