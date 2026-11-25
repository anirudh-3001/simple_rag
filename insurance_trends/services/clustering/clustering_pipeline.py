from insurance_trends.services.clustering.cluster_service import ClusterService


def attach_cluster_labels(posts, embeddings):

    labels = ClusterService().cluster_posts(embeddings)
    for idx, post in enumerate(posts):
        post["cluster_id"] = int(labels[idx])
    return posts
