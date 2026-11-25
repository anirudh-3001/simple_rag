from collections import defaultdict


def group_clusters(posts):

    clusters = defaultdict(list)

    for post in posts:

        cluster_id = post["cluster_id"]

        clusters[cluster_id].append(post)

    return clusters