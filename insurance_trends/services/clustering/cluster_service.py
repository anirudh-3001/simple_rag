from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


class ClusterService:
    """KMeans with the number of clusters chosen by silhouette score
    instead of a hard-coded k."""

    def __init__(self, min_k=4, max_k=12):
        self.min_k = min_k
        self.max_k = max_k

    def _fit(self, embeddings, k):
        model = KMeans(n_clusters=k, random_state=42, n_init=20, max_iter=500)
        return model.fit_predict(embeddings)

    def cluster_posts(self, embeddings):

        n = len(embeddings)
        if n < self.min_k + 1:
            return self._fit(embeddings, max(1, min(n, 2)))

        best_labels, best_score = None, -1
        for k in range(self.min_k, min(self.max_k, n - 1) + 1):
            labels = self._fit(embeddings, k)
            score = silhouette_score(embeddings, labels)
            if score > best_score:
                best_labels, best_score = labels, score
        return best_labels
