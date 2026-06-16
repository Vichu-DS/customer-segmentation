"""
Clustering algorithms and utilities.
"""

from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.mixture import GaussianMixture

class ClusteringModels:
    _models = {}

    def __init__(self, random_state=42):
        self.random_state = random_state

    @staticmethod
    def kmeans(X, n_clusters=5, random_state=42):
        """K-Means clustering."""
        model = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
        labels = model.fit_predict(X)
        ClusteringModels._models['kmeans'] = model
        return model, labels

    @staticmethod
    def hierarchical(X, n_clusters=5):
        """Hierarchical clustering."""
        model = AgglomerativeClustering(n_clusters=n_clusters)
        labels = model.fit_predict(X)
        ClusteringModels._models['hierarchical'] = model
        return model, labels

    @staticmethod
    def dbscan(X, eps=0.5, min_samples=5):
        """DBSCAN clustering."""
        model = DBSCAN(eps=eps, min_samples=min_samples)
        labels = model.fit_predict(X)
        ClusteringModels._models['dbscan'] = model
        return model, labels

    @staticmethod
    def gmm(X, n_components=5, random_state=42):
        """Gaussian Mixture Model"""
        model = GaussianMixture(n_components=n_components, random_state=random_state)
        labels = model.fit_predict(X)
        ClusteringModels._models['gmm'] = model
        return model, labels

    @classmethod
    def get_model(cls, name):
        return cls._models.get(name)
