
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)


class Evaluator:
    """Calculate clustering evaluation metrics."""

    @staticmethod
    def _filter_noise(X, labels):
        labels = np.asarray(labels)
        mask = labels != -1
        if mask.any():
            return X[mask], labels[mask]
        return X, labels

    @staticmethod
    def _n_clusters(labels):
        labels = np.asarray(labels)
        return len(set(labels) - {-1})

    @staticmethod
    def silhouette_score_metric(X, labels):
        X_eval, labels_eval = Evaluator._filter_noise(X, labels)
        if Evaluator._n_clusters(labels_eval) < 2:
            return -1.0
        return float(silhouette_score(X_eval, labels_eval))

    @staticmethod
    def davies_bouldin_score_metric(X, labels):
        X_eval, labels_eval = Evaluator._filter_noise(X, labels)
        if Evaluator._n_clusters(labels_eval) < 2:
            return float("inf")
        return float(davies_bouldin_score(X_eval, labels_eval))

    @staticmethod
    def calinski_harabasz_score_metric(X, labels):
        X_eval, labels_eval = Evaluator._filter_noise(X, labels)
        if Evaluator._n_clusters(labels_eval) < 2:
            return 0.0
        return float(calinski_harabasz_score(X_eval, labels_eval))

    @staticmethod
    def evaluate(X, labels):
        """Calculate all clustering evaluation metrics."""
        return {
            "silhouette": Evaluator.silhouette_score_metric(X, labels),
            "davies_bouldin": Evaluator.davies_bouldin_score_metric(X, labels),
            "calinski_harabasz": Evaluator.calinski_harabasz_score_metric(X, labels),
            "n_clusters": Evaluator._n_clusters(labels),
        }

    @staticmethod
    def evaluate_all_metrics(X, labels):
        """Compatibility wrapper used by the pipeline and tests."""
        return Evaluator.evaluate(X, labels)

    @staticmethod
    def compare_models(models_results):
        """Return a comparison table from model metric dictionaries."""
        return pd.DataFrame.from_dict(models_results, orient="index")

    @staticmethod
    def elbow_method(X, max_k=10):
        """Find inertia and silhouette values for k from 2 to max_k."""
        inertias = []
        silhouettes = []

        for k in range(2, max_k + 1):
            kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
            labels = kmeans.fit_predict(X)
            inertias.append(kmeans.inertia_)
            silhouettes.append(silhouette_score(X, labels))

        return inertias, silhouettes


ClusteringEvaluator = Evaluator
