"""
Unit tests for clustering models and evaluators.
"""

import unittest
import numpy as np
from sklearn.datasets import make_blobs

from src.clustering import ClusteringModels
from src.evaluator import ClusteringEvaluator


class TestClusteringModels(unittest.TestCase):
    """Test clustering models."""
    
    def setUp(self):
        """Set up test data."""
        self.X, self.y_true = make_blobs(n_samples=100, n_features=4, centers=3, random_state=42)
    
    def test_kmeans(self):
        """Test K-Means clustering."""
        model, labels = ClusteringModels.kmeans(self.X, n_clusters=3)
        self.assertEqual(len(labels), 100)
        self.assertTrue(all(0 <= label < 3 for label in labels))
    
    def test_hierarchical(self):
        """Test Hierarchical clustering."""
        model, labels = ClusteringModels.hierarchical(self.X, n_clusters=3)
        self.assertEqual(len(labels), 100)
        self.assertTrue(all(0 <= label < 3 for label in labels))
    
    def test_dbscan(self):
        """Test DBSCAN clustering."""
        model, labels = ClusteringModels.dbscan(self.X, eps=1.0, min_samples=5)
        self.assertEqual(len(labels), 100)
    
    def test_gmm(self):
        """Test Gaussian Mixture Model."""
        model, labels = ClusteringModels.gmm(self.X, n_components=3)
        self.assertEqual(len(labels), 100)


class TestClusteringEvaluator(unittest.TestCase):
    """Test clustering evaluator metrics."""
    
    def setUp(self):
        """Set up test data."""
        self.X, _ = make_blobs(n_samples=100, n_features=4, centers=3, random_state=42)
        self.labels = np.array([0, 1, 2] * 33 + [0])
    
    def test_silhouette_score(self):
        """Test Silhouette score calculation."""
        score = ClusteringEvaluator.silhouette_score_metric(self.X, self.labels)
        self.assertIsInstance(score, float)
        self.assertTrue(-1 <= score <= 1)
    
    def test_davies_bouldin_score(self):
        """Test Davies-Bouldin index calculation."""
        score = ClusteringEvaluator.davies_bouldin_score_metric(self.X, self.labels)
        self.assertIsInstance(score, float)
        self.assertTrue(score >= 0)
    
    def test_calinski_harabasz_score(self):
        """Test Calinski-Harabasz score calculation."""
        score = ClusteringEvaluator.calinski_harabasz_score_metric(self.X, self.labels)
        self.assertIsInstance(score, float)
        self.assertTrue(score >= 0)
    
    def test_evaluate_all_metrics(self):
        """Test all metrics evaluation."""
        metrics = ClusteringEvaluator.evaluate_all_metrics(self.X, self.labels)
        self.assertIn("silhouette", metrics)
        self.assertIn("davies_bouldin", metrics)
        self.assertIn("calinski_harabasz", metrics)
        self.assertIn("n_clusters", metrics)


if __name__ == "__main__":
    unittest.main()
