"""
Main pipeline runner for customer segmentation.
"""

import yaml
import pandas as pd
import numpy as np
from pathlib import Path

from src.data_loader import DataLoader
from src.preprocessor import DataPreprocessor
from src.clustering import ClusteringModels
from src.evaluator import ClusteringEvaluator
from src.visualizer import ClusteringVisualizer


def load_config(config_path: str = "config.yaml") -> dict:
    """Load configuration from YAML file."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def run_pipeline(config: dict) -> None:
    """
    Run complete customer segmentation pipeline.
    
    Args:
        config: Configuration dictionary
    """
    print("=" * 60)
    print("Customer Segmentation Pipeline")
    print("=" * 60)
    
    # Load data
    print("\n1. Loading data...")
    loader = DataLoader(config["data"]["raw_dir"])
    raw_data = loader.load_raw_data(config["data"]["raw_file"])
    print(f"   Loaded {len(raw_data)} records with {len(raw_data.columns)} features")
    
    # Preprocess
    print("\n2. Preprocessing data...")
    preprocessor = DataPreprocessor()
    processed_data = preprocessor.preprocess(raw_data)
    loader.save_processed_data(processed_data)
    print("   Data preprocessing complete")
    
    # Clustering
    print("\n3. Clustering...")
    X = processed_data.values
    
    models_results = {}
    
    # K-Means
    print("   - K-Means...")
    kmeans_model, kmeans_labels = ClusteringModels.kmeans(
        X, n_clusters=config["clustering"]["kmeans"]["n_clusters"]
    )
    models_results["kmeans"] = ClusteringEvaluator.evaluate_all_metrics(X, kmeans_labels)
    
    # Hierarchical
    print("   - Hierarchical Clustering...")
    hier_model, hier_labels = ClusteringModels.hierarchical(
        X, n_clusters=config["clustering"]["hierarchical"]["n_clusters"]
    )
    models_results["hierarchical"] = ClusteringEvaluator.evaluate_all_metrics(X, hier_labels)
    
    # DBSCAN
    print("   - DBSCAN...")
    dbscan_model, dbscan_labels = ClusteringModels.dbscan(
        X, eps=config["clustering"]["dbscan"]["eps"]
    )
    models_results["dbscan"] = ClusteringEvaluator.evaluate_all_metrics(X, dbscan_labels)
    
    # GMM
    print("   - Gaussian Mixture Model...")
    gmm_model, gmm_labels = ClusteringModels.gmm(
        X, n_components=config["clustering"]["gmm"]["n_components"]
    )
    models_results["gmm"] = ClusteringEvaluator.evaluate_all_metrics(X, gmm_labels)
    
    # Evaluate
    print("\n4. Evaluating models...")
    comparison_df = ClusteringEvaluator.compare_models(models_results)
    print("\n" + comparison_df.to_string())
    
    print("\n" + "=" * 60)
    print("Pipeline completed successfully!")
    print("=" * 60)


if __name__ == "__main__":
    config = load_config()
    run_pipeline(config)
