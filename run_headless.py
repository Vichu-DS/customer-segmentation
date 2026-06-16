from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.append(str(PROJECT_ROOT))

import pandas as pd
import numpy as np
from sklearn.metrics import silhouette_score

from src.clustering import ClusteringModels
from src.preprocessor import Preprocessor

DATA_PATH = PROJECT_ROOT / "data" / "raw" / "Mall_Customers.csv"
FEATURES = ["Age", "Annual Income (k$)", "Spending Score (1-100)"]


def main():
    try:
        df = pd.read_csv(DATA_PATH)
    except Exception as e:
        print(f"Failed to load data: {e}")
        return

    preprocessor = Preprocessor()
    X_scaled, feat_names = preprocessor.preprocess(df, FEATURES)

    print("Raw data sample:")
    print(df.head().to_string(index=False))
    print()

    print(f"Using features: {feat_names}")
    print(f"Scaled feature shape: {X_scaled.shape}")

    # Run K-Means with 5 clusters
    model, labels = ClusteringModels.kmeans(X_scaled, n_clusters=5)

    print('\nCluster counts:')
    unique, counts = np.unique(labels, return_counts=True)
    for u, c in zip(unique, counts):
        print(f"  Cluster {u}: {c} customers")

    try:
        score = silhouette_score(X_scaled, labels)
        print(f"\nSilhouette score (KMeans, k=5): {score:.4f}")
    except Exception as e:
        print(f"Could not compute silhouette score: {e}")

    clustered = df.copy()
    clustered['Cluster'] = labels
    print('\nClustered data sample:')
    print(clustered[["CustomerID", "Gender", "Age", "Annual Income (k$)", "Spending Score (1-100)", "Cluster"]].head().to_string(index=False))


if __name__ == '__main__':
    main()
