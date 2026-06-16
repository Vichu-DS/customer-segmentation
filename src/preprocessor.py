"""
Data preprocessing and feature engineering utilities.
"""

import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder


class DataPreprocessor:
    """Handle data preprocessing and feature engineering."""

    DEFAULT_FEATURES = ['Age', 'Annual Income (k$)', 'Spending Score (1-100)']
    
    def __init__(self):
        """Initialize preprocessor."""
        self.scaler = StandardScaler()
        self.encoder = LabelEncoder()
    
    def _select_features(self, df, features):
        if features is not None:
            return features

        if all(feature in df.columns for feature in self.DEFAULT_FEATURES):
            return self.DEFAULT_FEATURES

        numeric_features = df.select_dtypes(include="number").columns.tolist()
        return [col for col in numeric_features if "id" not in col.lower()]

    def preprocess(self, df, features=None):
        """Prepare customer features for clustering."""
        selected_features = self._select_features(df, features)

        X = df[selected_features].copy()

        # Handle categorical if present
        for col in X.columns:
            if X[col].dtype == 'object':
                X[col] = self.encoder.fit_transform(X[col])

        # Scale features
        X_scaled = self.scaler.fit_transform(X)
        if features is None:
            return pd.DataFrame(X_scaled, columns=selected_features, index=df.index)

        return X_scaled, selected_features
    
    def inverse_transformer(self, X_scaled, features):
        """Inverse transform scaled data."""
        return self.scaler.inverse_transform(X_scaled)
    
    # use age , income and spending score for clustering
    # features = ['Age', 'Annual Income (k$)', 'Spending Score (1-100)']  
    # X_scaled, features_names = preprocess(df, features)


Preprocessor = DataPreprocessor
