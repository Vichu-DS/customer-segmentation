"""
Data loading utilities for customer segmentation project.
"""

import pandas as pd
import numpy as np
from pathlib import Path


class DataLoader:
    """Load and manage customer data."""
    
    def __init__(self, filepath):
        """Initialize with filepath."""
        self.filepath = filepath

    def load_data(self):
        """Load and return the raw dataset."""
        df = pd.read_csv(self.filepath)
        return df
    
    def load_raw_data(self, filename="Mall_Customers.csv"):
        """Load raw customer data."""
        filepath = Path(self.filepath) / filename if Path(self.filepath).is_dir() else Path(self.filepath)
        if not filepath.exists():
            raise FileNotFoundError(f"Data file not found: {filepath}")
        return pd.read_csv(filepath)
    
    def get_info(self, df):
        """Return dataset info."""
        return {
            "shape": df.shape,
            "dtypes": df.dtypes.to_dict(),
            "missing_values": df.isnull().sum().to_dict(),
            "columns": df.columns.tolist()
        }

    def save_processed_data(self, df, filepath="data/processed/scaled_features.csv"):
        """Save processed customer data."""
        output_path = Path(filepath)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_path, index=False)
        return output_path
