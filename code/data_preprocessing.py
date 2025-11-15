"""
Data Preprocessing Module
This module handles loading and preprocessing data for ML models.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder


def load_data(filepath):
    """Load dataset from CSV file."""
    try:
        data = pd.read_csv(filepath)
        print(f"Data loaded successfully. Shape: {data.shape}")
        return data
    except Exception as e:
        print(f"Error loading data: {e}")
        return None


def preprocess_data(data, target_column, test_size=0.2, random_state=42):
    """
    Preprocess the dataset: split features and target, encode labels,
    split into train/test sets, and scale features.
    
    Args:
        data: DataFrame containing the dataset
        target_column: Name of the target column
        test_size: Proportion of test set
        random_state: Random seed for reproducibility
    
    Returns:
        X_train, X_test, y_train, y_test, scaler, label_encoder
    """
    # Separate features and target
    X = data.drop(columns=[target_column])
    y = data[target_column]
    
    # Encode target labels
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=test_size, random_state=random_state, stratify=y_encoded
    )
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    print(f"Training set size: {X_train_scaled.shape[0]}")
    print(f"Test set size: {X_test_scaled.shape[0]}")
    print(f"Number of classes: {len(label_encoder.classes_)}")
    
    return X_train_scaled, X_test_scaled, y_train, y_test, scaler, label_encoder


def get_data_statistics(data):
    """Print basic statistics about the dataset."""
    print("\n=== Dataset Statistics ===")
    print(data.describe())
    print("\n=== Missing Values ===")
    print(data.isnull().sum())
    print("\n=== Data Types ===")
    print(data.dtypes)


if __name__ == "__main__":
    # Example usage
    data = load_data("../data/iris_dataset.csv")
    if data is not None:
        get_data_statistics(data)
        X_train, X_test, y_train, y_test, scaler, le = preprocess_data(data, 'species')
