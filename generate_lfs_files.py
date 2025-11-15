"""
Generate sample files for Git LFS demonstration
Creates pickle files (trained models) and larger CSV datasets
"""

import pickle
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.datasets import make_classification

# Set random seed for reproducibility
np.random.seed(42)

print("=" * 60)
print("Generating Large Files for Git LFS Demo")
print("=" * 60)

# 1. Generate a larger synthetic dataset
print("\n1. Creating large synthetic dataset...")
n_samples = 10000  # Large dataset with 10,000 samples
n_features = 20
n_classes = 3

X, y = make_classification(
    n_samples=n_samples,
    n_features=n_features,
    n_informative=15,
    n_redundant=5,
    n_classes=n_classes,
    n_clusters_per_class=2,
    random_state=42
)

# Create DataFrame with meaningful column names
feature_names = [f'feature_{i+1}' for i in range(n_features)]
df = pd.DataFrame(X, columns=feature_names)
df['target'] = y

# Save large dataset
large_dataset_path = 'data/large_synthetic_dataset.csv'
df.to_csv(large_dataset_path, index=False)
file_size = len(df.to_csv(index=False)) / 1024  # Size in KB
print(f"   ✓ Created: {large_dataset_path}")
print(f"   ✓ Size: {file_size:.2f} KB")
print(f"   ✓ Rows: {n_samples:,}, Columns: {n_features + 1}")

# 2. Generate and save trained models
print("\n2. Training and saving models as .pkl files...")

# Split data for training
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train Random Forest
print("   Training Random Forest...")
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)
rf_path = 'models/random_forest_model.pkl'
with open(rf_path, 'wb') as f:
    pickle.dump(rf_model, f)
import os
rf_size = os.path.getsize(rf_path) / 1024
print(f"   ✓ Saved: {rf_path} ({rf_size:.2f} KB)")

# Train Logistic Regression
print("   Training Logistic Regression...")
lr_model = LogisticRegression(max_iter=1000, random_state=42)
lr_model.fit(X_train, y_train)
lr_path = 'models/logistic_regression_model.pkl'
with open(lr_path, 'wb') as f:
    pickle.dump(lr_model, f)
lr_size = os.path.getsize(lr_path) / 1024
print(f"   ✓ Saved: {lr_path} ({lr_size:.2f} KB)")

# Train SVM
print("   Training SVM...")
svm_model = SVC(kernel='rbf', random_state=42, probability=True)
svm_model.fit(X_train, y_train)
svm_path = 'models/svm_model.pkl'
with open(svm_path, 'wb') as f:
    pickle.dump(svm_model, f)
svm_size = os.path.getsize(svm_path) / 1024
print(f"   ✓ Saved: {svm_path} ({svm_size:.2f} KB)")

# 3. Create model metadata
print("\n3. Creating model metadata...")
metadata = {
    'models': {
        'random_forest': {
            'filename': 'random_forest_model.pkl',
            'algorithm': 'Random Forest',
            'n_estimators': 100,
            'training_samples': len(X_train),
            'accuracy': rf_model.score(X_test, y_test)
        },
        'logistic_regression': {
            'filename': 'logistic_regression_model.pkl',
            'algorithm': 'Logistic Regression',
            'max_iter': 1000,
            'training_samples': len(X_train),
            'accuracy': lr_model.score(X_test, y_test)
        },
        'svm': {
            'filename': 'svm_model.pkl',
            'algorithm': 'Support Vector Machine',
            'kernel': 'rbf',
            'training_samples': len(X_train),
            'accuracy': svm_model.score(X_test, y_test)
        }
    },
    'dataset': {
        'filename': 'large_synthetic_dataset.csv',
        'n_samples': n_samples,
        'n_features': n_features,
        'n_classes': n_classes
    }
}

import json
metadata_path = 'models/models_metadata.json'
with open(metadata_path, 'w') as f:
    json.dump(metadata, f, indent=2)
print(f"   ✓ Saved: {metadata_path}")

print("\n" + "=" * 60)
print("Summary:")
print("=" * 60)
print(f"Large CSV file: {large_dataset_path}")
print(f"Model files (LFS tracked):")
print(f"  - {rf_path}")
print(f"  - {lr_path}")
print(f"  - {svm_path}")
print(f"\nTotal .pkl files size: {(rf_size + lr_size + svm_size):.2f} KB")
print(f"Total .csv files size: {file_size:.2f} KB")
print("\nAll files are ready for Git LFS!")
print("=" * 60)
