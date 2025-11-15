"""
Model Training Module
This module handles training machine learning models.
"""

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
import pickle
import os


def train_random_forest(X_train, y_train, n_estimators=100, random_state=42):
    """Train a Random Forest classifier."""
    print("Training Random Forest model...")
    model = RandomForestClassifier(n_estimators=n_estimators, random_state=random_state)
    model.fit(X_train, y_train)
    print("Random Forest training complete!")
    return model


def train_logistic_regression(X_train, y_train, max_iter=1000, random_state=42):
    """Train a Logistic Regression model."""
    print("Training Logistic Regression model...")
    model = LogisticRegression(max_iter=max_iter, random_state=random_state)
    model.fit(X_train, y_train)
    print("Logistic Regression training complete!")
    return model


def train_svm(X_train, y_train, kernel='rbf', random_state=42):
    """Train an SVM classifier."""
    print("Training SVM model...")
    model = SVC(kernel=kernel, random_state=random_state, probability=True)
    model.fit(X_train, y_train)
    print("SVM training complete!")
    return model


def save_model(model, filepath):
    """Save trained model to disk."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, 'wb') as f:
        pickle.dump(model, f)
    print(f"Model saved to {filepath}")


def load_model(filepath):
    """Load model from disk."""
    with open(filepath, 'rb') as f:
        model = pickle.load(f)
    print(f"Model loaded from {filepath}")
    return model


if __name__ == "__main__":
    from data_preprocessing import load_data, preprocess_data
    
    # Load and preprocess data
    data = load_data("../data/iris_dataset.csv")
    X_train, X_test, y_train, y_test, scaler, le = preprocess_data(data, 'species')
    
    # Train models
    rf_model = train_random_forest(X_train, y_train)
    lr_model = train_logistic_regression(X_train, y_train)
    svm_model = train_svm(X_train, y_train)
    
    # Save models
    save_model(rf_model, "../models/random_forest.pkl")
    save_model(lr_model, "../models/logistic_regression.pkl")
    save_model(svm_model, "../models/svm.pkl")
