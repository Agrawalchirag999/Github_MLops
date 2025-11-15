"""
Model Evaluation Module
This module handles model evaluation and performance metrics.
"""

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import classification_report, confusion_matrix
import numpy as np


def evaluate_model(model, X_test, y_test, label_encoder=None):
    """
    Evaluate model performance on test data.
    
    Args:
        model: Trained model
        X_test: Test features
        y_test: Test labels
        label_encoder: LabelEncoder for class names (optional)
    
    Returns:
        Dictionary containing evaluation metrics
    """
    # Make predictions
    y_pred = model.predict(X_test)
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average='weighted')
    recall = recall_score(y_test, y_pred, average='weighted')
    f1 = f1_score(y_test, y_pred, average='weighted')
    
    metrics = {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1
    }
    
    # Print results
    print("\n=== Model Evaluation Results ===")
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-Score:  {f1:.4f}")
    
    # Print classification report
    print("\n=== Classification Report ===")
    if label_encoder is not None:
        target_names = label_encoder.classes_
        print(classification_report(y_test, y_pred, target_names=target_names))
    else:
        print(classification_report(y_test, y_pred))
    
    # Print confusion matrix
    print("\n=== Confusion Matrix ===")
    cm = confusion_matrix(y_test, y_pred)
    print(cm)
    
    return metrics


def compare_models(models_dict, X_test, y_test):
    """
    Compare multiple models on the same test set.
    
    Args:
        models_dict: Dictionary of {model_name: model}
        X_test: Test features
        y_test: Test labels
    
    Returns:
        Dictionary of {model_name: metrics}
    """
    results = {}
    
    print("\n=== Model Comparison ===")
    for name, model in models_dict.items():
        print(f"\nEvaluating {name}...")
        y_pred = model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        results[name] = {'accuracy': accuracy}
        print(f"{name} Accuracy: {accuracy:.4f}")
    
    # Find best model
    best_model = max(results.items(), key=lambda x: x[1]['accuracy'])
    print(f"\nBest Model: {best_model[0]} with accuracy {best_model[1]['accuracy']:.4f}")
    
    return results


if __name__ == "__main__":
    from data_preprocessing import load_data, preprocess_data
    from train_model import load_model
    
    # Load and preprocess data
    data = load_data("../data/iris_dataset.csv")
    X_train, X_test, y_train, y_test, scaler, le = preprocess_data(data, 'species')
    
    # Load and evaluate models
    try:
        rf_model = load_model("../models/random_forest.pkl")
        evaluate_model(rf_model, X_test, y_test, le)
    except FileNotFoundError:
        print("Models not found. Please train models first.")
