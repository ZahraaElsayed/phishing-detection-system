# src/evaluation.py

# Import required libraries
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
import numpy as np
import pandas as pd

# Define unified evaluation function
def evaluate_model(model, X_test, y_test, model_name):
    """
    Unified evaluation function for ML models.
    Computes Accuracy, Precision, Recall, F1, ROC-AUC, and Confusion Matrix.
    """
    # Predictions
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    # Metrics dictionary
    metrics = {
        'Model' : model_name,
        'Accuracy' : round(accuracy_score(y_test, y_pred), 4),
        'Precision' : round(precision_score(y_test, y_pred, zero_division=0), 4),
        'Recall' : round(recall_score(y_test, y_pred, zero_division=0), 4),
        'F1-Score' : round(f1_score(y_test, y_pred, zero_division=0), 4),
        'ROC-AUC' : round(roc_auc_score(y_test, y_prob), 4),
    }

    # Confusion Matrix 
    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()

    # Print results
    print("\n" + "="*60)
    print(f" {model_name}")
    print("="*60)
    for k, v in metrics.items():
        if k != "Model":
            print(f"{k:<12}: {v}")
    print(f"FPR : {round(fp/(fp+tn)*100, 2)}%")
    print(f"Confusion : TN={tn:,} FP={fp:,} | FN={fn:,} TP={tp:,}")

    return metrics
