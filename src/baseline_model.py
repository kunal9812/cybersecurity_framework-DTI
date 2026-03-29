"""
baseline_model.py
-----------------
Neural network for threat detection using scikit-learn's MLPClassifier.
Easier to set up than PyTorch - no GPU/CUDA needed.

Architecture: Input -> 128 -> 64 -> 32 -> Output(2)
"""

import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (accuracy_score, f1_score, classification_report,
                              precision_score, recall_score)


def build_model(random_state=42):
    """Creates the MLP classifier with 3 hidden layers."""
    model = MLPClassifier(
        hidden_layer_sizes=(128, 64, 32),
        activation='relu',
        solver='adam',
        alpha=0.001,
        batch_size=256,
        learning_rate_init=0.001,
        max_iter=50,
        random_state=random_state,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=5,
        verbose=False
    )
    return model


def train_model(X_train, y_train, verbose=True):
    """Trains the neural network."""
    if verbose:
        print(f"Training neural network...")
        print(f"   Architecture: {X_train.shape[1]} -> 128 -> 64 -> 32 -> 2")
        print(f"   Samples: {len(X_train)}")
    model = build_model()
    model.fit(X_train, y_train)
    if verbose:
        print(f"   Training complete! ({model.n_iter_} iterations)")
    return model


def evaluate_model(model, X_test, y_test, label="Model", verbose=True):
    """Evaluates and prints key metrics."""
    y_pred = model.predict(X_test)
    acc  = accuracy_score(y_test, y_pred)
    f1   = f1_score(y_test, y_pred, average='binary', zero_division=0)
    prec = precision_score(y_test, y_pred, average='binary', zero_division=0)
    rec  = recall_score(y_test, y_pred, average='binary', zero_division=0)
    if verbose:
        print(f"\n[{label}]  Accuracy: {acc:.4f}  F1: {f1:.4f}  "
              f"Precision: {prec:.4f}  Recall: {rec:.4f}")
        print(classification_report(y_test, y_pred,
                                    target_names=['Normal', 'Attack'],
                                    zero_division=0))
    return {'accuracy': acc, 'f1': f1, 'precision': prec,
            'recall': rec, 'predictions': y_pred}


def get_predictions(model, X):
    """Returns (predictions, probabilities)."""
    return model.predict(X), model.predict_proba(X)
