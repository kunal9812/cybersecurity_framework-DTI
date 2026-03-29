"""
adaptive_learning.py
--------------------
Adaptive incremental learning using sklearn's SGDClassifier (partial_fit).

Key concepts:
- Experience Buffer:  remember old samples to avoid forgetting
- Drift Detector:     notice when accuracy is dropping
- Incremental Update: update model without full retraining
"""

import numpy as np
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score
from collections import deque
from typing import List, Tuple, Optional


class ExperienceBuffer:
    """Circular buffer storing recent validated samples for replay."""
    def __init__(self, capacity=2000):
        self.X = deque(maxlen=capacity)
        self.y = deque(maxlen=capacity)

    def add(self, X, y):
        for i in range(len(X)):
            self.X.append(X[i])
            self.y.append(y[i])

    def sample(self, n):
        n = min(n, len(self.X))
        if n == 0:
            return np.array([]).reshape(0, 1), np.array([])
        idx = np.random.choice(len(self.X), n, replace=False)
        return np.array([self.X[i] for i in idx]), np.array([self.y[i] for i in idx])

    def __len__(self):
        return len(self.X)


class DriftDetector:
    """Sliding window drift detector."""
    def __init__(self, window_size=100, drift_threshold=0.10):
        self.window_size      = window_size
        self.drift_threshold  = drift_threshold
        self.window           = deque(maxlen=window_size)
        self.reference_acc    = None
        self.drift_count      = 0

    def update(self, y_true, y_pred):
        for c in (y_true == y_pred).astype(float):
            self.window.append(c)
        if len(self.window) < self.window_size:
            return False
        current = np.mean(list(self.window))
        if self.reference_acc is None:
            self.reference_acc = current
            return False
        drop = self.reference_acc - current
        if drop > self.drift_threshold:
            self.drift_count += 1
            print(f"  [Drift] Accuracy dropped {self.reference_acc:.1%} -> {current:.1%}")
            self.reference_acc = current
            return True
        self.reference_acc = 0.95 * self.reference_acc + 0.05 * current
        return False


class AdaptiveIncrementalUpdater:
    """
    Uses SGDClassifier.partial_fit() for online incremental learning.
    Blends new data with replayed old data (experience replay).
    """
    def __init__(self, n_features, buffer_capacity=2000):
        # SGDClassifier supports partial_fit (incremental learning)
        self.sgd = SGDClassifier(
            loss='log_loss',        # logistic regression loss
            alpha=0.001,
            random_state=42,
            max_iter=1
        )
        # Initialize with dummy data so partial_fit knows the classes
        dummy_X = np.zeros((2, n_features))
        dummy_y = np.array([0, 1])
        self.sgd.partial_fit(dummy_X, dummy_y, classes=np.array([0, 1]))

        self.buffer     = ExperienceBuffer(capacity=buffer_capacity)
        self.n_features = n_features
        self.update_count = 0
        print("AdaptiveIncrementalUpdater initialized")

    def update(self, X_new, y_new, n_passes=3):
        """Incremental update with experience replay."""
        if len(X_new) == 0:
            return

        self.buffer.add(X_new, y_new)
        n_replay = min(len(X_new), len(self.buffer))
        X_replay, y_replay = self.buffer.sample(n_replay)

        if len(X_replay) > 0:
            X_combined = np.vstack([X_new, X_replay])
            y_combined = np.concatenate([y_new, y_replay])
        else:
            X_combined, y_combined = X_new, y_new

        idx = np.random.permutation(len(X_combined))
        X_combined, y_combined = X_combined[idx], y_combined[idx]

        for _ in range(n_passes):
            self.sgd.partial_fit(X_combined, y_combined, classes=np.array([0, 1]))

        self.update_count += 1
        print(f"  Incremental update #{self.update_count}: "
              f"{len(X_new)} new + {len(X_replay)} replay samples")

    def predict(self, X):
        return self.sgd.predict(X)


def simulate_concept_drift(X_test, y_test, n_chunks=5, drift_intensity=0.4):
    """Simulates drifting data by adding increasing noise to later chunks."""
    chunk_size = len(X_test) // n_chunks
    chunks = []
    for i in range(n_chunks):
        s, e = i * chunk_size, (i + 1) * chunk_size
        X_c = X_test[s:e].copy()
        y_c = y_test[s:e].copy()
        noise = drift_intensity * (i / max(n_chunks - 1, 1))
        if noise > 0:
            X_c += np.random.randn(*X_c.shape) * noise
        chunks.append((X_c, y_c, f"Chunk {i+1}"))
    return chunks


def evaluate_adaptive_vs_static(static_model, adaptive_updater: AdaptiveIncrementalUpdater,
                                  chunks: List[Tuple]):
    """Compare static model vs incrementally updated model on drifting chunks."""
    static_acc   = []
    adaptive_acc = []
    drift_detector = DriftDetector()

    print("\nStatic vs Adaptive Model on Drifting Data:")
    print(f"{'Chunk':<12} {'Static':<12} {'Adaptive':<12} {'Drift?'}")
    print("-" * 45)

    for X_c, y_c, name in chunks:
        sa = accuracy_score(y_c, static_model.predict(X_c))
        aa = accuracy_score(y_c, adaptive_updater.predict(X_c))

        # Detect drift
        drift = drift_detector.update(y_c, adaptive_updater.predict(X_c))

        # Update adaptive model on a portion of the chunk
        n_up = min(150, len(X_c))
        idx  = np.random.choice(len(X_c), n_up, replace=False)
        adaptive_updater.update(X_c[idx], y_c[idx])

        # Re-evaluate after update
        aa = accuracy_score(y_c, adaptive_updater.predict(X_c))

        static_acc.append(sa)
        adaptive_acc.append(aa)
        print(f"{name:<12} {sa:.1%}{'':4} {aa:.1%}{'':4} {'YES' if drift else 'no'}")

    print("-" * 45)
    print(f"{'Average':<12} {np.mean(static_acc):.1%}{'':4} {np.mean(adaptive_acc):.1%}")
    return {'static_accuracies': static_acc, 'adaptive_accuracies': adaptive_acc,
            'chunks': [c[2] for c in chunks]}
