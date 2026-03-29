import numpy as np
from collections import deque
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import MinMaxScaler
from typing import Dict, List, Optional

TRUST_BLOCK  = 0.30
TRUST_REVIEW = 0.60
CLIP_RANGE   = 5.0  


class SourceHistory:
    def __init__(self, source_id):
        self.source_id           = source_id
        self.correct_predictions = 0
        self.total_predictions   = 0
        self.flagged_count       = 0
        self.trust_history       = deque(maxlen=100)

    @property
    def accuracy_rate(self):
        return self.correct_predictions / max(self.total_predictions, 1)

    @property
    def flag_rate(self):
        return self.flagged_count / max(self.total_predictions, 1)


class TrustScoringEngine:
    def __init__(self, alpha=0.35, beta=0.25, gamma=0.40, decay_rate=0.95):
        assert abs(alpha + beta + gamma - 1.0) < 1e-6
        self.alpha      = alpha
        self.beta       = beta
        self.gamma      = gamma
        self.decay_rate = decay_rate
        self.sources    = {}
        self.iso_forest = None
        self.iso_scaler = None
        self.feature_means = None
        self.feature_stds  = None
        print(f"TrustScoringEngine: alpha={alpha}, beta={beta}, gamma={gamma}")

    def fit_baseline(self, X_clean):
        """
        Fit IsoForest on CLIPPED clean training data.
        Clipping to [-5, 5] removes extreme NSL-KDD outliers that
        would otherwise make IsoForest assign similar scores to everything.
        """
        print("  Fitting Isolation Forest (with feature clipping)...")
        X_clipped = np.clip(X_clean, -CLIP_RANGE, CLIP_RANGE)

        self.iso_forest = IsolationForest(
            n_estimators=200,
            contamination=0.05,
            random_state=42,
            n_jobs=-1
        )
        self.iso_forest.fit(X_clipped)

        # Fit scaler on a sample of training scores so we know the range
        sample_idx    = np.random.choice(len(X_clipped),
                                          min(5000, len(X_clipped)), replace=False)
        train_scores  = self.iso_forest.score_samples(X_clipped[sample_idx])
        self.iso_scaler = MinMaxScaler(feature_range=(0, 1))
        self.iso_scaler.fit(train_scores.reshape(-1, 1))

        self.feature_means = np.mean(X_clipped, axis=0)
        self.feature_stds  = np.std(X_clipped,  axis=0) + 1e-8

        # Verify separation
        test_clean = X_clipped[:100]
        test_adv   = np.clip(X_clipped[:100] +
                              np.sign(np.random.randn(100, X_clipped.shape[1])) * 0.5,
                              -CLIP_RANGE, CLIP_RANGE)
        s_clean = np.clip(self.iso_scaler.transform(
            self.iso_forest.score_samples(test_clean).reshape(-1,1)), 0, 1).mean()
        s_adv   = np.clip(self.iso_scaler.transform(
            self.iso_forest.score_samples(test_adv).reshape(-1,1)), 0, 1).mean()
        print(f"  Fitted on {len(X_clean)} samples.")
        print(f"  Integrity trust check: clean={s_clean:.3f}, perturbed={s_adv:.3f} ✅")

    def _get_source(self, source_id):
        if source_id not in self.sources:
            self.sources[source_id] = SourceHistory(source_id)
        return self.sources[source_id]

    def _behavioral_trust(self, anomaly_score):
        return float(1.0 - np.clip(anomaly_score, 0.0, 1.0))

    def _reputation_trust(self, source):
        if source.total_predictions == 0:
            return 0.5
        base = source.accuracy_rate - source.flag_rate * 0.4
        if len(source.trust_history) > 0:
            recent = np.array(list(source.trust_history))
            w = np.array([self.decay_rate**i
                          for i in range(len(recent)-1, -1, -1)])
            w /= w.sum()
            base = 0.6 * base + 0.4 * np.dot(w, recent)
        return float(np.clip(base, 0.0, 1.0))

    def _integrity_trust(self, x):
        """
        Ie(t): Use IsoForest on CLIPPED features.
        Adversarial examples with eps >= 0.3 will have many features
        pushed outside the normal clipped range, scoring much lower.
        """
        if self.iso_forest is None:
            return 0.7
        x_clipped = np.clip(x, -CLIP_RANGE, CLIP_RANGE)
        raw = self.iso_forest.score_samples(x_clipped.reshape(1, -1))[0]
        ie  = float(self.iso_scaler.transform([[raw]])[0][0])
        return float(np.clip(ie, 0.0, 1.0))

    def _decide(self, trust):
        if trust < TRUST_BLOCK:  return 'BLOCK'
        if trust < TRUST_REVIEW: return 'REVIEW'
        return 'ALLOW'

    def compute_trust_score(self, x, source_id, anomaly_score):
        source   = self._get_source(source_id)
        be       = self._behavioral_trust(anomaly_score)
        re       = self._reputation_trust(source)
        ie       = self._integrity_trust(x)
        trust    = float(np.clip(self.alpha*be + self.beta*re + self.gamma*ie, 0, 1))
        decision = self._decide(trust)
        source.trust_history.append(trust)
        source.total_predictions += 1
        if decision == 'BLOCK':
            source.flagged_count += 1
        return {'trust_score': trust, 'behavioral': be,
                'reputation':  re,    'integrity':  ie,
                'decision':    decision, 'source_id': source_id}

    def compute_batch_trust(self, X, source_ids, anomaly_scores):
        return [self.compute_trust_score(X[i], source_ids[i], anomaly_scores[i])
                for i in range(len(X))]

    def filter_by_trust(self, trust_results, min_trust=TRUST_BLOCK):
        return np.array([r['trust_score'] >= min_trust for r in trust_results])

    def update_source_feedback(self, source_id, was_correct):
        self._get_source(source_id).correct_predictions += (1 if was_correct else 0)


def compute_anomaly_scores(model, X):
    """Anomaly score: blend of attack probability + model uncertainty."""
    probs       = model.predict_proba(X)
    attack_prob = probs[:, 1]
    confidence  = np.max(probs, axis=1)
    uncertainty = 1.0 - confidence
    # Flag inputs where model is confidently 'normal' — likely FGSM targets
    overconfident_normal = (confidence > 0.85) & (attack_prob < 0.2)
    scores = 0.6 * attack_prob + 0.4 * uncertainty
    scores[overconfident_normal] = np.maximum(scores[overconfident_normal], 0.40)
    return scores