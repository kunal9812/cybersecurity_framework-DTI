import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from typing import Dict, List, Optional
from .baseline_model import get_predictions
from .trust_scoring import TrustScoringEngine, compute_anomaly_scores
from .adaptive_learning import AdaptiveIncrementalUpdater, DriftDetector


class AdaptiveTrustAwareFramework:
    def __init__(self, model, n_features,
                 trust_alpha=0.35, trust_beta=0.25, trust_gamma=0.40,
                 min_trust=0.40, drift_threshold=0.08, buffer_capacity=2000):
        self.model     = model
        self.min_trust = min_trust
        self.trust_engine = TrustScoringEngine(
            alpha=trust_alpha, beta=trust_beta, gamma=trust_gamma)
        self.adaptive = AdaptiveIncrementalUpdater(
            n_features=n_features, buffer_capacity=buffer_capacity)
        self.drift_detector   = DriftDetector(drift_threshold=drift_threshold)
        self.total_processed  = 0
        self.total_blocked    = 0
        self.total_flagged    = 0
        self.total_updates    = 0
        self.metrics_log      = []
        print("\n" + "="*55)
        print("  Adaptive Trust-Aware Defense Framework Ready")
        print("="*55)

    def fit_trust_baseline(self, X_clean):
        self.trust_engine.fit_baseline(X_clean)

    def process_batch(self, X, y_true=None, source_ids=None, auto_adapt=True):
        n = len(X)
        self.total_processed += n
        if source_ids is None:
            source_ids = [f"src_{i%10}" for i in range(n)]

        anomaly_scores = compute_anomaly_scores(self.model, X)
        trust_results  = self.trust_engine.compute_batch_trust(X, source_ids, anomaly_scores)
        trust_scores   = np.array([r['trust_score'] for r in trust_results])
        decisions      = [r['decision'] for r in trust_results]

        n_blocked = sum(1 for d in decisions if d == 'BLOCK')
        n_review  = sum(1 for d in decisions if d == 'REVIEW')
        self.total_blocked += n_blocked
        self.total_flagged += n_review

        trusted_mask = trust_scores >= self.min_trust
        predictions  = np.full(n, -1, dtype=int)
        if trusted_mask.sum() > 0:
            preds, _ = get_predictions(self.model, X[trusted_mask])
            predictions[trusted_mask] = preds

        drift = False
        if y_true is not None and trusted_mask.sum() > 0:
            drift = self.drift_detector.update(
                y_true[trusted_mask], predictions[trusted_mask])
            if drift and auto_adapt:
                n_up = min(200, trusted_mask.sum())
                idx  = np.random.choice(np.where(trusted_mask)[0], n_up, replace=False)
                self.adaptive.update(X[idx], y_true[idx])
                self.total_updates += 1

        metrics = {}
        if y_true is not None:
            vm = predictions != -1
            if vm.sum() > 0:
                metrics = {
                    'accuracy':  accuracy_score(y_true[vm], predictions[vm]),
                    'f1':        f1_score(y_true[vm], predictions[vm], average='binary', zero_division=0),
                    'precision': precision_score(y_true[vm], predictions[vm], average='binary', zero_division=0),
                    'recall':    recall_score(y_true[vm], predictions[vm], average='binary', zero_division=0),
                    'fpr':       self._fpr(y_true[vm], predictions[vm]),
                    'fnr':       self._fnr(y_true[vm], predictions[vm]),
                }
                self.metrics_log.append(metrics)

        return {'predictions': predictions, 'trust_scores': trust_scores,
                'trust_results': trust_results, 'decisions': decisions,
                'trusted_mask': trusted_mask, 'n_blocked': n_blocked,
                'n_review': n_review, 'drift': drift, 'metrics': metrics}

    def defend_against_adversarial(self, X_clean, X_adv, y_true, attack_name="Attack"):
        """
        Correctly computes ASR before and after defense.
        
        ASR BEFORE = attacks that fool the undefended model
        ASR AFTER  = attacks that fool the model AND slip past the trust filter
                     (blocked attacks = successfully defended = don't count as success)
        """
        pred_clean   = self.model.predict(X_clean)
        pred_adv_raw = self.model.predict(X_adv)
        y_int        = y_true.astype(int)

        # Which samples was the model originally correct on?
        correct_originally = (pred_clean == y_int)
        # Which adversarial examples fooled the model?
        fooled = (pred_adv_raw != y_int) & correct_originally
        asr_before = float(fooled.sum() / max(correct_originally.sum(), 1))

        # Now apply trust filter to adversarial inputs
        anomaly_scores = compute_anomaly_scores(self.model, X_adv)
        source_ids     = [f"src_{i%10}" for i in range(len(X_adv))]
        trust_results  = self.trust_engine.compute_batch_trust(
            X_adv, source_ids, anomaly_scores)
        trust_scores   = np.array([r['trust_score'] for r in trust_results])
        trusted_mask   = trust_scores >= self.min_trust  # True = passed through

        # ASR after = fooled AND NOT blocked (slipped through the defense)
        fooled_and_passed  = fooled & trusted_mask
        fooled_and_blocked = fooled & (~trusted_mask)
        asr_after  = float(fooled_and_passed.sum() / max(correct_originally.sum(), 1))
        block_rate = float((~trusted_mask).sum() / len(X_adv))

        print(f"\n[{attack_name}]")
        print(f"   ASR without defense : {asr_before:.1%}")
        print(f"   Trust blocked       : {block_rate:.1%} of adversarial inputs")
        print(f"   Attacks stopped     : {fooled_and_blocked.sum()} / {fooled.sum()}")
        print(f"   ASR WITH defense    : {asr_after:.1%}  "
              f"({'↓' if asr_after < asr_before else '='}"
              f"{abs(asr_after-asr_before):.1%})")

        return {'attack': attack_name,
                'asr_undefended': asr_before,
                'asr_defended':   asr_after,
                'block_rate':     block_rate,
                'reduction':      asr_before - asr_after}

    def get_summary(self):
        avg = {}
        if self.metrics_log:
            for k in ['accuracy','f1','precision','recall','fpr','fnr']:
                vals = [m[k] for m in self.metrics_log if k in m]
                if vals: avg[k] = np.mean(vals)
        return {'total_processed': self.total_processed,
                'total_blocked':   self.total_blocked,
                'total_flagged':   self.total_flagged,
                'total_updates':   self.total_updates,
                'block_rate':      self.total_blocked / max(self.total_processed,1),
                'drift_events':    self.drift_detector.drift_count,
                'avg_metrics':     avg}

    def _fpr(self, y, p):
        fp = ((p==1)&(y==0)).sum(); tn = ((p==0)&(y==0)).sum()
        return float(fp / max(fp+tn, 1))
    def _fnr(self, y, p):
        fn = ((p==0)&(y==1)).sum(); tp = ((p==1)&(y==1)).sum()
        return float(fn / max(fn+tp, 1))