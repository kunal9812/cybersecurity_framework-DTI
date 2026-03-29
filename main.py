import sys, os, numpy as np
sys.path.insert(0, os.path.dirname(__file__))

from src import (load_nsl_kdd, train_model, evaluate_model,
                 fgsm_attack, pgd_attack, label_flipping_attack, compute_asr,
                 TrustScoringEngine, compute_anomaly_scores,
                 AdaptiveIncrementalUpdater, simulate_concept_drift,
                 evaluate_adaptive_vs_static, AdaptiveTrustAwareFramework)
from visualize import (plot_attack_success_rates, plot_trust_distribution,
                       plot_adaptive_vs_static, plot_metrics_comparison,
                       plot_trust_components)
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

def banner(t):
    print(f"\n{'='*58}\n  {t}\n{'='*58}")

def main():
    # ── 1. Data ───────────────────────────────────────────────
    banner("STEP 1: Load Data")
    X_train, X_test, y_train, y_test, scaler = load_nsl_kdd(
        train_path="data/KDDTrain+.txt",
        test_path="data/KDDTest+.txt"
    )

    # ── 2. Train baseline ─────────────────────────────────────
    banner("STEP 2: Train Baseline Neural Network")
    model    = train_model(X_train, y_train, verbose=True)
    baseline = evaluate_model(model, X_test, y_test, "Baseline (clean data)")

    # ── 3. Build framework FIRST (IsoForest needs to fit) ─────
    banner("STEP 3: Initialize Defense Framework")
    fw = AdaptiveTrustAwareFramework(
        model=model, n_features=X_train.shape[1],
        trust_alpha=0.35, trust_beta=0.25, trust_gamma=0.40,
        min_trust=0.40, drift_threshold=0.08, buffer_capacity=2000)
    fw.fit_trust_baseline(X_train)

    # ── 4. Adversarial attacks ────────────────────────────────
    banner("STEP 4: Adversarial Attack Simulation")
    # Use epsilon values that create detectable perturbations
    # (eps=0.5 shifts features by 0.5 std on clipped data → IsoForest detects it)
    n_att = min(500, len(X_test))
    np.random.seed(42)
    idx   = np.random.choice(len(X_test), n_att, replace=False)
    Xa, ya = X_test[idx], y_test[idx]

    print("\nFGSM attacks (epsilon on standardized features)...")
    X_fgsm_w = fgsm_attack(model, Xa, ya, epsilon=0.30)
    X_fgsm_m = fgsm_attack(model, Xa, ya, epsilon=0.50)
    X_fgsm_s = fgsm_attack(model, Xa, ya, epsilon=0.80)

    print("PGD attack...")
    X_pgd    = pgd_attack(model, Xa, ya, epsilon=0.50, alpha=0.05, n_steps=20)

    print("\nLabel flipping (poisoning)...")
    _, y_poison, _ = label_flipping_attack(X_train, y_train, poison_rate=0.15)
    model_p  = train_model(X_train, y_poison, verbose=False)
    res_p    = evaluate_model(model_p, X_test, y_test, "Poisoned Model", verbose=False)

    print(f"\n  Undefended ASR summary:")
    for name, Xadv in [("FGSM e=0.30", X_fgsm_w), ("FGSM e=0.50", X_fgsm_m),
                        ("FGSM e=0.80", X_fgsm_s), ("PGD  s=20",   X_pgd)]:
        asr = compute_asr(model, Xa, Xadv, ya)
        print(f"   {name}: ASR = {asr:.1%}")
    print(f"   Poisoned model accuracy: {res_p['accuracy']:.1%} "
          f"(baseline: {baseline['accuracy']:.1%})")

    # ── 5. Defense results ────────────────────────────────────
    banner("STEP 5: Defense Against Adversarial Attacks")
    defense_results = [
        fw.defend_against_adversarial(Xa, X_fgsm_w, ya, "FGSM (e=0.30)"),
        fw.defend_against_adversarial(Xa, X_fgsm_m, ya, "FGSM (e=0.50)"),
        fw.defend_against_adversarial(Xa, X_fgsm_s, ya, "FGSM (e=0.80)"),
        fw.defend_against_adversarial(Xa, X_pgd,    ya, "PGD (20 steps)"),
    ]

    # ── 6. Trust analysis ─────────────────────────────────────
    banner("STEP 6: Trust Scoring Analysis")
    src_ids    = [f"src_{i%10}" for i in range(len(Xa))]
    clean_anom = compute_anomaly_scores(model, Xa)
    adv_anom   = compute_anomaly_scores(model, X_pgd)
    tr_clean   = fw.trust_engine.compute_batch_trust(Xa,    src_ids, clean_anom)
    tr_adv     = fw.trust_engine.compute_batch_trust(X_pgd, src_ids, adv_anom)
    ts_clean   = np.array([r['trust_score'] for r in tr_clean])
    ts_adv     = np.array([r['trust_score'] for r in tr_adv])
    print(f"\n  Clean inputs   avg trust: {ts_clean.mean():.3f} | "
          f"blocked: {(ts_clean < fw.min_trust).mean():.1%}")
    print(f"  Adversarial    avg trust: {ts_adv.mean():.3f}   | "
          f"blocked: {(ts_adv < fw.min_trust).mean():.1%}")

    # ── 7. Metrics comparison ─────────────────────────────────
    # Red  = model on adversarial PGD inputs (no defense)
    # Blue = model on clean inputs through the trust filter
    pred_no_defense = model.predict(X_pgd)
    adv_metrics = {
        'accuracy':  accuracy_score(ya, pred_no_defense),
        'f1':        f1_score(ya, pred_no_defense, average='binary', zero_division=0),
        'precision': precision_score(ya, pred_no_defense, average='binary', zero_division=0),
        'recall':    recall_score(ya, pred_no_defense, average='binary', zero_division=0),
    }

    res_clean = fw.process_batch(Xa, ya, auto_adapt=False)
    tm_clean  = res_clean['predictions'] != -1
    if tm_clean.sum() > 0:
        pc = res_clean['predictions'][tm_clean]
        yc = ya[tm_clean]
        defended_metrics = {
            'accuracy':  accuracy_score(yc, pc),
            'f1':        f1_score(yc, pc, average='binary', zero_division=0),
            'precision': precision_score(yc, pc, average='binary', zero_division=0),
            'recall':    recall_score(yc, pc, average='binary', zero_division=0),
        }
    else:
        defended_metrics = adv_metrics

    # ── 8. Adaptive vs Static ─────────────────────────────────
    banner("STEP 7: Adaptive Learning vs Static Model")
    chunks  = simulate_concept_drift(X_test, y_test, n_chunks=5, drift_intensity=0.4)
    updater = AdaptiveIncrementalUpdater(n_features=X_train.shape[1])
    adapt_r = evaluate_adaptive_vs_static(model, updater, chunks)

    # ── 9. Charts ─────────────────────────────────────────────
    banner("STEP 8: Generating Charts")
    os.makedirs("results", exist_ok=True)

    plot_attack_success_rates(None, defense_results)
    plot_trust_distribution(ts_clean, ts_adv)
    plot_adaptive_vs_static(adapt_r)
    plot_metrics_comparison(adv_metrics, defended_metrics)
    sample_tr = tr_clean[:150] + tr_adv[:150]
    plot_trust_components(sample_tr)

    # ── 10. Summary ───────────────────────────────────────────
    banner("FINAL SUMMARY")
    s = fw.get_summary()
    print(f"  Total processed  : {s['total_processed']}")
    print(f"  Blocked          : {s['total_blocked']} ({s['block_rate']:.1%})")
    print(f"  Flagged (review) : {s['total_flagged']}")
    print(f"  Drift events     : {s['drift_events']}")
    print(f"  Model updates    : {s['total_updates']}")
    print(f"\n  Charts saved in results/:")
    for f in ["asr_comparison.png","trust_distribution.png",
              "adaptive_vs_static.png","metrics_comparison.png","trust_components.png"]:
        print(f"    results/{f}")

if __name__ == "__main__":
    main()