"""
adversarial_attacks.py
----------------------
Adversarial attacks using numpy/sklearn (no PyTorch required).

1. FGSM  - numerical gradient approximation
2. PGD   - iterative FGSM
3. Label Flipping - data poisoning
"""

import numpy as np


# ---- Numerical Gradient FGSM ------------------------------------------------
def _numerical_loss_gradient(model, X, y, delta=1e-3):
    """
    Approximates d(Loss)/d(X) using finite differences.
    For each feature j: grad_j = (Loss(x + delta*e_j) - Loss(x)) / delta
    Returns sign of gradient (what FGSM uses).
    """
    n, d = X.shape
    grad_signs = np.zeros_like(X)

    # Baseline loss (cross-entropy) for each sample
    probs    = model.predict_proba(X)                    # (n, 2)
    y_int    = y.astype(int)
    eps_safe = 1e-9
    base_loss = -np.log(probs[np.arange(n), y_int] + eps_safe)  # (n,)

    for j in range(d):
        X_perturbed = X.copy()
        X_perturbed[:, j] += delta
        probs_p    = model.predict_proba(X_perturbed)
        loss_p     = -np.log(probs_p[np.arange(n), y_int] + eps_safe)
        grad_j     = (loss_p - base_loss) / delta
        grad_signs[:, j] = np.sign(grad_j)

    return grad_signs


def fgsm_attack(model, X, y, epsilon=0.1):
    """
    Fast Gradient Sign Method (FGSM).
    x_adv = x + epsilon * sign(gradient of loss w.r.t. x)
    """
    print(f"   Running FGSM (epsilon={epsilon})...")
    grad_sign = _numerical_loss_gradient(model, X, y)
    X_adv = X + epsilon * grad_sign
    return X_adv


def pgd_attack(model, X, y, epsilon=0.1, alpha=0.02, n_steps=20):
    """
    Projected Gradient Descent (PGD) - iterative FGSM.
    Stronger than FGSM because it takes many small steps.
    """
    print(f"   Running PGD ({n_steps} steps, epsilon={epsilon})...")
    X_adv = X.copy() + np.random.uniform(-epsilon, epsilon, X.shape)

    for step in range(n_steps):
        grad_sign = _numerical_loss_gradient(model, X_adv, y)
        X_adv    = X_adv + alpha * grad_sign
        # Project back: clamp perturbation within epsilon ball
        delta = np.clip(X_adv - X, -epsilon, epsilon)
        X_adv = X + delta

    return X_adv


def label_flipping_attack(X_train, y_train, poison_rate=0.15, target_class=1):
    """
    Label Flipping (Data Poisoning).
    Randomly flips labels of a fraction of training samples.
    """
    y_poisoned  = y_train.copy()
    target_idx  = np.where(y_train == target_class)[0]
    n_poison    = int(len(target_idx) * poison_rate)
    poison_idx  = np.random.choice(target_idx, size=n_poison, replace=False)
    y_poisoned[poison_idx] = 1 - y_poisoned[poison_idx]

    print(f"Label Flipping: corrupted {n_poison} samples "
          f"({poison_rate:.0%} of class {target_class})")
    return X_train.copy(), y_poisoned, poison_idx


def compute_asr(model, X_clean, X_adv, y_true):
    """
    Attack Success Rate: fraction of adversarial examples that fool the model,
    among samples that were originally classified correctly.
    """
    pred_clean = model.predict(X_clean)
    pred_adv   = model.predict(X_adv)
    y_int      = y_true.astype(int)

    correctly_classified = (pred_clean == y_int)
    fooled = (pred_adv != y_int) & correctly_classified

    if correctly_classified.sum() == 0:
        return 0.0
    return float(fooled.sum() / correctly_classified.sum())
