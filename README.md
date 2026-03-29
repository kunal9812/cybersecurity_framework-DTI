# 🛡️ Adaptive Trust-Aware Cybersecurity Defense Framework

Implementation of the framework from:
**"Enhancing Cybersecurity Resilience Against Adversarial Machine Learning Attacks"**

---

## 📁 Project Structure

```
framework/
├── main.py                    ← Run this to see the full demo
├── visualize.py               ← Chart generation
├── requirements.txt           ← Python packages needed
├── data/                      ← Put NSL-KDD files here (optional)
├── results/                   ← Charts are saved here (auto-created)
└── src/
    ├── data_loader.py         ← Loads NSL-KDD or generates synthetic data
    ├── baseline_model.py      ← Neural network (PyTorch)
    ├── adversarial_attacks.py ← FGSM, PGD, Label Flipping
    ├── trust_scoring.py       ← Trust score engine (the formula from paper)
    ├── adaptive_learning.py   ← Incremental learning + drift detection
    └── defense_framework.py   ← Full pipeline combining everything
```

---

## ⚡ Quick Setup (Step by Step)

### Step 1: Install Python
Make sure you have Python 3.9 or newer.
```bash
python --version
```

### Step 2: Create a virtual environment (recommended)
```bash
python -m venv venv

# On Windows:
venv\Scripts\activate

# On Mac/Linux:
source venv/bin/activate
```

### Step 3: Install required packages
```bash
pip install -r requirements.txt
```

### Step 4: Run the demo
```bash
python main.py
```

That's it! The demo uses synthetic data by default, so no dataset download needed.

---

## 📊 Using the Real NSL-KDD Dataset (Optional but Recommended)

The real dataset gives more realistic results. To use it:

1. Download `KDDTrain+.txt` and `KDDTest+.txt` from:
   https://www.unb.ca/cic/datasets/nsl.html

2. Place them in the `data/` folder

3. In `main.py`, change the data loading section:
```python
X_train, X_test, y_train, y_test, scaler = load_nsl_kdd(
    train_path="data/KDDTrain+.txt",
    test_path="data/KDDTest+.txt"
)
```

---

## 🧠 What Each Component Does

### 1. `data_loader.py` — Data Preprocessing
Loads and scales the dataset. If no real dataset is found, generates
synthetic data that mimics NSL-KDD's statistical properties.

### 2. `baseline_model.py` — Neural Network
A 3-layer feedforward network:
```
Input(41) → 128 → 64 → 32 → Output(2)
```
Trained with Adam optimizer. Used as the core threat detector.

### 3. `adversarial_attacks.py` — Attack Simulation
Three attack types from the paper:

| Attack | Type | Phase |
|--------|------|-------|
| FGSM | Evasion | Inference |
| PGD | Evasion (stronger) | Inference |
| Label Flipping | Poisoning | Training |

### 4. `trust_scoring.py` — Trust Engine
Implements the paper's core formula:
```
Te(t) = α·Be(t) + β·Re(t) + γ·Ie(t)
```
Where:
- **Be(t)** = Behavioral trust (how anomalous is this input?)
- **Re(t)** = Reputation trust (has this source been reliable?)
- **Ie(t)** = Integrity trust (does this data match expected distribution?)

Decision thresholds:
| Trust Score | Action |
|---|---|
| T < 0.3 | Block |
| 0.3 ≤ T < 0.6 | Flag for human review |
| T ≥ 0.6 | Allow |

### 5. `adaptive_learning.py` — Incremental Learning
- **Experience Buffer**: Stores recent validated samples (avoids forgetting)
- **Drift Detector**: Monitors accuracy over a sliding window
- **Incremental Updater**: Fine-tunes the model when drift is detected

### 6. `defense_framework.py` — Full Pipeline
```
Incoming data
     ↓
Anomaly scoring (model confidence)
     ↓
Trust evaluation (Be + Re + Ie)
     ↓
Trust filter (block/review/allow)
     ↓
Model classification
     ↓
Drift monitoring → Incremental update if needed
     ↓
Output + metrics
```

---

## 📈 Expected Output

After running `main.py` you'll see results like:

```
Undefended Attack Success Rates:
  FGSM (ε=0.05) : 35%
  FGSM (ε=0.10) : 52%
  PGD  (40 steps): 71%

With Defense:
  FGSM (ε=0.05) → ASR: 12%  (↓23%)
  PGD  (40 steps) → ASR: 24% (↓47%)
```

And 5 charts in `results/`:
- `asr_comparison.png` — attack success rates before/after defense
- `trust_distribution.png` — how trust scores separate clean vs adversarial
- `adaptive_vs_static.png` — why adaptability matters under drift
- `metrics_comparison.png` — accuracy/F1/precision/recall comparison
- `trust_components.png` — breakdown of behavioral/reputation/integrity trust

---

## 🔧 Tweaking Parameters

Key parameters to experiment with in `main.py`:

```python
# Trust weights (must sum to 1.0)
trust_alpha = 0.40   # How much behavioral trust matters
trust_beta  = 0.35   # How much reputation matters
trust_gamma = 0.25   # How much data integrity matters

# Attack strength
epsilon = 0.10       # FGSM perturbation size (larger = stronger attack)
n_steps = 40         # PGD iterations (more = stronger attack)

# Poisoning
poison_rate = 0.15   # 15% of training data corrupted
```

---

## 📚 Key Paper References Implemented
- Trust formula (Eq. 1): `trust_scoring.py → TrustScoringEngine`
- Table II (trust thresholds): `trust_scoring.py → _trust_to_decision()`
- Fig. 1 (adaptive cycle): `adaptive_learning.py → AdaptiveNeuralUpdater`
- Fig. 2 (architecture): `defense_framework.py → AdaptiveTrustAwareFramework`
- Fig. 3 (trust components): `trust_scoring.py → compute_trust_score()`
