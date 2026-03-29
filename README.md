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
├── data/                      ← NSL-KDD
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

