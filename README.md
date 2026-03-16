# 🏏 Cricket Match Win Predictor

An end-to-end deep learning system that predicts the probability of a cricket team winning, updated ball-by-ball in real time.

---

## Project Structure

```
cricket-win-predictor/
├── data/
│   ├── raw/            ← downloaded Cricsheet YAML archives
│   └── processed/      ← cleaned CSV (matches.csv)
├── notebooks/          ← exploratory notebooks
├── src/
│   ├── data_pipeline.py        ← download + parse Cricsheet YAMLs
│   ├── feature_engineering.py  ← feature creation + sequence generation
│   ├── model.py                ← LSTM / GRU / Transformer architectures
│   ├── train.py                ← training loop with early stopping
│   └── evaluate.py             ← metrics, plots, calibration curves
├── app/
│   └── streamlit_app.py        ← interactive dashboard
├── models/                     ← saved checkpoints + scaler
├── reports/                    ← evaluation plots
└── README.md
```

---

## Quick Start

### 1. Install dependencies

```bash
pip install torch pandas numpy scikit-learn pyyaml requests tqdm \
            streamlit plotly matplotlib joblib
```

### 2. Download and process data

```bash
python src/data_pipeline.py \
    --input   data/raw \
    --output  data/processed/matches.csv \
    --formats t20s ipl
```

This downloads the Cricsheet T20 and IPL YAML archives, parses every match, and saves a cleaned ball-level CSV.

### 3. Train the model

```bash
# LSTM (default, recommended)
python src/train.py \
    --data        data/processed/matches.csv \
    --arch        lstm \
    --epochs      50 \
    --seq_len     20 \
    --batch_size  512 \
    --hidden_dim  128 \
    --lr          1e-3 \
    --out         models/lstm_best.pt

# GRU variant
python src/train.py --arch gru --out models/gru_best.pt

# Transformer variant
python src/train.py --arch transformer --nhead 4 --out models/transformer_best.pt
```

Training auto-saves the best checkpoint (by validation ROC-AUC) and stops early if no improvement is seen for 10 epochs.

### 4. Evaluate

```bash
python src/evaluate.py \
    --checkpoint  models/lstm_best.pt \
    --data        data/processed/matches.csv \
    --output      reports/
```

Generates:
- `reports/evaluation_dashboard.png` — ROC, PR, calibration, confusion matrix
- `reports/sample_match_curves.png`  — live win-probability curves for sample matches
- `reports/metrics.csv`              — numerical summary

### 5. Launch the dashboard

```bash
streamlit run app/streamlit_app.py
```

Open `http://localhost:8501` in your browser.

---

## Features Engineered

| Feature | Description |
|---------|-------------|
| `score` | Cumulative runs at this ball |
| `wickets` | Wickets fallen |
| `balls_bowled` / `balls_remaining` | Innings progress |
| `wickets_remaining` | Wickets still in hand |
| `crr` | Current run rate (runs per over) |
| `rrr` | Required run rate (2nd innings only) |
| `runs_required` | Runs still needed (2nd innings) |
| `recent_6_balls` | Runs scored in the last 6 deliveries |
| `pressure_index` | RRR ÷ CRR — captures match pressure |
| `innings_phase` | 0 = powerplay, 1 = middle, 2 = death |
| `venue_enc` | Label-encoded ground |

---

## Model Architectures

### LSTM (`--arch lstm`)
Bidirectional 2-layer LSTM with attention-weighted pooling. Best overall accuracy due to long-range memory.

### GRU (`--arch gru`)
Stacked GRU — ~30% fewer parameters than LSTM, trains faster, nearly as accurate.

### Transformer (`--arch transformer`)
Multi-head self-attention encoder with positional encoding. Captures global patterns across the sequence.

---

## Training Setup

| Component | Choice |
|-----------|--------|
| Loss function | Binary Cross-Entropy with Logits |
| Optimizer | AdamW (weight_decay=1e-4) |
| LR scheduler | ReduceLROnPlateau (patience=5) |
| Train split | 70% (temporal — by match date) |
| Val split | 15% |
| Test split | 15% |
| Class balancing | WeightedRandomSampler |
| Gradient clipping | max_norm=1.0 |
| Early stopping | patience=10 epochs |

---

## Dataset

Data sourced from [Cricsheet](https://cricsheet.org/) — open, freely available ball-by-ball records for:
- International T20s
- IPL
- ODIs
- Test matches

**Target variable:** `1` = batting team wins the match, `0` = batting team loses.

---

## Optional: Weights & Biases Logging

```bash
pip install wandb
python src/train.py --wandb ...
```

---

## Learning Outcomes

- Deep learning for sequential / time-series data
- Real-world sports data parsing and feature engineering
- Attention mechanisms and Transformer encoders
- Model calibration and evaluation (ROC-AUC, Log Loss)
- Deploying ML models with Streamlit
