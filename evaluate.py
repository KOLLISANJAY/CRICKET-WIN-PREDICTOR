import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, log_loss, roc_curve, precision_recall_curve,
    average_precision_score, confusion_matrix, ConfusionMatrixDisplay,
)
from sklearn.calibration import calibration_curve
from torch.utils.data import DataLoader, TensorDataset

from feature_engineering import engineer_features, build_sequences, temporal_split, FEATURE_COLS
from model import build_model

# Inference helpers

@torch.no_grad()
def get_predictions(
    model: nn.Module,
    X:     np.ndarray,
    batch_size: int = 512,
    device: torch.device = torch.device("cpu"),) -> np.ndarray:
    model.eval()
    ds = TensorDataset(torch.from_numpy(X))
    dl = DataLoader(ds, batch_size=batch_size)
    probs = []
    for (Xb,) in dl:
        Xb = Xb.to(device)
        logits = model(Xb).squeeze(-1)
        probs.extend(torch.sigmoid(logits).cpu().numpy().reshape(-1).tolist())
    return np.array(probs)


def load_model(checkpoint_path: str, device: torch.device) -> tuple:
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model = build_model(
        ckpt["arch"],
        n_features=ckpt["n_features"],
        seq_len=ckpt["seq_len"],
        **ckpt["model_kwargs"],
    ).to(device)
    model.load_state_dict(ckpt["model_state"])

    val_auc = ckpt.get("val_auc", None)
    auc_str = f"{val_auc:.4f}" if isinstance(val_auc, float) else str(val_auc)
    print(f"[load] arch={ckpt['arch']}  val_auc={auc_str}")

    return model, ckpt


# Metric computation

def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> dict:
    y_pred = (y_prob >= 0.5).astype(int)
    return {
        "accuracy":      accuracy_score(y_true, y_pred),
        "precision":     precision_score(y_true, y_pred, zero_division=0),
        "recall":        recall_score(y_true, y_pred, zero_division=0),
        "f1":            f1_score(y_true, y_pred, zero_division=0),
        "roc_auc":       roc_auc_score(y_true, y_prob),
        "avg_precision": average_precision_score(y_true, y_prob),
        "log_loss":      log_loss(y_true, y_prob),
    }


def print_metrics(metrics: dict):
    print("\n" + "=" * 40)
    print("  Evaluation Metrics")
    print("=" * 40)
    for k, v in metrics.items():
        print(f"  {k:<20s}: {v:.4f}")
    print("=" * 40 + "\n")


# Plots

def plot_evaluation(
    y_true:  np.ndarray,
    y_prob:  np.ndarray,
    out_dir: Path,
):
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid")

    fig = plt.figure(figsize=(18, 12))
    gs  = gridspec.GridSpec(2, 3, figure=fig, hspace=0.4, wspace=0.35)

    # 1. ROC Curve
    ax1 = fig.add_subplot(gs[0, 0])
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    auc = roc_auc_score(y_true, y_prob)
    ax1.plot(fpr, tpr, color="#2563EB", lw=2, label=f"AUC = {auc:.4f}")
    ax1.plot([0, 1], [0, 1], "k--", lw=1)
    ax1.set_xlabel("False Positive Rate")
    ax1.set_ylabel("True Positive Rate")
    ax1.set_title("ROC Curve")
    ax1.legend()

    # 2. Precision-Recall Curve
    ax2 = fig.add_subplot(gs[0, 1])
    prec, rec, _ = precision_recall_curve(y_true, y_prob)
    ap = average_precision_score(y_true, y_prob)
    ax2.plot(rec, prec, color="#16A34A", lw=2, label=f"AP = {ap:.4f}")
    ax2.set_xlabel("Recall")
    ax2.set_ylabel("Precision")
    ax2.set_title("Precision-Recall Curve")
    ax2.legend()

    # 3. Calibration Curve
    ax3 = fig.add_subplot(gs[0, 2])
    frac_pos, mean_pred = calibration_curve(y_true, y_prob, n_bins=10)
    ax3.plot(mean_pred, frac_pos, "s-", color="#DC2626", label="Model")
    ax3.plot([0, 1], [0, 1], "k--", label="Perfect calibration")
    ax3.set_xlabel("Mean Predicted Probability")
    ax3.set_ylabel("Fraction of Positives")
    ax3.set_title("Calibration (Reliability) Diagram")
    ax3.legend()

    # 4. Probability Histogram
    ax4 = fig.add_subplot(gs[1, 0])
    ax4.hist(y_prob[y_true == 0], bins=40, alpha=0.6, color="#F59E0B", label="Loses")
    ax4.hist(y_prob[y_true == 1], bins=40, alpha=0.6, color="#2563EB", label="Wins")
    ax4.set_xlabel("Predicted Win Probability")
    ax4.set_ylabel("Count")
    ax4.set_title("Predicted Probability Distribution")
    ax4.legend()

    # 5. Confusion Matrix
    ax5 = fig.add_subplot(gs[1, 1])
    cm = confusion_matrix(y_true, (y_prob >= 0.5).astype(int))
    disp = ConfusionMatrixDisplay(cm, display_labels=["Loss", "Win"])
    disp.plot(ax=ax5, colorbar=False, cmap="Blues")
    ax5.set_title("Confusion Matrix")

    # 6. Metrics bar chart
    ax6 = fig.add_subplot(gs[1, 2])
    metrics  = compute_metrics(y_true, y_prob)
    bar_keys = ["accuracy", "precision", "recall", "f1", "roc_auc", "avg_precision"]
    vals     = [metrics[k] for k in bar_keys]
    bars     = ax6.barh(bar_keys, vals, color="#6366F1")
    for bar, v in zip(bars, vals):
        ax6.text(bar.get_width() + 0.005, bar.get_y() + bar.get_height() / 2,f"{v:.3f}", va="center", fontsize=9)
    ax6.set_xlim(0, 1.05)
    ax6.set_title("Key Metrics")

    plt.suptitle("Cricket Win Predictor — Model Evaluation",fontsize=15, fontweight="bold")
    fig_path = out_dir / "evaluation_dashboard.png"
    plt.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[saved] {fig_path}")


def plot_sample_match_curve(
    df_test:   pd.DataFrame,
    model:     nn.Module,
    device:    torch.device,
    out_dir:   Path,
    seq_len:   int = 20,
    n_matches: int = 3,
):
    """Plot rolling win-probability for a few sample matches (2nd innings)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    match_ids = df_test["match_id"].unique()[:n_matches]

    fig, axes = plt.subplots(1, n_matches, figsize=(6 * n_matches, 4), sharey=True)
    if n_matches == 1:
        axes = [axes]

    for ax, mid in zip(axes, match_ids):
        grp = df_test[(df_test["match_id"] == mid) & (df_test["innings"] == 2)]
        if len(grp) < 5:
            continue

        feat = torch.tensor(grp[FEATURE_COLS].values,
                            dtype=torch.float32).to(device)
        probs = []
        model.eval()
        with torch.no_grad():
            for i in range(len(feat)):
                start = max(0, i + 1 - seq_len)
                x = feat[start: i + 1].unsqueeze(0)    # (1, <=seq_len, F)

                if x.shape[1] < seq_len:
                    pad = torch.zeros(
                        1, seq_len - x.shape[1], x.shape[2],
                        dtype=torch.float32, device=device
                    )
                    x = torch.cat([pad, x], dim=1)      # (1, seq_len, F)

                p = torch.sigmoid(model(x).squeeze(-1)).item()
                probs.append(p)

        balls  = grp["balls_bowled"].values
        winner = grp["batting_team_won"].iloc[-1]
        ax.plot(balls, probs, lw=2, color="#2563EB")
        ax.axhline(0.5, color="grey", lw=1, ls="--")
        ax.fill_between(balls, probs, 0.5,
                        where=[p > 0.5 for p in probs],
                        alpha=0.15, color="green")
        ax.fill_between(balls, probs, 0.5,
                        where=[p <= 0.5 for p in probs],
                        alpha=0.15, color="red")
        ax.set_ylim(0, 1)
        ax.set_title(f"Match {mid}\n({'Win' if winner == 1 else 'Loss'})")
        ax.set_xlabel("Ball number")
        ax.set_ylabel("Win probability")

    plt.suptitle("Live Win Probability (2nd Innings)", fontweight="bold")
    plt.tight_layout()
    save_path = out_dir / "sample_match_curves.png"
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[saved] {save_path}")


# Main

def main(args: argparse.Namespace):
    device  = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.output)

    # Load data & features
    df = pd.read_csv(args.data, parse_dates=["date"])
    df, _ = engineer_features(
        df,
        total_balls=args.total_balls,
        scaler_path=args.checkpoint.replace(".pt", "_scaler.pkl"),
        fit_scaler=False,
    )
    _, _, test_df = temporal_split(df)

    model, ckpt = load_model(args.checkpoint, device)
    seq_len     = ckpt["seq_len"]

    X_test, y_test = build_sequences(test_df, seq_len=seq_len)
    y_prob  = get_predictions(model, X_test, device=device)

    metrics = compute_metrics(y_test, y_prob)
    print_metrics(metrics)
    plot_evaluation(y_test, y_prob, out_dir)
    plot_sample_match_curve(test_df, model, device, out_dir,seq_len=seq_len)

    # Save metrics CSV
    pd.DataFrame([metrics]).to_csv(out_dir / "metrics.csv", index=False)
    print(f"[done] Reports saved to {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint",  default="models/lstm_best.pt")
    parser.add_argument("--data",        default="data/processed/matches.csv")
    parser.add_argument("--output",      default="reports/")
    parser.add_argument("--total_balls", type=int, default=120)
    main(parser.parse_args())