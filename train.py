import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler
from sklearn.metrics import roc_auc_score

import pandas as pd

# local imports
from feature_engineering import engineer_features, build_sequences, temporal_split
from model import build_model

# optional W&B
try:
    import wandb
    WANDB_OK = True
except ImportError:
    WANDB_OK = False


# Dataset helpers

def make_loader(
    X: np.ndarray,
    y: np.ndarray,
    batch_size: int,
    shuffle: bool = True,
    balance: bool = False,
) -> DataLoader:
    Xt = torch.from_numpy(X)
    yt = torch.from_numpy(y)
    ds = TensorDataset(Xt, yt)

    sampler = None
    if balance and shuffle:
        n_pos = max(y.sum(), 1)
        n_neg = max(len(y) - y.sum(), 1)
        weights = np.where(y == 1, len(y) / (2 * n_pos), len(y) / (2 * n_neg))
        sampler = WeightedRandomSampler(
            torch.DoubleTensor(weights), num_samples=len(y), replacement=True)
        shuffle = False

    pin = torch.cuda.is_available()
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, sampler=sampler,num_workers=0, pin_memory=pin)


# Training loop
def train_one_epoch(
    model:     nn.Module,
    loader:    DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device:    torch.device,
) -> float:
    model.train()
    total_loss = 0.0
    for Xb, yb in loader:
        Xb, yb = Xb.to(device), yb.to(device)
        optimizer.zero_grad()
        logits = model(Xb).squeeze(-1)
        loss = criterion(logits, yb)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        total_loss += loss.item() * len(yb)
    return total_loss / len(loader.dataset)


@torch.no_grad()
def evaluate(
    model:     nn.Module,
    loader:    DataLoader,
    criterion: nn.Module,
    device:    torch.device,
) -> dict:
    model.eval()
    total_loss = 0.0
    all_probs, all_labels = [], []

    for Xb, yb in loader:
        Xb, yb = Xb.to(device), yb.to(device)
        logits = model(Xb).squeeze(-1)
        loss = criterion(logits, yb)
        total_loss += loss.item() * len(yb)
        probs = torch.sigmoid(logits).cpu().numpy()
        all_probs.extend(probs.tolist())
        all_labels.extend(yb.cpu().numpy().tolist())

    avg_loss = total_loss / len(loader.dataset)
    auc = roc_auc_score(all_labels, all_probs)
    preds = (np.array(all_probs) >= 0.5).astype(int)
    acc = (preds == np.array(all_labels)).mean()

    return {"loss": avg_loss, "auc": auc, "accuracy": acc}

# Main training function

def train(args: argparse.Namespace):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[device] {device}")

    #Load and engineer features
    print("[data] Loading CSV …")
    df = pd.read_csv(args.data, parse_dates=["date"])

    print("Columns in dataset:", df.columns)

    # Fix missing match_id column
    if "match_id" not in df.columns:
        if "id" in df.columns:
            df.rename(columns={"id": "match_id"}, inplace=True)
        else:
            df["match_id"] = df.index

    df, scaler = engineer_features(
        df,
        total_balls=args.total_balls,
        scaler_path=args.out.replace(".pt", "_scaler.pkl"),
        fit_scaler=True,
        )
    # FIX: restore match_id if removed
    if "match_id" not in df.columns:
        df["match_id"] = df.groupby(["date", "batting_team"]).ngroup()

    train_df, val_df, test_df = temporal_split(df)

    print("[data] Building sequences …")
    X_train, y_train = build_sequences(train_df, seq_len=args.seq_len)
    X_val,   y_val   = build_sequences(val_df,   seq_len=args.seq_len)
    X_test,  y_test  = build_sequences(test_df,  seq_len=args.seq_len)

    n_features = X_train.shape[2]
    print(f"[data] n_features={n_features}, seq_len={args.seq_len}")

    train_loader = make_loader(X_train, y_train, args.batch_size, shuffle=True, balance=True)
    val_loader   = make_loader(X_val,   y_val,   args.batch_size, shuffle=False)
    test_loader  = make_loader(X_test,  y_test,  args.batch_size, shuffle=False)

    # -- Build model --------------------------------------------------------
    model_kwargs = {"hidden_dim": args.hidden_dim, "num_layers": args.num_layers,
                    "dropout": args.dropout}
    if args.arch == "transformer":
        model_kwargs = {"d_model": args.hidden_dim, "nhead": args.nhead,
                        "num_layers": args.num_layers, "dim_ff": args.hidden_dim * 2,
                        "dropout": args.dropout}

    model = build_model(args.arch, n_features=n_features, seq_len=args.seq_len,
                        **model_kwargs).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"[model] {args.arch}  params={total_params:,}")

    # -- Optimizer & scheduler ---------------------------------------------
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=5
    )
    criterion = nn.BCEWithLogitsLoss()

    #W&B
    if WANDB_OK and args.wandb:
        wandb.init(project="cricket-win-predictor", config=vars(args))

    #Training loop
    best_auc   = 0.0
    patience_c = 0
    out_path   = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    prev_lr = args.lr

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss  = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_metrics = evaluate(model, val_loader, criterion, device)

        scheduler.step(val_metrics["auc"])
        elapsed = time.time() - t0

        # Log LR reduction manually (replaces verbose=True)
        curr_lr = optimizer.param_groups[0]["lr"]
        lr_msg  = f"  ↓ LR reduced to {curr_lr:.2e}" if curr_lr < prev_lr else ""
        prev_lr = curr_lr

        print(
            f"Epoch {epoch:03d}/{args.epochs}  "
            f"train_loss={train_loss:.4f}  "
            f"val_loss={val_metrics['loss']:.4f}  "
            f"val_auc={val_metrics['auc']:.4f}  "
            f"val_acc={val_metrics['accuracy']:.4f}  "
            f"({elapsed:.1f}s){lr_msg}"
        )

        if WANDB_OK and args.wandb:
            wandb.log({
                "epoch": epoch,
                "train_loss": train_loss,
                "lr": curr_lr,
                **{f"val_{k}": v for k, v in val_metrics.items()}
            })

        if val_metrics["auc"] > best_auc:
            best_auc   = val_metrics["auc"]
            patience_c = 0
            torch.save(
                {"epoch": epoch, "model_state": model.state_dict(),
                 "val_auc": best_auc, "arch": args.arch,
                 "n_features": n_features, "seq_len": args.seq_len,
                 "model_kwargs": model_kwargs},
                out_path,
            )
            print(f"  ✓ Saved best model  (val_auc={best_auc:.4f})")
        else:
            patience_c += 1
            if patience_c >= args.patience:
                print(f"[early stop] No improvement for {args.patience} epochs.")
                break

    # -- Final test evaluation ---------------------------------------------
    print("\n[test] Loading best checkpoint …")
    ckpt = torch.load(out_path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state"])
    test_metrics = evaluate(model, test_loader, criterion, device)
    print(
        f"Test  →  loss={test_metrics['loss']:.4f}  "
        f"auc={test_metrics['auc']:.4f}  "
        f"acc={test_metrics['accuracy']:.4f}"
    )
    if WANDB_OK and args.wandb:
        wandb.log({f"test_{k}": v for k, v in test_metrics.items()})
        wandb.finish()

    return model, test_metrics

# CLI

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train cricket win predictor")
    # data
    parser.add_argument("--data",        default="data/processed/matches.csv")
    parser.add_argument("--total_balls", type=int, default=120, help="Balls per innings (120=T20)")
    parser.add_argument("--seq_len",     type=int, default=20)
    # model
    parser.add_argument("--arch",        default="lstm", choices=["lstm", "gru", "transformer"])
    parser.add_argument("--hidden_dim",  type=int, default=128)
    parser.add_argument("--num_layers",  type=int, default=2)
    parser.add_argument("--nhead",       type=int, default=4, help="Transformer only")
    parser.add_argument("--dropout",     type=float, default=0.3)
    # training
    parser.add_argument("--epochs",      type=int, default=50)
    parser.add_argument("--batch_size",  type=int, default=512)
    parser.add_argument("--lr",          type=float, default=1e-3)
    parser.add_argument("--patience",    type=int, default=10, help="Early stopping patience")
    # output
    parser.add_argument("--out",         default="models/lstm_best.pt")
    parser.add_argument("--wandb",       action="store_true", help="Enable W&B logging")

    args = parser.parse_args()
    train(args)