"""Train the BiLSTM on the IDR dataset.

Training config:
  - Optimizer: Adam, lr=1e-3
  - Loss:      BCEWithLogitsLoss with pos_weight = neg_train / pos_train
               (compensates for the ~10.5% / ~89.5% class imbalance — Decision #11)
  - Batch:     16 proteins, padded to longest in batch with a boolean mask
  - Epochs:    up to 30 with early stopping on val loss (patience 5)
  - Gradient clipping: 1.0 (LSTMs can have exploding gradients)
  - Device:    MPS if available

Per-epoch metrics on the val set:
  loss, accuracy, precision/recall/F1 (disorder class), MCC, ROC-AUC, PR-AUC

Outputs:
  models/bilstm_best.pt              best-by-val-loss checkpoint
  results/training_history.json      per-epoch metrics (for thesis)
  results/figures/training_curves.png   loss + F1 + MCC over epochs
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    average_precision_score,
    matthews_corrcoef,
    precision_recall_fscore_support,
    roc_auc_score,
)
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.dataset import IDRDataset, collate_pad, load_features
from src.model import BiLSTMTagger
from src.utils import PROJECT_ROOT, get_device, set_seed, setup_logging

FEATURES_PT = PROJECT_ROOT / "data" / "features.pt"
SPLITS_JSON = PROJECT_ROOT / "data" / "splits.json"
CKPT_PATH = PROJECT_ROOT / "models" / "bilstm_best.pt"
HISTORY_JSON = PROJECT_ROOT / "results" / "training_history.json"
CURVES_PNG = PROJECT_ROOT / "results" / "figures" / "training_curves.png"

# Hyperparameters
BATCH_SIZE = 16
LR = 1e-3
MAX_EPOCHS = 30
PATIENCE = 5
GRAD_CLIP = 1.0
HIDDEN_DIM = 128
NUM_LAYERS = 2
DROPOUT = 0.3


def masked_bce(loss_fn, logits, y, mask) -> torch.Tensor:
    """BCE loss averaged over real (non-padding) residues only."""
    raw = loss_fn(logits, y)                         # [B, L]
    m = mask.to(raw.dtype)
    return (raw * m).sum() / m.sum().clamp_min(1.0)


@torch.no_grad()
def evaluate(model, loader, loss_fn, device) -> dict:
    """Run model on a loader, return loss and a bag of classification metrics."""
    model.eval()
    losses, weights = [], []
    all_probs, all_labels = [], []

    for _, X, y, mask in loader:
        X, y, mask = X.to(device), y.to(device), mask.to(device)
        logits = model(X)
        loss = masked_bce(loss_fn, logits, y, mask)
        n = int(mask.sum())
        losses.append(loss.item() * n)
        weights.append(n)

        probs = torch.sigmoid(logits)[mask].cpu().numpy()
        labels = y[mask].cpu().numpy().astype(np.int64)
        all_probs.append(probs)
        all_labels.append(labels)

    probs = np.concatenate(all_probs)
    labels = np.concatenate(all_labels)
    preds = (probs >= 0.5).astype(np.int64)

    avg_loss = sum(losses) / max(sum(weights), 1)
    accuracy = float((preds == labels).mean())
    p, r, f1, _ = precision_recall_fscore_support(
        labels, preds, average="binary", zero_division=0
    )
    mcc = float(matthews_corrcoef(labels, preds)) if labels.sum() and (1 - labels).sum() else 0.0
    if labels.sum() > 0 and (1 - labels).sum() > 0:
        roc_auc = float(roc_auc_score(labels, probs))
        pr_auc = float(average_precision_score(labels, probs))
    else:
        roc_auc = float("nan")
        pr_auc = float("nan")

    return {
        "loss": avg_loss,
        "accuracy": accuracy,
        "precision": float(p),
        "recall": float(r),
        "f1": float(f1),
        "mcc": mcc,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
    }


def plot_curves(history: list[dict], out: Path) -> None:
    epochs = [h["epoch"] for h in history]
    train_loss = [h["train_loss"] for h in history]
    val_loss = [h["val_loss"] for h in history]
    val_f1 = [h["val_f1"] for h in history]
    val_mcc = [h["val_mcc"] for h in history]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))

    ax1.plot(epochs, train_loss, label="train", marker="o", lw=1.5)
    ax1.plot(epochs, val_loss, label="val", marker="s", lw=1.5)
    ax1.set_xlabel("epoch"); ax1.set_ylabel("BCE loss")
    ax1.set_title("Training & validation loss")
    ax1.grid(True, alpha=0.3); ax1.legend()

    ax2.plot(epochs, val_f1, label="val F1", marker="o", lw=1.5)
    ax2.plot(epochs, val_mcc, label="val MCC", marker="s", lw=1.5)
    ax2.set_xlabel("epoch"); ax2.set_ylabel("score")
    ax2.set_title("Validation F1 and MCC (disorder class)")
    ax2.grid(True, alpha=0.3); ax2.legend()

    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130)
    plt.close(fig)


def main() -> None:
    set_seed()
    log = setup_logging("train_bilstm", log_file="05_train_bilstm.log")

    device = get_device()
    log.info("Device: %s", device)

    features = load_features(FEATURES_PT)
    splits = json.load(open(SPLITS_JSON))

    train_ds = IDRDataset(features, splits["train"])
    val_ds = IDRDataset(features, splits["val"])
    log.info("Train proteins: %d, val proteins: %d", len(train_ds), len(val_ds))

    train_loader = DataLoader(
        train_ds, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_pad
    )
    val_loader = DataLoader(
        val_ds, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_pad
    )


    train_labels = torch.cat([features[u]["y"].to(torch.float32) for u in splits["train"]])
    n_pos = float(train_labels.sum())
    n_neg = float((1 - train_labels).sum())
    pos_weight = torch.tensor(n_neg / n_pos, device=device)
    log.info("Train residues: pos=%d neg=%d -> pos_weight=%.3f",
             int(n_pos), int(n_neg), pos_weight.item())

    model = BiLSTMTagger(
        input_dim=25, hidden_dim=HIDDEN_DIM, num_layers=NUM_LAYERS, dropout=DROPOUT
    ).to(device)
    log.info("Model parameters: %d", model.num_parameters())

    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    loss_fn_train = nn.BCEWithLogitsLoss(pos_weight=pos_weight, reduction="none")

    loss_fn_eval = nn.BCEWithLogitsLoss(pos_weight=pos_weight, reduction="none")

    history: list[dict] = []
    best_val_loss = float("inf")
    epochs_since_improvement = 0
    best_epoch = -1

    for epoch in range(1, MAX_EPOCHS + 1):
        # ---- train ----
        model.train()
        t_losses, t_weights = [], []
        for _, X, y, mask in train_loader:
            X, y, mask = X.to(device), y.to(device), mask.to(device)
            logits = model(X)
            loss = masked_bce(loss_fn_train, logits, y, mask)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optimizer.step()

            n = int(mask.sum())
            t_losses.append(loss.item() * n)
            t_weights.append(n)

        train_loss = sum(t_losses) / max(sum(t_weights), 1)

        # ---- eval ----
        val = evaluate(model, val_loader, loss_fn_eval, device)
        improved = val["loss"] < best_val_loss

        log.info(
            "ep %2d  train=%.4f  val=%.4f  acc=%.3f  P=%.3f R=%.3f F1=%.3f  MCC=%.3f  ROC=%.3f PR=%.3f%s",
            epoch, train_loss, val["loss"], val["accuracy"],
            val["precision"], val["recall"], val["f1"],
            val["mcc"], val["roc_auc"], val["pr_auc"],
            "  *best" if improved else "",
        )

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val["loss"],
            "val_accuracy": val["accuracy"],
            "val_precision": val["precision"],
            "val_recall": val["recall"],
            "val_f1": val["f1"],
            "val_mcc": val["mcc"],
            "val_roc_auc": val["roc_auc"],
            "val_pr_auc": val["pr_auc"],
        })

        if improved:
            best_val_loss = val["loss"]
            best_epoch = epoch
            epochs_since_improvement = 0
            CKPT_PATH.parent.mkdir(parents=True, exist_ok=True)
            torch.save({
                "model_state": model.state_dict(),
                "epoch": epoch,
                "val_metrics": val,
                "config": {
                    "input_dim": 25,
                    "hidden_dim": HIDDEN_DIM,
                    "num_layers": NUM_LAYERS,
                    "dropout": DROPOUT,
                    "pos_weight": pos_weight.item(),
                },
            }, CKPT_PATH)
        else:
            epochs_since_improvement += 1
            if epochs_since_improvement >= PATIENCE:
                log.info("Early stopping (no val improvement for %d epochs).", PATIENCE)
                break

    # ---- save history + plot ----
    HISTORY_JSON.parent.mkdir(parents=True, exist_ok=True)
    with HISTORY_JSON.open("w") as f:
        json.dump({
            "history": history,
            "best_epoch": best_epoch,
            "best_val_loss": best_val_loss,
            "config": {
                "batch_size": BATCH_SIZE, "lr": LR,
                "max_epochs": MAX_EPOCHS, "patience": PATIENCE,
                "grad_clip": GRAD_CLIP, "hidden_dim": HIDDEN_DIM,
                "num_layers": NUM_LAYERS, "dropout": DROPOUT,
                "pos_weight": pos_weight.item(),
            },
        }, f, indent=2)
    log.info("Wrote %s", HISTORY_JSON)

    plot_curves(history, CURVES_PNG)
    log.info("Wrote %s", CURVES_PNG)

    log.info("=" * 60)
    log.info("TRAINING COMPLETE — best epoch %d, best val loss %.4f", best_epoch, best_val_loss)
    log.info("Checkpoint saved to %s", CKPT_PATH)
    log.info("=" * 60)


if __name__ == "__main__":
    main()
