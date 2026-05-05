"""Final evaluation of the BiLSTM on the held-out test set.

Loads `models/bilstm_best.pt`,
runs it on the 30 test proteins the model has NEVER seen, and reports the
unbiased headline numbers your thesis Chapter 5 will quote.

Compared against three baselines :
  1. "Always predict ordered"     — majority-class baseline
  2. "Always predict disordered"  — minority-class baseline
  3. Logistic regression on the same 25 features — a simple non-recurrent
     model. If the BiLSTM beats LogReg, the recurrent / bidirectional context
     is doing real work; if it doesn't, the features alone are doing the job.

Outputs:
  results/test_metrics.json                  every number, every baseline
  results/figures/confusion_matrix.png       BiLSTM confusion matrix on test
  results/figures/roc_curve.png              BiLSTM vs LogReg ROC
  results/figures/pr_curve.png               BiLSTM vs LogReg PR
  results/figures/example_proteins/*.png     3 test proteins with predicted vs
                                             actual disorder tracks
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_recall_curve,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.dataset import load_features
from src.model import BiLSTMTagger
from src.utils import PROJECT_ROOT, get_device, set_seed, setup_logging

CKPT_PATH = PROJECT_ROOT / "models" / "bilstm_best.pt"
FEATURES_PT = PROJECT_ROOT / "data" / "features.pt"
SPLITS_JSON = PROJECT_ROOT / "data" / "splits.json"
DATASET_CSV = PROJECT_ROOT / "data" / "processed" / "labeled_dataset.csv"
TEST_METRICS = PROJECT_ROOT / "results" / "test_metrics.json"
FIG_DIR = PROJECT_ROOT / "results" / "figures"
EXAMPLES_DIR = FIG_DIR / "example_proteins"


def classification_block(y_true: np.ndarray, probs: np.ndarray, threshold: float = 0.5) -> dict:
    """Bag of standard binary-classification metrics for the disorder class."""
    preds = (probs >= threshold).astype(np.int64)
    p, r, f1, _ = precision_recall_fscore_support(y_true, preds, average="binary", zero_division=0)
    has_both = (y_true.sum() > 0) and ((1 - y_true).sum() > 0)
    return {
        "threshold": threshold,
        "accuracy": float((preds == y_true).mean()),
        "precision": float(p),
        "recall": float(r),
        "f1": float(f1),
        "mcc": float(matthews_corrcoef(y_true, preds)) if has_both else 0.0,
        "roc_auc": float(roc_auc_score(y_true, probs)) if has_both else float("nan"),
        "pr_auc": float(average_precision_score(y_true, probs)) if has_both else float("nan"),
    }


def per_protein_f1(per_protein: dict[str, tuple[np.ndarray, np.ndarray]], threshold: float = 0.5) -> dict:
    """Mean F1 across proteins (each protein scored independently)."""
    f1s = []
    for uid, (y, probs) in per_protein.items():
        if y.sum() == 0 and (1 - y).sum() == 0:
            continue
        preds = (probs >= threshold).astype(np.int64)
        f1s.append(f1_score(y, preds, zero_division=0))
    return {
        "n_proteins": len(f1s),
        "f1_mean": float(np.mean(f1s)) if f1s else 0.0,
        "f1_median": float(np.median(f1s)) if f1s else 0.0,
        "f1_min": float(np.min(f1s)) if f1s else 0.0,
        "f1_max": float(np.max(f1s)) if f1s else 0.0,
    }

def plot_confusion(y_true, preds, out: Path) -> None:
    cm = confusion_matrix(y_true, preds)
    fig, ax = plt.subplots(figsize=(4.5, 4))
    im = ax.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, f"{v:,}", ha="center", va="center",
                color="white" if v > cm.max() / 2 else "black", fontsize=11)
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(["pred ordered", "pred disordered"])
    ax.set_yticklabels(["true ordered", "true disordered"])
    ax.set_title("BiLSTM confusion matrix (test set, threshold=0.5)")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout(); fig.savefig(out, dpi=130); plt.close(fig)


def plot_roc(curves: dict, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    for name, (y, probs, auc) in curves.items():
        fpr, tpr, _ = roc_curve(y, probs)
        ax.plot(fpr, tpr, lw=1.8, label=f"{name} (AUC={auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5, label="random")
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.set_title("ROC — test set"); ax.grid(True, alpha=0.3); ax.legend(loc="lower right")
    fig.tight_layout(); fig.savefig(out, dpi=130); plt.close(fig)


def plot_pr(curves: dict, baseline_rate: float, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    for name, (y, probs, auc) in curves.items():
        p, r, _ = precision_recall_curve(y, probs)
        ax.plot(r, p, lw=1.8, label=f"{name} (AP={auc:.3f})")
    ax.axhline(baseline_rate, color="k", linestyle="--", lw=1, alpha=0.5,
               label=f"random (={baseline_rate:.3f})")
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall — test set")
    ax.grid(True, alpha=0.3); ax.legend(loc="upper right")
    fig.tight_layout(); fig.savefig(out, dpi=130); plt.close(fig)


def plot_example(uid: str, name: str, sequence: str,
                 y_true: np.ndarray, probs: np.ndarray, out: Path) -> None:
    """Side-by-side disorder tracks: predicted probability, predicted binary, true."""
    L = len(y_true)
    fig, ax = plt.subplots(figsize=(11, 3.2))
    ax.fill_between(range(L), 0, probs, alpha=0.4, label="predicted probability", color="C0")
    ax.plot(range(L), probs, color="C0", lw=0.8)
    ax.axhline(0.5, color="gray", linestyle="--", lw=0.8, alpha=0.5)

    ax.fill_between(range(L), -0.08, 0, where=(y_true == 1), color="C3",
                    alpha=0.6, label="true disordered")

    ax.set_xlim(0, L)
    ax.set_ylim(-0.1, 1.05)
    ax.set_xlabel("residue index (0-based)")
    ax.set_ylabel("disorder probability")
    pct = 100.0 * y_true.mean()
    ax.set_title(f"{uid} — {name}  (length {L}, {pct:.1f}% true disordered)")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout(); fig.savefig(out, dpi=130); plt.close(fig)

def main() -> None:
    set_seed()
    log = setup_logging("evaluate", log_file="06_evaluate.log")
    device = get_device()
    log.info("Device: %s", device)

    features = load_features(FEATURES_PT)
    splits = json.load(open(SPLITS_JSON))
    df = pd.read_csv(DATASET_CSV).set_index("uniprot_id")

    train_ids = splits["train"]
    test_ids = splits["test"]

    #  Load BiLSTM checkpoint
    ckpt = torch.load(CKPT_PATH, weights_only=False, map_location=device)
    log.info("Loaded checkpoint: epoch %d, val_loss %.4f",
             ckpt["epoch"], ckpt["val_metrics"]["loss"])
    cfg = ckpt["config"]
    model = BiLSTMTagger(
        input_dim=cfg["input_dim"], hidden_dim=cfg["hidden_dim"],
        num_layers=cfg["num_layers"], dropout=cfg["dropout"],
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    # BiLSTM predictions on TEST
    per_protein_bilstm: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    with torch.no_grad():
        for uid in test_ids:
            X = features[uid]["X"].unsqueeze(0).to(device) 
            y = features[uid]["y"].numpy().astype(np.int64)
            logits = model(X).squeeze(0)                   
            probs = torch.sigmoid(logits).cpu().numpy()
            per_protein_bilstm[uid] = (y, probs)

    y_test = np.concatenate([per_protein_bilstm[u][0] for u in test_ids])
    bilstm_probs = np.concatenate([per_protein_bilstm[u][1] for u in test_ids])
    log.info("Test residues: %d (%.2f%% disordered)",
             len(y_test), 100.0 * y_test.mean())

    bilstm_metrics = classification_block(y_test, bilstm_probs)
    bilstm_per_protein = per_protein_f1(per_protein_bilstm)
    log.info("BiLSTM test: F1=%.3f MCC=%.3f ROC-AUC=%.3f PR-AUC=%.3f",
             bilstm_metrics["f1"], bilstm_metrics["mcc"],
             bilstm_metrics["roc_auc"], bilstm_metrics["pr_auc"])

    always_ordered = classification_block(y_test, np.zeros_like(y_test, dtype=np.float64))
    always_disordered = classification_block(y_test, np.ones_like(y_test, dtype=np.float64))

    # Logistic regression baseline (same 25 features)
    log.info("Training logistic regression baseline ...")
    X_train_lr = np.concatenate([features[u]["X"].numpy() for u in train_ids])
    y_train_lr = np.concatenate([features[u]["y"].numpy() for u in train_ids]).astype(np.int64)
    X_test_lr = np.concatenate([features[u]["X"].numpy() for u in test_ids])

    lr = LogisticRegression(
        max_iter=500, class_weight="balanced", solver="liblinear", random_state=42
    )
    lr.fit(X_train_lr, y_train_lr)

    lr_probs = lr.predict_proba(X_test_lr)[:, 1]
    lr_metrics = classification_block(y_test, lr_probs)
    per_protein_lr: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    cursor = 0
    for uid in test_ids:
        L = len(features[uid]["y"])
        per_protein_lr[uid] = (
            features[uid]["y"].numpy().astype(np.int64),
            lr_probs[cursor : cursor + L],
        )
        cursor += L
    lr_per_protein = per_protein_f1(per_protein_lr)
    log.info("LogReg test: F1=%.3f MCC=%.3f ROC-AUC=%.3f PR-AUC=%.3f",
             lr_metrics["f1"], lr_metrics["mcc"],
             lr_metrics["roc_auc"], lr_metrics["pr_auc"])


    EXAMPLES_DIR.mkdir(parents=True, exist_ok=True)

    plot_confusion(y_test, (bilstm_probs >= 0.5).astype(np.int64),
                   FIG_DIR / "confusion_matrix.png")

    plot_roc(
        {
            "BiLSTM": (y_test, bilstm_probs, bilstm_metrics["roc_auc"]),
            "LogReg": (y_test, lr_probs, lr_metrics["roc_auc"]),
        },
        FIG_DIR / "roc_curve.png",
    )

    plot_pr(
        {
            "BiLSTM": (y_test, bilstm_probs, bilstm_metrics["pr_auc"]),
            "LogReg": (y_test, lr_probs, lr_metrics["pr_auc"]),
        },
        baseline_rate=float(y_test.mean()),
        out=FIG_DIR / "pr_curve.png",
    )

    test_pcts = [(uid, per_protein_bilstm[uid][0].mean()) for uid in test_ids]
    test_pcts.sort(key=lambda t: t[1])
    examples = {
        "low_disorder":    test_pcts[len(test_pcts) // 4][0],
        "median_disorder": test_pcts[len(test_pcts) // 2][0],
        "high_disorder":   test_pcts[-2][0],   # second-highest to skip degenerate cases
    }
    for tag, uid in examples.items():
        y, probs = per_protein_bilstm[uid]
        seq = df.loc[uid, "full_sequence"]
        name = df.loc[uid, "name"] if pd.notna(df.loc[uid, "name"]) else "(no name)"
        plot_example(uid, name, seq, y, probs, EXAMPLES_DIR / f"{tag}_{uid}.png")
        log.info("Wrote example %s -> %s (length %d, true disorder %.1f%%)",
                 tag, uid, len(y), 100.0 * y.mean())

    out = {
        "checkpoint": {
            "path": str(CKPT_PATH),
            "epoch": ckpt["epoch"],
            "val_loss_at_save": ckpt["val_metrics"]["loss"],
        },
        "test_set": {
            "n_proteins": len(test_ids),
            "n_residues": int(len(y_test)),
            "pct_disordered": round(100.0 * float(y_test.mean()), 2),
        },
        "bilstm": {
            "per_residue": bilstm_metrics,
            "per_protein": bilstm_per_protein,
        },
        "logreg_baseline": {
            "per_residue": lr_metrics,
            "per_protein": lr_per_protein,
        },
        "always_ordered_baseline": always_ordered,
        "always_disordered_baseline": always_disordered,
        "example_proteins": examples,
    }
    TEST_METRICS.parent.mkdir(parents=True, exist_ok=True)
    with TEST_METRICS.open("w") as f:
        json.dump(out, f, indent=2)
    log.info("Wrote %s", TEST_METRICS)
    log.info("=" * 72)
    log.info("FINAL TEST RESULTS  (n=%d proteins, %d residues, %.2f%% disordered)",
             len(test_ids), len(y_test), 100.0 * y_test.mean())
    log.info("%-22s  acc   prec  recall  F1    MCC   ROC-AUC PR-AUC", "model")
    for name, m in [
        ("BiLSTM",                 bilstm_metrics),
        ("LogReg (same feats)",    lr_metrics),
        ("Always ordered",         always_ordered),
        ("Always disordered",      always_disordered),
    ]:
        log.info("%-22s  %.3f %.3f %.3f   %.3f %.3f %.3f   %.3f",
                 name, m["accuracy"], m["precision"], m["recall"],
                 m["f1"], m["mcc"], m["roc_auc"], m["pr_auc"])
    log.info("Per-protein BiLSTM F1: mean=%.3f median=%.3f (over %d proteins)",
             bilstm_per_protein["f1_mean"],
             bilstm_per_protein["f1_median"],
             bilstm_per_protein["n_proteins"])
    log.info("=" * 72)


if __name__ == "__main__":
    main()
