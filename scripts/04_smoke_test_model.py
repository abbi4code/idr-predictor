"""Dataset -> DataLoader -> BiLSTM -> loss.

"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.dataset import IDRDataset, collate_pad, load_features
from src.model import BiLSTMTagger
from src.utils import PROJECT_ROOT, get_device, set_seed, setup_logging


def main() -> None:
    set_seed()
    log = setup_logging("smoke_test")

    device = get_device()
    log.info("Device: %s", device)

    features = load_features(PROJECT_ROOT / "data" / "features.pt")
    splits = json.load(open(PROJECT_ROOT / "data" / "splits.json"))

    train_ds = IDRDataset(features, splits["train"])
    val_ds = IDRDataset(features, splits["val"])
    test_ds = IDRDataset(features, splits["test"])
    log.info("Datasets — train: %d, val: %d, test: %d",
             len(train_ds), len(val_ds), len(test_ds))


    loader = DataLoader(
        train_ds, batch_size=4, shuffle=True, collate_fn=collate_pad
    )
    ids, X, y, mask = next(iter(loader))
    log.info("Batch: ids=%s", ids)
    log.info("  X    shape=%s dtype=%s", tuple(X.shape), X.dtype)
    log.info("  y    shape=%s dtype=%s", tuple(y.shape), y.dtype)
    log.info("  mask shape=%s dtype=%s, real_residues=%d",
             tuple(mask.shape), mask.dtype, int(mask.sum()))

    model = BiLSTMTagger(input_dim=X.shape[-1]).to(device)
    log.info("Model params: %d", model.num_parameters())

    X_dev, y_dev, mask_dev = X.to(device), y.to(device), mask.to(device)
    logits = model(X_dev)
    log.info("Logits shape: %s on %s", tuple(logits.shape), logits.device)
    assert logits.shape == y_dev.shape, "logits and labels must match shape"

    loss_fn = nn.BCEWithLogitsLoss(reduction="none")
    raw_loss = loss_fn(logits, y_dev)            # [B, L]
    masked = raw_loss * mask_dev.to(raw_loss.dtype)
    loss = masked.sum() / mask_dev.sum().to(raw_loss.dtype)
    log.info("Masked BCE loss on a random init: %.4f (finite=%s)",
             loss.item(), torch.isfinite(loss).item())

    loss.backward()
    grad_norm = sum(p.grad.norm().item() ** 2 for p in model.parameters() if p.grad is not None) ** 0.5
    log.info("Backward OK. Param grad norm: %.4f", grad_norm)

    log.info("Smoke test PASSED.")


if __name__ == "__main__":
    main()
