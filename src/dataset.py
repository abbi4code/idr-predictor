"""PyTorch Dataset and collate function for the IDR dataset.

The features file `data/features.pt` is a dict
    {uniprot_id: {"X": float32 [L,25], "y": uint8 [L]}}

For training we want a Dataset that yields (X, y) for one protein at a time,
plus a collate function that pads variable-length proteins to the longest one
in the batch and returns a boolean mask so the loss ignores padding.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset


class IDRDataset(Dataset):
    """Yields (uniprot_id, X[L,25], y[L]) for proteins in `ids`.

    Constructed from a pre-loaded `features` dict so multiple Datasets
    (train/val/test) can share the same in-memory tensors.
    """

    def __init__(self, features: dict, ids: Iterable[str]) -> None:
        self.ids = list(ids)
        # Filter defensively: drop any id missing from the features file.
        self.ids = [u for u in self.ids if u in features]
        self.features = features

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, idx: int):
        uid = self.ids[idx]
        entry = self.features[uid]
        # Cast labels to float32 — BCEWithLogitsLoss expects float targets.
        return uid, entry["X"], entry["y"].to(torch.float32)


def collate_pad(batch):
    """Pad a batch of variable-length proteins to the longest one.

    Returns:
        ids:  list[str]            length B
        X:    float32 [B, Lmax, F] zero-padded features
        y:    float32 [B, Lmax]    zero-padded labels (0 is the ordered class
                                   anyway, so padded entries look "ordered" —
                                   the mask handles them in the loss)
        mask: bool    [B, Lmax]    True at real residues, False at padding
    """
    ids = [b[0] for b in batch]
    Xs = [b[1] for b in batch]
    ys = [b[2] for b in batch]
    lengths = torch.tensor([x.shape[0] for x in Xs], dtype=torch.long)

    X = pad_sequence(Xs, batch_first=True, padding_value=0.0)  # [B, Lmax, F]
    y = pad_sequence(ys, batch_first=True, padding_value=0.0)  # [B, Lmax]

    Lmax = X.shape[1]
    mask = torch.arange(Lmax)[None, :] < lengths[:, None]  # [B, Lmax] bool

    return ids, X, y, mask


def load_features(path: str | Path) -> dict:
    """Wrapper so callers don't have to remember `weights_only=False`."""
    return torch.load(path, weights_only=False)
