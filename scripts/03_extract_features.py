""" Compute features for every protein and z-score the scalars.

Pipeline:
  1. Load `data/processed/labeled_dataset.csv` and `data/splits.json`.
  2. For each protein, call `src.features.extract_features(seq)` to get a
     [L, 25] feature matrix.
  3. Compute mean and std for the 5 scalar features (indices 20..24) using
     ONLY the training proteins. Avoid leakage from val/test.
  4. Apply z-score normalisation to the scalar columns of every protein.
  5. Save:
       - data/features.pt        torch dict {id: {"X": [L,25] float32, "y": [L] uint8}}
       - data/feature_norm.json  the means/stds (needed at inference time)

Why z-score: the one-hot columns are 0/1, but raw hydrophobicity ranges
roughly -4.5 to +4.5 and net charge over a 21-residue window can be ±21.
Mixing those scales hurts gradient-based training — normalising fixes it.

Saving means/stds: at deploy time the FastAPI backend will run
extract_features() on user-input sequences and must apply the SAME
normalisation, otherwise the model sees out-of-distribution inputs.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.features import (
    N_FEATURES,
    SCALAR_FEATURE_INDICES,
    SCALAR_FEATURE_NAMES,
    extract_features,
)
from src.utils import PROJECT_ROOT, set_seed, setup_logging

DATASET_CSV = PROJECT_ROOT / "data" / "processed" / "labeled_dataset.csv"
SPLITS_JSON = PROJECT_ROOT / "data" / "splits.json"
FEATURES_PT = PROJECT_ROOT / "data" / "features.pt"
NORM_JSON = PROJECT_ROOT / "data" / "feature_norm.json"


def main() -> None:
    set_seed()
    log = setup_logging("extract_features", log_file="03_extract_features.log")

    df = pd.read_csv(DATASET_CSV)
    splits = json.load(open(SPLITS_JSON))
    train_ids = set(splits["train"])
    log.info("Proteins: %d total, %d in train", len(df), len(train_ids))

    # --- compute raw features for every protein 
    raw_feats: dict[str, np.ndarray] = {}
    labels: dict[str, np.ndarray] = {}

    for _, row in tqdm(df.iterrows(), total=len(df), desc="extract"):
        uid = row["uniprot_id"]
        seq = row["full_sequence"]
        lbl_str = row["disorder_labels"]

        X = extract_features(seq)
        y = np.frombuffer(lbl_str.encode("ascii"), dtype=np.uint8) - ord("0")
       
        assert X.shape == (len(seq), N_FEATURES), f"{uid}: feature shape mismatch"
        assert len(y) == len(seq), f"{uid}: label length mismatch"

        raw_feats[uid] = X
        labels[uid] = y.astype(np.uint8)

    # --- compute scalar-feature stats on TRAINING proteins only 
    train_scalars = np.concatenate(
        [raw_feats[uid][:, SCALAR_FEATURE_INDICES] for uid in train_ids],
        axis=0,
    )
    means = train_scalars.mean(axis=0)
    stds = train_scalars.std(axis=0)
    stds = np.where(stds < 1e-8, 1.0, stds)
    log.info("Scalar feature means (train): %s", dict(zip(SCALAR_FEATURE_NAMES, np.round(means, 4))))
    log.info("Scalar feature stds  (train): %s", dict(zip(SCALAR_FEATURE_NAMES, np.round(stds, 4))))

    for uid, X in raw_feats.items():
        X[:, SCALAR_FEATURE_INDICES] = (X[:, SCALAR_FEATURE_INDICES] - means) / stds

    payload = {
        uid: {
            "X": torch.from_numpy(X.astype(np.float32)),
            "y": torch.from_numpy(labels[uid]),
        }
        for uid, X in raw_feats.items()
    }
    torch.save(payload, FEATURES_PT)
    log.info("Wrote %s (%d proteins)", FEATURES_PT, len(payload))

    norm_blob = {
        "scalar_indices": SCALAR_FEATURE_INDICES,
        "scalar_names": SCALAR_FEATURE_NAMES,
        "means": means.tolist(),
        "stds": stds.tolist(),
        "n_features": N_FEATURES,
        "computed_on": "train split only",
        "n_train_proteins": len(train_ids),
        "n_train_residues": int(train_scalars.shape[0]),
    }
    with NORM_JSON.open("w") as f:
        json.dump(norm_blob, f, indent=2)
    log.info("Wrote %s", NORM_JSON)

    total_residues = sum(X.shape[0] for X in raw_feats.values())
    file_mb = FEATURES_PT.stat().st_size / 1024 / 1024
    log.info("=" * 60)
    log.info("FEATURE EXTRACTION SUMMARY")
    log.info("Proteins:        %d", len(raw_feats))
    log.info("Total residues:  %d", total_residues)
    log.info("Features/residue: %d (20 one-hot + 5 scalar)", N_FEATURES)
    log.info("File size:       %.2f MB", file_mb)
    log.info("=" * 60)


if __name__ == "__main__":
    main()
