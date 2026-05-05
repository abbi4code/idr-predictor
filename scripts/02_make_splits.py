"""Split the 229 proteins into train/val/test sets.
Split by PROTEIN (not residue, not IDR). Splitting by
residue would leak neighboring residues from the same protein into both train
and test, inflating test scores. The standard practice in protein bioinformatics
papers is to hold out entire proteins.

Stratification: bin proteins into 4 quartiles by `pct_disordered` and stratify
across these bins so each split contains a balanced mix of high- and low-
disorder proteins. Without this, a random split could (e.g.) put all the
heavily-disordered proteins in test and produce misleading metrics.

Sizes :
  - Test:  ~30 proteins (~13%)
  - Val:   ~30 proteins (~13%)
  - Train: ~169 proteins (~74%)

Reproducibility: seed 42 everywhere (Decision #8).

Output:
  - data/splits.json — {"train": [...], "val": [...], "test": [...]}
                       and a "stats" block confirming each split's mean disorder %
                       and length distribution.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils import PROJECT_ROOT, SEED, set_seed, setup_logging

DATASET_CSV = PROJECT_ROOT / "data" / "processed" / "labeled_dataset.csv"
SPLITS_JSON = PROJECT_ROOT / "data" / "splits.json"

TEST_SIZE = 30
VAL_SIZE = 30
N_BINS = 4 


def split_summary(df: pd.DataFrame, ids: list[str]) -> dict:
    """Compute per-split aggregate stats so we can confirm balance."""
    sub = df[df["uniprot_id"].isin(ids)]
    total_residues = int(sub["length"].sum())
    total_disordered = int(
        sub["disorder_labels"].apply(lambda s: s.count("1")).sum()
    )
    return {
        "n_proteins": int(len(sub)),
        "total_residues": total_residues,
        "total_disordered": total_disordered,
        "pct_disordered": round(100.0 * total_disordered / total_residues, 2)
        if total_residues
        else 0.0,
        "length_mean": round(float(sub["length"].mean()), 1),
        "length_median": int(sub["length"].median()),
        "pct_disordered_per_protein": {
            "min": round(float(sub["pct_disordered"].min()), 2),
            "median": round(float(sub["pct_disordered"].median()), 2),
            "max": round(float(sub["pct_disordered"].max()), 2),
        },
    }


def main() -> None:
    set_seed()
    log = setup_logging("make_splits", log_file="02_make_splits.log")

    df = pd.read_csv(DATASET_CSV)
    log.info("Loaded %d proteins from %s", len(df), DATASET_CSV)

    # Stratification bins: split pct_disordered into 4 quantile bins.
    # qcut with duplicates='drop' guards against degenerate bin edges if many
    # proteins share the same disorder %.
    df["disorder_bin"] = pd.qcut(
        df["pct_disordered"], q=N_BINS, labels=False, duplicates="drop"
    )
    log.info(
        "Stratification bin sizes: %s",
        df["disorder_bin"].value_counts().sort_index().to_dict(),
    )

    train_val_idx, test_idx = train_test_split(
        np.arange(len(df)),
        test_size=TEST_SIZE,
        random_state=SEED,
        stratify=df["disorder_bin"].values,
    )

    # re-stratify on the same bins (filtered to remaining rows).
    train_idx, val_idx = train_test_split(
        train_val_idx,
        test_size=VAL_SIZE,
        random_state=SEED,
        stratify=df.iloc[train_val_idx]["disorder_bin"].values,
    )

    train_ids = df.iloc[train_idx]["uniprot_id"].tolist()
    val_ids = df.iloc[val_idx]["uniprot_id"].tolist()
    test_ids = df.iloc[test_idx]["uniprot_id"].tolist()

    assert set(train_ids).isdisjoint(val_ids), "train ∩ val not empty"
    assert set(train_ids).isdisjoint(test_ids), "train ∩ test not empty"
    assert set(val_ids).isdisjoint(test_ids), "val ∩ test not empty"
    assert len(train_ids) + len(val_ids) + len(test_ids) == len(df), "lost a protein"

    splits = {
        "seed": SEED,
        "test_size": TEST_SIZE,
        "val_size": VAL_SIZE,
        "stratification": {
            "method": "qcut on pct_disordered",
            "n_bins": N_BINS,
        },
        "train": sorted(train_ids),
        "val": sorted(val_ids),
        "test": sorted(test_ids),
        "stats": {
            "train": split_summary(df, train_ids),
            "val": split_summary(df, val_ids),
            "test": split_summary(df, test_ids),
        },
    }

    SPLITS_JSON.parent.mkdir(parents=True, exist_ok=True)
    with SPLITS_JSON.open("w") as f:
        json.dump(splits, f, indent=2)
    log.info("Wrote %s", SPLITS_JSON)

    log.info("=" * 60)
    log.info("SPLIT SUMMARY")
    for name in ("train", "val", "test"):
        s = splits["stats"][name]
        log.info(
            "%-5s n=%3d  residues=%6d  disorder=%5.2f%%  len_med=%4d",
            name, s["n_proteins"], s["total_residues"],
            s["pct_disordered"], s["length_median"],
        )
    log.info("=" * 60)


if __name__ == "__main__":
    main()
