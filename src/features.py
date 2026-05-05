"""Per-residue feature extraction for IDR prediction.

Produces a `[L, 25]` matrix per protein, where L = sequence length and the 25
features (per CLAUDE.md §4.5) are:

    indices 0..19  one-hot encoding of the center amino acid (20 standard AAs)
    index   20     mean Kyte-Doolittle hydrophobicity over a 21-residue window
    index   21     net charge over the window (K,R,H = +1; D,E = -1)
    index   22     mean TOP-IDP disorder propensity over the window
    index   23     fraction of disorder-promoting residues (P,E,S,Q,K,A) in window
    index   24     fraction of order-promoting residues (W,F,Y,I,L,V,C,N) in window

Window size 21 is standard in IDR prediction literature (PONDR family).
Edge handling: the sequence is padded with `X` on both sides so that every
position has a full window. `X` contributes zeros to all scalar features and
is not counted in either composition fraction (it just dilutes them — the
edge effect is intentional and tiny relative to typical protein length).

This module is deliberately I/O-free so it can be imported by both training
scripts and the FastAPI backend.
"""
from __future__ import annotations

import numpy as np

# Standard 20 amino acids in a fixed order. Index in this list = one-hot index.
AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_INDEX = {aa: i for i, aa in enumerate(AMINO_ACIDS)}

WINDOW_SIZE = 21
PAD = WINDOW_SIZE // 2  # 10 residues on each side
N_FEATURES = 25

# Kyte-Doolittle hydrophobicity (positive = hydrophobic, negative = hydrophilic).
KYTE_DOOLITTLE = {
    "A":  1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C":  2.5,
    "E": -3.5, "Q": -3.5, "G": -0.4, "H": -3.2, "I":  4.5,
    "L":  3.8, "K": -3.9, "M":  1.9, "F":  2.8, "P": -1.6,
    "S": -0.8, "T": -0.7, "W": -0.9, "Y": -1.3, "V":  4.2,
}

# Charge at physiological pH (~7.4). H is +1 here per CLAUDE.md §4.5; some
# scales treat it as +0.1 because its pKa ~6 — using +1 keeps the feature
# simple and matches the project spec.
CHARGE = {
    "K":  1.0, "R":  1.0, "H":  1.0,
    "D": -1.0, "E": -1.0,
}

# TOP-IDP propensity (Campen et al. 2008). Higher = more disorder-promoting.
TOP_IDP = {
    "A":  0.060, "R":  0.180, "N":  0.007, "D":  0.192, "C":  0.020,
    "E":  0.736, "Q":  0.318, "G":  0.166, "H":  0.303, "I": -0.486,
    "L": -0.326, "K":  0.586, "M": -0.397, "F": -0.697, "P":  0.987,
    "S":  0.341, "T":  0.059, "W": -0.884, "Y": -0.510, "V": -0.121,
}

DISORDER_PROMOTING = set("PESQKA")
ORDER_PROMOTING = set("WFYILVCN")


def _scalar(table: dict[str, float], aa: str) -> float:
    """Look up a scalar value for an AA; return 0.0 for X / unknown residues."""
    return table.get(aa, 0.0)


def extract_features(sequence: str) -> np.ndarray:
    """Compute the [L, 25] feature matrix for a single protein sequence.

    Non-standard residues (B, J, O, U, X, Z) are treated as `X`: they get a
    zero one-hot vector and zero contributions to scalar features.
    """
    sequence = sequence.upper()
    L = len(sequence)
    if L == 0:
        return np.zeros((0, N_FEATURES), dtype=np.float32)

    # Pad with X so every position has a full WINDOW_SIZE window.
    padded = "X" * PAD + sequence + "X" * PAD

    feats = np.zeros((L, N_FEATURES), dtype=np.float32)

    for i in range(L):
        # Center residue (one-hot, indices 0..19).
        center = sequence[i]
        if center in AA_TO_INDEX:
            feats[i, AA_TO_INDEX[center]] = 1.0
        # else: leave the row's first 20 entries as zero (unknown AA).

        # Window in the padded coordinate system: [i, i + WINDOW_SIZE).
        window = padded[i : i + WINDOW_SIZE]

        # Index 20: mean hydrophobicity (averaged over all WINDOW_SIZE positions,
        # X contributes 0).
        feats[i, 20] = sum(_scalar(KYTE_DOOLITTLE, a) for a in window) / WINDOW_SIZE
        # Index 21: net charge (sum, not mean — magnitude matters for charge).
        feats[i, 21] = sum(_scalar(CHARGE, a) for a in window)
        # Index 22: mean TOP-IDP propensity.
        feats[i, 22] = sum(_scalar(TOP_IDP, a) for a in window) / WINDOW_SIZE
        # Index 23: disorder-promoting fraction.
        feats[i, 23] = sum(1 for a in window if a in DISORDER_PROMOTING) / WINDOW_SIZE
        # Index 24: order-promoting fraction.
        feats[i, 24] = sum(1 for a in window if a in ORDER_PROMOTING) / WINDOW_SIZE

    return feats


# Indices of the scalar (non-one-hot) features. These are the ones that get
# z-score normalised in `scripts/03_extract_features.py` using train-set stats.
SCALAR_FEATURE_INDICES = [20, 21, 22, 23, 24]
SCALAR_FEATURE_NAMES = [
    "hydrophobicity_mean",
    "net_charge",
    "top_idp_mean",
    "disorder_promoting_frac",
    "order_promoting_frac",
]
