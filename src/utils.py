"""Shared helpers: seeding, device selection, logging setup.

Imported by every script so behavior is uniform across the project.
"""
from __future__ import annotations

import logging
import os
import random
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SEED = 42


def set_seed(seed: int = SEED) -> None:
    """Seed Python, NumPy, and PyTorch RNGs so runs are reproducible."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.backends.mps.is_available():
            torch.mps.manual_seed(seed)
    except ImportError:
        pass


def get_device() -> str:
    """Return the best available PyTorch device: mps > cpu. Never assumes cuda."""
    import torch

    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def setup_logging(name: str, log_file: str | None = None) -> logging.Logger:
    """Create a logger that writes to stdout and (optionally) a file under logs/."""
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", "%H:%M:%S")

    stream = logging.StreamHandler()
    stream.setFormatter(fmt)
    logger.addHandler(stream)

    if log_file:
        log_path = PROJECT_ROOT / "logs" / log_file
        log_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_path, mode="w")
        file_handler.setFormatter(fmt)
        logger.addHandler(file_handler)

    return logger
