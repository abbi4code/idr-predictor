"""Sanity check: verifies Python deps installed, MPS works, and a tiny tensor op runs.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils import get_device, set_seed, setup_logging


def main() -> None:
    log = setup_logging("env_check")
    set_seed()

    log.info("Python: %s", sys.version.split()[0])

    import numpy as np
    import pandas as pd
    import torch

    log.info("numpy:   %s", np.__version__)
    log.info("pandas:  %s", pd.__version__)
    log.info("torch:   %s", torch.__version__)
    log.info("MPS available: %s", torch.backends.mps.is_available())
    log.info("MPS built:     %s", torch.backends.mps.is_built())

    device = get_device()
    log.info("Selected device: %s", device)

    # Tiny op on the chosen device to prove it actually runs.
    x = torch.randn(3, 3, device=device)
    y = torch.randn(3, 3, device=device)
    z = (x @ y).sum().item()
    log.info("Matmul on %s ran. Sum=%.4f", device, z)

    raw = Path(__file__).resolve().parent.parent / "data" / "raw" / "B_tech_project___2_.xlsx"
    log.info("Raw dataset present: %s (%s)", raw.exists(), raw)

    log.info("Environment check PASSED.")


if __name__ == "__main__":
    main()
