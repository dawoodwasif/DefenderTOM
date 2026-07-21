"""Reproducibility utilities."""
from __future__ import annotations

import os
import random
import numpy as np
import torch


def set_global_seed(seed: int) -> None:
    """Set seeds for all relevant RNGs.

    This does not guarantee bit-exact reproducibility on GPU (cuDNN
    nondeterminism remains a known issue) but reduces run-to-run variance.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    # Trade speed for determinism in conv ops.
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
