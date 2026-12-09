"""Seed handling for the experiments.

Fixed seeds reduce run-to-run variability but do not make runs repeatable:
`torch.use_deterministic_algorithms(True)` is off, so some CUDA kernels stay
nondeterministic (Section 6.6 of the report). Variability across
initializations is measured with 5 seeds and reported as a standard deviation.
"""

import os
import random

import numpy as np
import torch


def set_all_seeds(seed: int) -> None:
    """Seed Python's random, NumPy, PyTorch CPU and PyTorch CUDA.

    The multi-seed runs use the seeds 42, 123, 456, 789 and 1024.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # Only affects subprocesses: the running interpreter reads PYTHONHASHSEED
    # at startup
    os.environ["PYTHONHASHSEED"] = str(seed)