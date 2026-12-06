"""Seed policy specific to the pinned YOLO26 recipe."""

import os
import random

import numpy as np
import torch

from up.runtime import get_runtime


def initialize_seed(config, rank):
    """Preserve official seed + 1 + rank and its deterministic-algorithm flags."""
    options = config["runtime"]
    seed = options["random_seed"] + 1 + rank
    deterministic = options["deterministic"]
    runtime = get_runtime()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    runtime.module.manual_seed_all(seed)
    runtime.configure_determinism(deterministic)
    if deterministic:
        os.environ["PYTHONHASHSEED"] = str(seed)
    else:
        os.environ.pop("PYTHONHASHSEED", None)
