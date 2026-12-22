"""Small helpers that turn on the obvious GPU performance knobs.

These default to "fast and slightly nondeterministic", which is the right
choice when the goal is comparing architectures by speed and final metric.
Call ``configure_for_speed()`` once at process start.
"""
from __future__ import annotations

import torch


def configure_for_speed(repeatable: bool = False) -> None:
    """Enable cuDNN autotuner and TF32 matmul on Ampere+ GPUs.

    - ``cudnn.benchmark = True``: picks the fastest conv kernel for fixed
      input shapes, which is exactly our case (256x256 RGB tensors).
    - ``set_float32_matmul_precision("high")``: lets PyTorch run matmuls in
      TF32 on Ampere/Hopper, ~2x speedup on linear / FC layers with
      negligible accuracy impact.

    ``repeatable=True`` (seeded runs) trades the autotuner, which may pick a
    different kernel on each run, for cuDNN's deterministic kernels. That makes the
    heatmap and segmentation models repeat exactly on the same GPU. Models built on
    ``models.encoders`` still vary slightly at input sizes where their
    AdaptiveAvgPool actually pools: its CUDA backward has no deterministic version.
    """
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = not repeatable
        torch.backends.cudnn.deterministic = repeatable
        # TF32 matmuls give a free win on Ampere (compute capability 8.x).
        torch.set_float32_matmul_precision("high")


def pick_device() -> torch.device:
    """Cuda if available, else CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
