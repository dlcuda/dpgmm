"""Dirichlet process Gaussian mixture models in PyTorch, with Triton kernels for the GPU.

Documentation: https://dlcuda.github.io/dpgmm/
"""

from dpgmm.core.model import DPGMM

__all__ = ["DPGMM"]
