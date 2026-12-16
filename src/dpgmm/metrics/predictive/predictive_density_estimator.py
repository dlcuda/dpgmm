from __future__ import annotations

import math
from typing import Protocol, Sequence, Union

import numpy as np
import torch
from torch import Tensor

ArrayLike = Union[np.ndarray, Tensor]


class LogDensity(Protocol):
    """Anything with a ``log_prob`` that maps points (N, D) to log densities (N,)."""

    def log_prob(self, value: Tensor, /) -> Tensor: ...


class PredictiveDensityEstimator:
    r"""
    Posterior predictive density estimated from several states of the chain.

    Each state $s$ of the chain gives a predictive density $p_s(x)$. The
    posterior predictive density is estimated by their average,

    $$
    \hat p(x) = \frac{1}{S} \sum_{s=1}^{S} p_s(x),
    $$

    and `mean_log_density` returns $\frac{1}{N}\sum_i \log \hat p(x_i)$. The
    densities are averaged before taking the logarithm. On held-out points
    this is the usual score for comparing fits; on the fitting points it
    measures how well the mixture describes them.
    """

    def __init__(self, states: Sequence[LogDensity]):
        """
        Args:
            states (Sequence): One predictive density per state. Each is an
                object whose ``log_prob`` maps points of shape (N, D) to log
                densities of shape (N,), such as `SnapshotPredictive` or a
                `torch.distributions` distribution with event shape (D,).

        Raises:
            ValueError: If ``states`` is empty.
        """
        if len(states) == 0:
            raise ValueError("At least one state is needed.")
        self.states = list(states)

    def log_density(self, x: ArrayLike, batch_size: int = 4096) -> Tensor:
        r"""
        Evaluates $\log \hat p(x)$ for every point.

        Args:
            x (np.ndarray | torch.Tensor): Points of shape (N, D) or (D,).
            batch_size (int, optional): Points scored at once, to bound
                memory. Defaults to 4096.

        Returns:
            torch.Tensor: Log densities of shape (N,).
        """
        x_tensor = torch.as_tensor(x, dtype=torch.float32)
        if x_tensor.dim() == 1:
            x_tensor = x_tensor.unsqueeze(0)
        chunks = []
        for start in range(0, x_tensor.shape[0], batch_size):
            x_chunk = x_tensor[start : start + batch_size]
            per_state = torch.stack([s.log_prob(x_chunk) for s in self.states])
            chunks.append(
                torch.logsumexp(per_state, dim=0) - math.log(len(self.states))
            )
        return torch.cat(chunks)

    def mean_log_density(self, x: ArrayLike, batch_size: int = 4096) -> float:
        r"""
        Returns the mean log predictive density $\frac{1}{N}\sum_i \log \hat
        p(x_i)$, in nats per point.

        Args:
            x (np.ndarray | torch.Tensor): Points of shape (N, D).
            batch_size (int, optional): Points scored at once. Defaults to 4096.

        Returns:
            float: The mean log predictive density.
        """
        return float(self.log_density(x, batch_size=batch_size).mean())
