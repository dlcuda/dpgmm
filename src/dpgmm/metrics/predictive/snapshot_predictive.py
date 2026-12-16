from __future__ import annotations

from typing import Dict, Optional, Union

import numpy as np
import torch
from torch import Tensor
from torch.distributions import Independent, StudentT

from dpgmm.samplers.cgs.variants.base.utils import init_kappa_0, init_nu_0
from dpgmm.utils.distributions.multivariate_student_t import MultivariateStudentT

ArrayLike = Union[np.ndarray, Tensor]


def _as_float_tensor(value, device: torch.device) -> Tensor:
    return torch.as_tensor(value, dtype=torch.float32, device=device)


class SnapshotPredictive:
    r"""
    Posterior predictive density of one saved state of the chain.

    Given the assignment of the $N$ fitting points to $K$ clusters with sizes
    $n_k$ and the concentration $\alpha$, the density of a new point is

    $$
    p(x) = \sum_{k=1}^{K} \frac{n_k}{N + \alpha}\, t_k(x)
         + \frac{\alpha}{N + \alpha}\, t_0(x),
    $$

    where $t_k$ is the Student-t posterior predictive of cluster $k$ and $t_0$
    the prior predictive, i.e. the density under a new cluster. With
    ``include_new_cluster=False`` the last term is dropped and the weights are
    $n_k / N$, as in `DPGMM.density`.
    """

    def __init__(
        self,
        snapshot: Dict,
        include_new_cluster: bool = True,
        prior_params: Optional[Dict[str, ArrayLike]] = None,
        device: torch.device = torch.device("cpu"),
    ):
        """
        Builds the predictive density from a snapshot dictionary.

        Args:
            snapshot (dict): A loaded ``cgs_<i>.pkl`` snapshot.
            include_new_cluster (bool, optional): Whether to include the
                probability of a new cluster. Defaults to True.
            prior_params (dict, optional): The prior's ``mean_0`` and either
                ``cov_chol_0`` (full covariances) or ``var_0`` (diagonal
                covariances). Defaults to the ``prior_params`` stored in the
                snapshot.
            device (torch.device, optional): Device for the computations.
                Defaults to CPU.

        Raises:
            ValueError: If the snapshot has no non-empty cluster, or if
                ``include_new_cluster`` is True and no prior parameters are
                available.
        """
        self.device = device
        params = snapshot["cluster_params"]
        counts = [len(c) for c in snapshot["cluster_assignment"]]
        occupied = [k for k, n_k in enumerate(counts) if n_k > 0]
        if not occupied:
            raise ValueError("The snapshot has no non-empty cluster.")

        self.full_covariance = "cov_chol" in params
        scale_key = "cov_chol" if self.full_covariance else "var"
        means = [_as_float_tensor(params["mean"][k], device) for k in occupied]
        scales = [_as_float_tensor(params[scale_key][k], device) for k in occupied]
        sizes = _as_float_tensor([counts[k] for k in occupied], device)
        log_weights = torch.log(sizes)

        if include_new_cluster:
            prior = prior_params
            if prior is None:
                prior = snapshot.get("prior_params")
            if prior is None:
                raise ValueError(
                    "The snapshot has no prior_params (it was saved by dpgmm "
                    "0.3.0 or earlier). Pass prior_params, or use "
                    "include_new_cluster=False."
                )
            means.append(_as_float_tensor(prior["mean_0"], device))
            scales.append(_as_float_tensor(prior[scale_key + "_0"], device))
            alpha = _as_float_tensor(float(snapshot["alpha"]), device)
            sizes = torch.cat([sizes, torch.zeros(1, device=device)])
            log_weights = torch.cat([log_weights, torch.log(alpha).reshape(1)])

        self.log_weights = log_weights - torch.logsumexp(log_weights, dim=0)
        self.components = self._components(
            torch.stack(means), torch.stack(scales), sizes
        )

    def _components(self, means: Tensor, scales: Tensor, sizes: Tensor):
        data_dim = means.shape[-1]
        kappa_n = init_kappa_0() + sizes
        nu_n = init_nu_0(data_dim) + sizes
        if self.full_covariance:
            dof = nu_n - data_dim + 1.0
            factor = torch.sqrt((kappa_n + 1.0) / (kappa_n * dof))
            return MultivariateStudentT(
                loc=means, scale_tril=factor[:, None, None] * scales, df=dof
            )
        std = torch.sqrt((kappa_n + 1.0) / kappa_n)[:, None] * torch.sqrt(scales)
        return Independent(StudentT(nu_n[:, None], means, std), 1)

    def log_prob(self, x: ArrayLike) -> Tensor:
        """
        Evaluates the log predictive density.

        Args:
            x (np.ndarray | torch.Tensor): Points of shape (N, D).

        Returns:
            torch.Tensor: Log densities of shape (N,).
        """
        x_tensor = _as_float_tensor(x, self.device)
        if self.full_covariance:
            log_pdfs = self.components.log_prob(x_tensor)
        else:
            log_pdfs = self.components.log_prob(x_tensor.unsqueeze(-2))
        return torch.logsumexp(log_pdfs + self.log_weights, dim=-1)
