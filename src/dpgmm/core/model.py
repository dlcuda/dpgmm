from __future__ import annotations

from typing import List, Literal, Optional, Tuple, Union

import numpy as np
import torch
from torch.distributions import Distribution, Independent, StudentT

from dpgmm.samplers.base import BaseSampler, BaseSamplerFitResult
from dpgmm.samplers.cgs.variants.base.utils import init_kappa_0, init_nu_0
from dpgmm.utils.distributions.multivariate_student_t import MultivariateStudentT

SamplerType = Literal["cgs"]
CovarianceType = Literal["full", "diag"]


class DPGMM:
    """
    A Dirichlet process Gaussian mixture model with a scikit-learn-like interface.

    `DPGMM` wraps a sampler, fits it with `fit`, and then answers questions about
    the fitted mixture: hard labels (`cluster`), cluster probabilities
    (`soft_cluster`) and the log-density (`density`).

    Example:
        >>> model = DPGMM(covariance_type="full", init_clusters_num=10)
        >>> labels = model.fit(data, iterations_num=100).cluster()
    """

    def __init__(
        self,
        sampler: Optional[BaseSampler] = None,
        inference_method: SamplerType = "cgs",
        covariance_type: CovarianceType = "full",
        device: torch.device = torch.device("cpu"),
        **kwargs,
    ):
        """
        Creates the model and, unless one is given, its sampler.

        Args:
            sampler (BaseSampler, optional): A ready sampler to use. When given,
                `inference_method` and `**kwargs` are ignored, and `covariance_type`
                must match the sampler.
            inference_method (str, optional): The inference algorithm. Only
                ``"cgs"`` (collapsed Gibbs sampling) is available. Defaults to ``"cgs"``.
            covariance_type (str, optional): ``"full"`` or ``"diag"`` cluster
                covariances. Defaults to ``"full"``.
            device (torch.device, optional): Device for the sampler and the data.
                Defaults to CPU.
            **kwargs: Passed to the sampler, e.g. ``init_strategy``,
                ``init_clusters_num``, ``batch_size`` or the hyperparameters listed
                in `CollapsedGibbsSampler`.
        """
        self.device = device
        self.covariance_type = covariance_type
        self._fit_result: Optional[BaseSamplerFitResult] = None
        self._data: Optional[torch.Tensor] = None

        if sampler is not None:
            self.sampler = sampler
            self.sampler.to(self.device)
        else:
            self.sampler = self._build_sampler(
                inference_method, covariance_type, device=self.device, **kwargs
            )

    def _build_sampler(
        self,
        method: SamplerType,
        cov_type: CovarianceType,
        device: torch.device,
        **kwargs,
    ) -> BaseSampler:
        if method == "cgs":
            if cov_type == "full":
                from dpgmm.samplers import FullCovarianceCollapsedGibbsSampler

                return FullCovarianceCollapsedGibbsSampler(device=device, **kwargs)
            elif cov_type == "diag":
                from dpgmm.samplers import DiagCovarianceCollapsedGibbsSampler

                return DiagCovarianceCollapsedGibbsSampler(device=device, **kwargs)
        elif method == "vi":
            raise NotImplementedError("VI is not implemented yet.")

        raise ValueError(
            f"Unsupported combination: {method} with {cov_type} covariance."
        )

    def to(self, device: torch.device) -> DPGMM:
        """
        Moves the model and its sampler to another device.

        Args:
            device (torch.device): The target device.

        Returns:
            The model itself, so calls can be chained.
        """
        self.device = device
        self.sampler.to(self.device)
        return self

    def fit(
        self,
        data: Union[np.ndarray, torch.Tensor],
        iterations_num: int = 100,
        out_dir: Optional[str] = None,
    ) -> DPGMM:
        """
        Runs the sampler on the data.

        Args:
            data (np.ndarray | torch.Tensor): Data of shape (N, D). It is moved to
                the model's device.
            iterations_num (int, optional): Number of sweeps over the data.
                Defaults to 100.
            out_dir (str, optional): Directory for snapshots (``cgs_<i>.pkl``).
                Defaults to None, which saves nothing.

        Returns:
            The fitted model itself, so calls can be chained.
        """
        self._data = torch.as_tensor(data, device=self.device)
        self._fit_result = self.sampler.fit(
            iterations_num=iterations_num, data=self._data, out_dir=out_dir
        )
        return self

    @property
    def result(self) -> BaseSamplerFitResult:
        """
        The dictionary returned by the sampler in the last `fit`, with
        ``cluster_params``, ``cluster_assignment`` and ``alpha``.

        Raises:
            RuntimeError: If the model has not been fitted yet.
        """
        return self._require_fit()

    def _require_fit(self) -> BaseSamplerFitResult:
        if self._fit_result is None:
            raise RuntimeError("Model has not been fitted yet. Call fit() first.")
        return self._fit_result

    def cluster(self) -> np.ndarray:
        """
        Returns the cluster of every training point in the final sample of the
        Markov chain.

        Returns:
            np.ndarray: Array of shape (N,) with cluster indices.
        """
        result = self._require_fit()
        return np.array(
            self.sampler.get_examples_assignment(result["cluster_assignment"])
        )

    def soft_cluster(self, x: Union[np.ndarray, torch.Tensor]) -> torch.Tensor:
        """
        Returns the probability of each point belonging to each fitted cluster.

        Cluster ``k`` is weighted by its size and scored with its posterior
        predictive (a Student-t distribution), so the probabilities account for the
        uncertainty in the cluster's mean and covariance.

        Args:
            x (np.ndarray | torch.Tensor): Points of shape (D,) or (N, D).

        Returns:
            torch.Tensor: Shape (N, K); entry ``[i, k]`` is ``p(z_i = k | x_i)``.
        """
        log_joint = self._log_weighted_predictives(x)  # (K, N)
        return torch.softmax(log_joint, dim=0).T

    def density(self, x: Union[np.ndarray, torch.Tensor]) -> torch.Tensor:
        """
        Evaluates the log-density of the fitted mixture at the given points.

        The density is the size-weighted mixture of the clusters' posterior
        predictive Student-t distributions. The small probability of a new,
        unseen cluster (weight ``alpha / (N + alpha)``) is left out.

        Args:
            x (np.ndarray | torch.Tensor): Points of shape (D,) or (N, D).

        Returns:
            torch.Tensor: Log-density values of shape (N,).
        """
        return torch.logsumexp(self._log_weighted_predictives(x), dim=0)

    def _log_weighted_predictives(
        self, x: Union[np.ndarray, torch.Tensor]
    ) -> torch.Tensor:
        """Returns ``log(n_k / N) + log p_k(x)`` with shape (K, N)."""
        result = self._require_fit()
        x_tensor = torch.as_tensor(x, dtype=torch.float32, device=self.device)
        if x_tensor.dim() == 1:
            x_tensor = x_tensor.unsqueeze(0)

        sizes = torch.tensor(
            [len(c) for c in result["cluster_assignment"]],
            dtype=torch.float32,
            device=self.device,
        )
        log_weights = torch.log(sizes / sizes.sum())
        log_pdfs = torch.stack(
            [
                component.log_prob(x_tensor)
                for component in self._predictive_components(result, sizes)
            ]
        )
        return log_weights.unsqueeze(1) + log_pdfs

    def _predictive_components(
        self, result: BaseSamplerFitResult, sizes: torch.Tensor
    ) -> List[Distribution]:
        """
        Builds each cluster's posterior predictive distribution.

        The stored cluster parameters are the Normal-inverse-Wishart (or, for
        diagonal covariances, Normal-scaled-inverse-chi-squared) posterior
        parameters, not a covariance. Their predictive is a Student-t
        distribution with the scale and degrees of freedom below.
        """
        params = result["cluster_params"]
        data_dim = int(torch.as_tensor(params["mean"][0]).shape[-1])
        kappa_0, nu_0 = init_kappa_0(), init_nu_0(data_dim)

        components: List[Distribution] = []
        for k, n_k in enumerate(sizes):
            mean = torch.as_tensor(
                params["mean"][k], dtype=torch.float32, device=self.device
            )
            kappa_n, nu_n = kappa_0 + n_k, nu_0 + n_k
            if self.covariance_type == "full":
                dof, scale_tril = self._full_predictive(
                    params["cov_chol"][k], kappa_n, nu_n, data_dim
                )
                components.append(
                    MultivariateStudentT(loc=mean, scale_tril=scale_tril, df=dof)
                )
            elif self.covariance_type == "diag":
                var = torch.as_tensor(
                    params["var"][k], dtype=torch.float32, device=self.device
                )
                std = torch.sqrt((kappa_n + 1.0) / kappa_n * var)
                components.append(Independent(StudentT(nu_n, mean, std), 1))
            else:
                raise ValueError(f"Unsupported covariance type: {self.covariance_type}")
        return components

    def _full_predictive(
        self,
        cov_chol: torch.Tensor,
        kappa_n: torch.Tensor,
        nu_n: torch.Tensor,
        data_dim: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Degrees of freedom and scale factor of a full-covariance predictive."""
        dof = nu_n - data_dim + 1.0
        chol = torch.as_tensor(cov_chol, dtype=torch.float32, device=self.device)
        return dof, torch.sqrt((kappa_n + 1.0) / (kappa_n * dof)) * chol
