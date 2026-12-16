import warnings
from typing import Optional, Union

import numpy as np
import torch
import torch.distributions as dist
from loguru import logger
from torch import Tensor


class ComplexityEstimator:
    r"""
    Estimates the relative entropy of a mixture with respect to a Gaussian
    baseline: the complexity measure of Jamroż, Kurdziel and Opala (2020), eq. 7.

    The baseline is the maximum-entropy distribution with the data's mean and
    per-dimension variance, $m = \mathcal{N}(\bar x, \operatorname{diag}(s^2))$,
    with maximum-likelihood estimates $\bar x$ and $s^2$. The estimates are
    averages of the log-density ratio $\log p(y) - \log m(y)$ of the mixture $p$
    and $m$.
    """

    def __init__(
        self,
        mixture_distr: dist.Distribution,
        data: Tensor,
        clusters_num: Optional[int] = None,
        samples_num: int = 2000,
    ):
        """
        Initializes the ComplexityEstimator.

        Args:
            mixture_distr (dist.Distribution): The mixture to measure, e.g. from
                `FullCovTraceReader.prepare_t_student_mixture`.
            data (Tensor): The data of shape (N, D), which defines the baseline.
            clusters_num (int, optional): Deprecated and ignored. The baseline does
                not depend on the number of clusters.
            samples_num (int, optional): Number of Monte Carlo samples.
                Defaults to 2000.
        """
        if clusters_num is not None:
            warnings.warn(
                "clusters_num is ignored and will be removed: the baseline "
                "distribution does not depend on the number of clusters.",
                DeprecationWarning,
                stacklevel=2,
            )
        self.samples_num = samples_num
        self.device = data.device
        self.data = data
        self.t_student_mixture = mixture_distr
        self.mvn_diag_distr = self.__get_invariant_distr()

    def estimate_entropy_with_sampling(self) -> float:
        r"""
        Averages the log-density ratio over points sampled from the mixture,
        which estimates the relative entropy $\mathrm{KL}(p \,\|\, m)$.

        Returns:
            float: The estimate.
        """
        sampled_points = self.sample_points_from_mixture()
        log_probs_val = self.estimate_entropy(sampled_points).item()
        logger.info("Computed mean of log probs for samples, val = %.3f", log_probs_val)
        return log_probs_val

    def estimate_entropy_on_data(self, data: Union[np.ndarray, Tensor]) -> float:
        """
        Averages the log-density ratio over the given points.

        Args:
            data (np.ndarray | Tensor): Points of shape (N, D).

        Returns:
            float: The estimate.
        """
        target_data = torch.as_tensor(data, dtype=torch.float32, device=self.device)
        log_probs_val = self.estimate_entropy(target_data).item()
        logger.info(
            "Computed mean of log probs on provided data, val = %.3f", log_probs_val
        )
        return log_probs_val

    def sample_points_from_mixture(self) -> Tensor:
        """
        Generates random samples from the target Student-t mixture distribution.

        Returns:
            Tensor: A tensor of sampled points of shape (samples_num, D).
        """
        samples_generated = self.t_student_mixture.sample((self.samples_num,))
        samples_generated = samples_generated.to(self.device)

        logger.info(
            "Finished sampling points, returning array of shape: %s",
            str(samples_generated.shape),
        )
        return samples_generated

    def estimate_entropy(self, samples_t: Tensor) -> Tensor:
        r"""
        Averages the log-density ratio $\log p(y) - \log m(y)$ over the given points.

        Args:
            samples_t (Tensor): The points at which to evaluate the log probabilities.

        Returns:
            Tensor: A scalar tensor representing the mean log probability difference.
        """
        samples_t = samples_t.to(self.device)
        log_probs_mixture = self.t_student_mixture.log_prob(samples_t).view(-1)
        log_probs_mvn = self.mvn_diag_distr.log_prob(samples_t).view(-1)

        return torch.mean(log_probs_mixture - log_probs_mvn)

    def __get_invariant_distr(self) -> dist.Independent:
        """
        Constructs the baseline: a Gaussian with the data's mean and diagonal
        covariance, both maximum-likelihood estimates.

        Returns:
            dist.Independent: The baseline distribution.
        """
        logger.info(
            "Creating diagonal MVN distribution from data shape: %s",
            str(tuple(self.data.shape)),
        )

        data_mean = torch.mean(self.data, dim=0)
        data_std = torch.std(self.data, dim=0, correction=0)

        return dist.Independent(dist.Normal(loc=data_mean, scale=data_std), 1)
