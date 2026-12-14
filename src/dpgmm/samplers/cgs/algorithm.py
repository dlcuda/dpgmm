from __future__ import annotations

import math
import os
import os.path as op
import random
import warnings
from abc import ABC, abstractmethod
from typing import Dict, List, Literal, Optional, Set, Tuple, get_args

import numpy as np
import torch
import wandb
from loguru import logger
from scipy import stats
from tqdm import tqdm

from dpgmm.samplers.base import BaseSampler, BaseSamplerFitResult
from dpgmm.samplers.cgs.state import (
    PriorPosteriorParametersKeeper,
    StudentTCalculator,
    TorchCgsSharedComputationsManager,
)
from dpgmm.utils import file_system as fs_utils
from dpgmm.utils.device import resolve_device

InitStrategy = Literal["init_data_stats"]
AlphaUpdate = Literal["sweep", "batch", "fixed"]


class CollapsedGibbsSampler(ABC, BaseSampler):
    """
    Base class of the collapsed Gibbs samplers for Dirichlet process Gaussian
    mixture models.

    Use one of its subclasses, `FullCovarianceCollapsedGibbsSampler` or
    `DiagCovarianceCollapsedGibbsSampler`.
    """

    def __init__(
        self,
        init_strategy: InitStrategy,
        init_clusters_num: Optional[int] = None,
        batch_size: int = 1,
        device: torch.device = torch.device("cpu"),
        **kwargs,
    ) -> None:
        r"""
        Initializes the Collapsed Gibbs Sampler.

        Args:
            init_strategy (InitStrategy): How the prior is set. Only
                ``"init_data_stats"`` is available: the prior mean and scale come
                from the mean and variance of the data.
            init_clusters_num (int): Number of clusters in the random initial
                assignment (at most the number of points). The sampler adds and
                removes clusters as it runs, so the final number can differ. It
                replaces the deprecated ``max_clusters_num``.
            batch_size (int, optional): Number of points reassigned together.
                ``1`` is exact collapsed Gibbs sampling; larger batches are faster
                on a GPU but approximate. Defaults to 1.
            device (torch.device, optional): Device used for sampler tensors.
                Defaults to CPU.
            **kwargs: Additional hyperparameters, including:

                - ``prior_clusters_num`` (float): The prior's expected number of
                  clusters $K_0$, which sets the scale of the prior covariance to
                  the data variance divided by $K_0^{2/D}$. Defaults to
                  $\alpha \log(1 + N / \alpha)$, the expected number of clusters
                  under the Dirichlet process prior, with $\alpha$ the given
                  ``alpha`` or, if none is given, the prior mean $a / b$.

                - ``a`` (float): Shape of the Gamma prior on alpha. Defaults to 1.0.
                - ``b`` (float): Rate of the Gamma prior on alpha. Defaults to 1.0.
                - ``alpha_update`` (str): When alpha is resampled: ``"sweep"``
                  (once per sweep over the data, the default), ``"batch"``
                  (before every mini-batch) or ``"fixed"`` (never).
                - ``alpha`` (float): Initial value of alpha. Required when
                  ``alpha_update`` is ``"fixed"``; otherwise drawn from the prior
                  when not given.
                - ``skip_epochs_logging`` (int): Save a snapshot every this many
                  iterations (the last one is always saved). Defaults to 1.
                - ``skip_epochs_ll_calc`` (int): Compute the log-likelihood every
                  this many iterations. Defaults to 1.
                - ``restore_snapshot_pkl_path`` (str): Path of a ``cgs_<i>.pkl``
                  snapshot to resume from, at iteration ``i + 1``. Defaults to None.
                - ``verbose`` (bool): Whether to log progress. Defaults to True.
        """
        if "max_clusters_num" in kwargs:
            if init_clusters_num is not None:
                raise TypeError(
                    "Pass only init_clusters_num; max_clusters_num is its "
                    "deprecated name."
                )
            warnings.warn(
                "max_clusters_num is deprecated and will be removed; "
                "use init_clusters_num instead.",
                FutureWarning,
                stacklevel=2,
            )
            init_clusters_num = kwargs.pop("max_clusters_num")
        if init_clusters_num is None:
            raise TypeError("init_clusters_num is required")
        if init_clusters_num < 1:
            raise ValueError(
                f"init_clusters_num must be positive, got {init_clusters_num}"
            )

        self.init_strategy = init_strategy
        self.init_clusters_num = int(init_clusters_num)
        self.batch_size = batch_size
        self.device = device

        self.a = float(kwargs.get("a", 1.0))
        self.b = float(kwargs.get("b", 1.0))

        self.alpha_update: AlphaUpdate = kwargs.get("alpha_update", "sweep")
        if self.alpha_update not in get_args(AlphaUpdate):
            raise ValueError(
                f"Unknown alpha_update: {self.alpha_update!r}; "
                f"expected one of {get_args(AlphaUpdate)}"
            )
        alpha = kwargs.get("alpha")
        if alpha is None and self.alpha_update == "fixed":
            raise ValueError('alpha_update="fixed" requires an alpha value')
        if alpha is not None and alpha <= 0:
            raise ValueError(f"alpha must be positive, got {alpha}")
        self._alpha_given = alpha is not None
        self.alpha = float(alpha) if alpha is not None else self.sample_alpha()

        prior_clusters_num = kwargs.get("prior_clusters_num")
        if prior_clusters_num is not None and prior_clusters_num <= 0:
            raise ValueError(
                f"prior_clusters_num must be positive, got {prior_clusters_num}"
            )
        self.prior_clusters_num: Optional[float] = (
            float(prior_clusters_num) if prior_clusters_num is not None else None
        )
        # Prior parameters of the current fit, saved in every snapshot.
        self._prior_params: Optional[Dict[str, torch.Tensor]] = None

        self.skip_epochs_logging = int(kwargs.get("skip_epochs_logging", 1))
        self.skip_epochs_ll_calc = int(kwargs.get("skip_epochs_ll_calc", 1))
        self.restore_snapshot_pkl_path = (
            kwargs.get("restore_snapshot_pkl_path")
            if "restore_snapshot_pkl_path" in kwargs
            else None
        )
        self._wandb_run: wandb.Run | None = None
        self.verbose = bool(kwargs.get("verbose", True))

        self._log(f"Initialized model: {self.print_model()}")

    def _log(self, msg: str) -> None:
        if self.verbose:
            logger.info(msg)

    @abstractmethod
    def posterior_params_names(self) -> list[str]:
        """
        Retrieves the names of the posterior parameters being tracked.

        Returns:
            list[str]: A list of parameter name strings.
        """
        pass

    @abstractmethod
    def compute_prior_params(
        self, data: torch.Tensor, prior_clusters_num: float
    ) -> Dict[str, torch.Tensor]:
        """
        Computes the prior parameters for the model based on the data.

        Args:
            data (torch.Tensor): The input dataset.
            prior_clusters_num (float): The prior's expected number of clusters $K_0$.

        Returns:
            Dict[str, torch.Tensor]: A dictionary mapping parameter names to their prior tensors.
        """
        pass

    @abstractmethod
    def initialize_params_for_cluster(
        self, cluster_data: torch.Tensor, prior_params: Dict[str, torch.Tensor]
    ) -> Dict[str, torch.Tensor]:
        """
        Initializes parameter tensors for a specific cluster based on assigned data points.

        Args:
            cluster_data (torch.Tensor): The data points currently assigned to the cluster.
            prior_params (Dict[str, torch.Tensor]): The computed prior parameters.

        Returns:
            Dict[str, torch.Tensor]: A dictionary mapping parameter names to their
                initialized cluster-specific tensors.
        """
        pass

    @abstractmethod
    def get_t_student_calc(self, data_dim: int) -> StudentTCalculator:
        """
        Provides the calculator instance responsible for Student-t probability computations.

        Returns:
            StudentTCalculator: An initialized calculator instance.
        """
        pass

    @abstractmethod
    def get_params_keeper(
        self, data_dim: int, init_values: Dict[str, torch.Tensor], components_num: int
    ) -> PriorPosteriorParametersKeeper:
        """
        Provides the state keeper instance managing prior and posterior parameter tensors.

        Args:
            data_dim (int): Dimensionality of the data.
            init_values (Dict[str, torch.Tensor]): Initial parameter values.
            components_num (int): Number of mixture components.

        Returns:
            PriorPosteriorParametersKeeper: An initialized parameter keeper.
        """
        pass

    @abstractmethod
    def data_log_likelihood(
        self,
        cluster_assignment: List[Set[int]],
        data: torch.Tensor,
        cluster_params: Dict[str, List[torch.Tensor]],
    ) -> float:
        """
        Calculates the log-likelihood of the data given the current cluster assignments
        and parameters.

        Args:
            cluster_assignment (List[Set[int]]): Sets of data indices assigned to each cluster.
            data (torch.Tensor): The input dataset.
            cluster_params (Dict[str, List[torch.Tensor]]): Current parameter values per cluster.

        Returns:
            float: The calculated log-likelihood.
        """
        pass

    @staticmethod
    def get_examples_assignment(cluster_assignment: List[Set[int]]) -> List[int]:
        """
        Converts a list of cluster sets into a flat list of cluster indices for each data point.

        Args:
            cluster_assignment (List[Set[int]]): A list where each element is a set of
                data point indices assigned to that cluster index.

        Returns:
            List[int]: A list where the value at index `i` is the cluster assignment for data point `i`.
        """
        from itertools import chain

        n_points = len(list(chain.from_iterable(cluster_assignment)))
        examples_assignment = [0] * n_points

        for cluster_idx, examples in enumerate(cluster_assignment):
            for ex in examples:
                examples_assignment[ex] = cluster_idx

        return examples_assignment

    def get_initial_assignment(
        self, data: np.ndarray
    ) -> Tuple[List[Set[int]], List[int]]:
        """
        Generates a random initial assignment of data points to clusters.

        Args:
            data (np.ndarray): The input dataset.

        Returns:
            Tuple[List[Set[int]], List[int]]: A tuple containing the clustered sets of indices,
                and the flat mapping of data points to cluster indices.
        """
        clusters_num = min(data.shape[0], self.init_clusters_num)
        init = np.random.randint(0, clusters_num, size=(data.shape[0],))
        clusters_examples: Dict[np.long, Set[int]] = {}
        for example_idx, example_cluster in enumerate(init):
            if example_cluster in clusters_examples:
                clusters_examples[example_cluster].add(example_idx)
            else:
                clusters_examples[example_cluster] = {example_idx}

        cluster_assignment = list(clusters_examples.values())
        examples_assignment = self.get_examples_assignment(cluster_assignment)

        return cluster_assignment, examples_assignment

    def create_computations_manager(
        self,
        data: torch.Tensor,
        clusters_params: dict[str, List[torch.Tensor]],
        batch_size: int,
    ) -> TorchCgsSharedComputationsManager:
        """
        Initializes the manager responsible for batched torch computations during sampling.

        Args:
            data (torch.Tensor): The input dataset.
            clusters_params (dict[str, List[torch.Tensor]]): Current parameter values.
            batch_size (int): The number of data points processed per iteration.

        Returns:
            TorchCgsSharedComputationsManager: An instance managing the vectorized
                sampling logic.
        """
        components_num = len(list(clusters_params.values())[0])
        clusters_params_stacked = {
            k: torch.stack(v).to(dtype=torch.float32) if isinstance(v, list) else v
            for k, v in clusters_params.items()
        }
        prior_params = self.compute_prior_params(
            data, self.get_prior_clusters_num(data.shape[0])
        )
        self._prior_params = {
            name: value.detach().cpu() for name, value in prior_params.items()
        }
        init_values = {**prior_params, **clusters_params_stacked}
        params_keeper = self.get_params_keeper(
            data.shape[1], init_values, components_num
        )
        calculator = self.get_t_student_calc(data_dim=data.shape[1])
        return TorchCgsSharedComputationsManager(
            data, components_num, params_keeper, calculator, batch_size
        )

    def fit(
        self,
        iterations_num: int,
        data: torch.Tensor,
        out_dir: str | None = None,
    ) -> BaseSamplerFitResult:
        """
        Executes the main Collapsed Gibbs Sampling loop to fit the model to the data.

        Each iteration is one full sweep over the data. Alpha is resampled once
        at the start of every sweep, before every mini-batch, or never, depending
        on `alpha_update`.

        Args:
            iterations_num (int): Index of the last iteration plus one. A run
                resumed from snapshot ``i`` performs ``iterations_num - i - 1``
                iterations.
            data (torch.Tensor): Data of shape (N, D), on the sampler's device.
            out_dir (str | None, optional): Directory for ``cgs_<i>.pkl``
                snapshots; created if missing. Defaults to None (no snapshots).

        Returns:
            BaseSamplerFitResult: A dictionary with the final ``cluster_params``,
            ``cluster_assignment`` and ``alpha``.
        """
        if data.device != self.device:
            raise ValueError(
                f"Data is on device {data.device}, but sampler is set to {self.device}. "
                "Please move the sampler to the correct device using .to(device) before calling fit."
            )
        if out_dir is not None:
            fs_utils.create_dir_if_not_exists(out_dir)
        self._init_wandb()

        (
            init_iter,
            ass_ll,
            curr_alpha,
            cluster_assignment,
            examples_assignment,
            cluster_params,
        ) = self._initialize_fit_state(data, data.detach().cpu().numpy())
        if self.alpha_update == "fixed":
            # The configured value wins over one restored from a snapshot.
            curr_alpha = self.alpha
        n_points = data.shape[0]
        computations_manager = self.create_computations_manager(
            data, cluster_params, self.batch_size
        )

        self._log("Instantiated computations manager")
        ex_permutation = list(range(data.shape[0]))
        res: dict[str, list[torch.Tensor]] = {}

        for iter_num in range(init_iter, iterations_num):
            if self.alpha_update == "sweep":
                curr_alpha = self.update_alpha(
                    curr_alpha, n_points, len(cluster_assignment)
                )
            if iter_num % self.skip_epochs_ll_calc == 0:
                ass_ll = self.data_log_likelihood(
                    cluster_assignment, data, cluster_params
                )
                self._log(
                    "Started %d epoch, current clusters number: %d, assignment ll: %.2f, "
                    "curr-alpha: %.2f"
                    % (iter_num, len(cluster_assignment), ass_ll, curr_alpha)
                )

                if self._wandb_run is not None:
                    self._wandb_run.log(
                        {
                            "log_likelihood": ass_ll,
                            "num_clusters": len(cluster_assignment),
                            "alpha": curr_alpha,
                        },
                        step=iter_num,
                    )

            progress_bar = tqdm(
                range(0, n_points, self.batch_size),
                disable=not self.verbose,
            )
            for start_batch_index in progress_bar:
                if self.alpha_update == "batch":
                    curr_alpha = self.update_alpha(
                        curr_alpha, n_points, len(cluster_assignment)
                    )
                data_point_indices = ex_permutation[
                    start_batch_index : start_batch_index + self.batch_size
                ]
                cluster_counts_before_removal = [
                    len(cluster_examples) for cluster_examples in cluster_assignment
                ]
                data_batch_clusters, clusters_batch_removed = (
                    self.remove_assignment_for_batch(
                        data_point_indices, cluster_assignment, examples_assignment
                    )
                )
                # At last data point, fetch current means and covariances for clusters
                return_curr_params = data_point_indices[-1] == ex_permutation[-1]
                curr_cluster_counts = [
                    len(cluster_examples) for cluster_examples in cluster_assignment
                ]

                res = computations_manager.sample_clusters_for_data_batch(
                    data_point_indices,
                    data_batch_clusters,
                    clusters_batch_removed,
                    cluster_counts_before_removal,
                    curr_cluster_counts,
                    curr_alpha,
                    return_curr_params=return_curr_params,
                )

                self._update_assignments_from_batch(
                    res["sampled_clusters"],
                    data_point_indices,
                    cluster_assignment,
                    examples_assignment,
                )

                progress_bar.set_description(f"Epoch: {iter_num}")
                progress_bar.set_postfix(
                    clusters_num=len(cluster_assignment), alpha=curr_alpha
                )

            cluster_params = {
                p_name: res[p_name] for p_name in self.posterior_params_names()
            }
            save_model_cond = (iter_num % self.skip_epochs_logging == 0) or (
                iter_num == iterations_num - 1
            )
            if out_dir is not None and save_model_cond:
                self.save_model(
                    out_dir,
                    cluster_params,
                    cluster_assignment,
                    data,
                    iter_num,
                    curr_alpha,
                    ass_ll,
                )
                self._log("Saved model from iteration: %d" % iter_num)

            random.shuffle(ex_permutation)

        if self._wandb_run is not None:
            self._wandb_run.finish()
            self._wandb_run = None

        return {
            "cluster_params": cluster_params,
            "cluster_assignment": cluster_assignment,
            "alpha": curr_alpha,
        }

    def _initialize_fit_state(
        self, data: torch.Tensor, data_np: np.ndarray
    ) -> Tuple[
        int, float, float, List[Set[int]], List[int], Dict[str, List[torch.Tensor]]
    ]:
        """
        Extracted method to handle initialization logic for the fit loop.

        Args:
            data (torch.Tensor): Dataset tensor.
            data_np (np.ndarray): Dataset numpy array.

        Returns:
            Tuple: Contains the initial iteration index, log-likelihood, alpha,
                cluster assignment sets, flat example assignments, and initial cluster parameters.
        """
        ass_ll = 0.0
        if self.restore_snapshot_pkl_path is not None:
            snapshot = fs_utils.read_pickle(self.restore_snapshot_pkl_path)
            curr_alpha, ass_ll = snapshot["alpha"], snapshot["ass_ll"]
            cluster_assignment = snapshot["cluster_assignment"]
            components_num = len(cluster_assignment)
            examples_assignment = self.get_examples_assignment(cluster_assignment)
            cluster_params = snapshot["cluster_params"]
            self._log(
                "Restored params from snapshot path: %s, clusters num: %d"
                % (self.restore_snapshot_pkl_path, components_num)
            )
            init_iter = (
                int(
                    op.splitext(op.basename(self.restore_snapshot_pkl_path))[0].split(
                        "_"
                    )[-1]
                )
                + 1
            )
        else:
            # cluster_assignment = (cluster_id -> example_id[])[]
            # examples_assignment = (example_id -> cluster_id)[]
            cluster_assignment, examples_assignment = self.get_initial_assignment(
                data_np
            )
            components_num = len(cluster_assignment)
            curr_alpha = self.alpha
            prior_params = self.compute_prior_params(
                data, self.get_prior_clusters_num(data.shape[0])
            )
            cluster_params = self.assign_initial_params(
                cluster_assignment, data, prior_params
            )
            init_iter = 0
            self._log("Initialized params for first assignment")
            self._log("Chosen first assignment, clusters num: %d" % components_num)

        return (
            init_iter,
            ass_ll,
            curr_alpha,
            cluster_assignment,
            examples_assignment,
            cluster_params,
        )

    def _update_assignments_from_batch(
        self,
        sampled_z_indices: List[torch.Tensor],
        data_point_indices: List[int],
        cluster_assignment: List[Set[int]],
        examples_assignment: List[int],
    ) -> None:
        """
        Extracted method to handle updating data point assignments after a batch is sampled.

        Args:
            sampled_z_indices (List[torch.Tensor]): The newly sampled cluster indices.
            data_point_indices (List[int]): The indices of the processed data points.
            cluster_assignment (List[Set[int]]): The sets mapping clusters to data points.
            examples_assignment (List[int]): The flat mapping of data points to clusters.
        """
        new_cluster_index = len(cluster_assignment)
        z_indices = [
            min(new_cluster_index, int(z_indx.item())) for z_indx in sampled_z_indices
        ]

        for z_indx, data_point_indx in zip(z_indices, data_point_indices):
            if z_indx == new_cluster_index:
                if len(cluster_assignment) == new_cluster_index:
                    cluster_assignment.append({data_point_indx})
                else:
                    cluster_assignment[z_indx].add(data_point_indx)
            else:
                cluster_assignment[z_indx].add(data_point_indx)

            examples_assignment[data_point_indx] = z_indx

    def remove_assignment_for_batch(
        self,
        data_point_indices: List[int],
        cluster_assignment: List[Set[int]],
        examples_assignment: List[int],
    ) -> Tuple[List[int], Dict[int, bool]]:
        """
        Removes a batch of data points from their current clusters to prepare for resampling.

        Args:
            data_point_indices (List[int]): Indices of data points in the current batch.
            cluster_assignment (List[Set[int]]): Current cluster mapping sets.
            examples_assignment (List[int]): Current flat assignment list.

        Returns:
            Tuple[List[int], Dict[int, bool]]: A list of the previous cluster indices for the batch,
                and a dictionary indicating whether a cluster became empty and was removed.
        """
        # In clusters_removed we wanna store info if cluster was removed
        batch_clusters: List[int] = []
        clusters_removed: Dict[int, bool] = {}

        for _, data_point_index in enumerate(data_point_indices):
            data_point_cluster, cluster_removed_after_data_point = (
                self.get_data_point_cluster(
                    data_point_index, cluster_assignment, examples_assignment
                )
            )
            batch_clusters.append(data_point_cluster)
            clusters_removed[data_point_cluster] = cluster_removed_after_data_point

        clusters_to_remove = set(
            [
                cluster
                for cluster, cluster_to_remove in clusters_removed.items()
                if cluster_to_remove
            ]
        )
        self.remove_clusters(
            clusters_to_remove, cluster_assignment, examples_assignment
        )
        return batch_clusters, clusters_removed

    def get_data_point_cluster(
        self,
        data_point_indx: int,
        cluster_assignment: List[Set[int]],
        examples_assignment: List[int],
    ) -> Tuple[int, bool]:
        """
        Retrieves a data point's current cluster and removes it from that cluster.

        Args:
            data_point_indx (int): The index of the data point.
            cluster_assignment (List[Set[int]]): The current cluster assignment sets.
            examples_assignment (List[int]): The current flat assignment list.

        Returns:
            Tuple[int, bool]: The cluster index the data point belonged to, and a boolean
                flag indicating if removing the point left the cluster empty.
        """
        data_point_cluster = examples_assignment[data_point_indx]
        cluster_assignment[data_point_cluster].remove(data_point_indx)

        # not necessary, but for the sake of clarity
        examples_assignment[data_point_indx] = -1

        if len(cluster_assignment[data_point_cluster]) == 0:
            return data_point_cluster, True

        return data_point_cluster, False

    @staticmethod
    def remove_clusters(
        clusters_to_remove: Set[int],
        cluster_assignment: List[Set[int]],
        examples_assignment: List[int],
    ):
        """
        Removes empty clusters from the state and re-indexes the remaining clusters.

        Args:
            clusters_to_remove (Set[int]): A set of cluster indices to delete.
            cluster_assignment (List[Set[int]]): The cluster assignment mapping sets.
            examples_assignment (List[int]): The flat assignment list to be updated.
        """
        new_cluster_assignment = [
            ass
            for index, ass in enumerate(cluster_assignment)
            if index not in clusters_to_remove
        ]
        cluster_assignment.clear()

        for cluster_idx, cluster_examples in enumerate(new_cluster_assignment):
            cluster_assignment.append(cluster_examples)
            for ex in cluster_examples:
                examples_assignment[ex] = cluster_idx

    def assign_initial_params(
        self,
        assignment: List[Set[int]],
        data: torch.Tensor,
        prior_params: Dict[str, torch.Tensor],
    ) -> Dict[str, List[torch.Tensor]]:
        """
        Initializes cluster parameters for all clusters based on an initial assignment.

        Args:
            assignment (List[Set[int]]): The initial cluster assignments.
            data (torch.Tensor): The dataset.
            prior_params (Dict[str, torch.Tensor]): The baseline prior parameters.

        Returns:
            Dict[str, List[torch.Tensor]]: The initialized parameters grouped by parameter name.
        """
        clusters_params: Dict[str, List[torch.Tensor]] = {
            p_name: [] for p_name in self.posterior_params_names()
        }
        for examples in assignment:
            cluster_data = data[list(examples), :]
            cluster_params = self.initialize_params_for_cluster(
                cluster_data, prior_params
            )
            for p_name, p_val in cluster_params.items():
                clusters_params[p_name].append(p_val.to(dtype=data.dtype))

        return clusters_params

    def get_prior_clusters_num(self, n_points: int) -> float:
        r"""
        Returns the prior's expected number of clusters $K_0$, which sets the
        scale of the prior covariance.

        Unless ``prior_clusters_num`` was given, this is the expected number of
        clusters of $n$ points under the Dirichlet process prior,
        $\alpha \log(1 + n / \alpha)$, as in Jamroż et al. (2020). It uses the
        given ``alpha``, or the prior mean $a / b$ when alpha is learned and no
        starting value was given, and is at least 1.

        Args:
            n_points (int): The number of data points $n$.

        Returns:
            float: $K_0$.
        """
        if self.prior_clusters_num is not None:
            return self.prior_clusters_num
        alpha = self.alpha if self._alpha_given else self.a / self.b
        return max(1.0, alpha * math.log1p(n_points / alpha))

    def sample_alpha(self) -> float:
        """
        Samples an initial value for the concentration parameter alpha from its
        Gamma(a, b) prior, where b is the rate.

        Returns:
            float: A sampled value for alpha.
        """
        return float(stats.gamma.rvs(self.a, scale=1.0 / self.b))

    def update_alpha(self, old_alpha: float, n_points: int, k: int) -> float:
        """
        Updates the concentration parameter alpha using auxiliary variable sampling.

        This is the Escobar & West (1995) update for a Gamma(a, b) prior, written
        with two auxiliary variables as in Teh et al. (2006), "Hierarchical
        Dirichlet Processes", Appendix A, eqs. (47)-(49), for a single group
        (J = 1, with k clusters and n points).

        Args:
            old_alpha (float): The current value of alpha.
            n_points (int): The total number of data points.
            k (int): The current number of active clusters.

        Returns:
            float: The newly sampled value for alpha.
        """
        s = stats.bernoulli.rvs(n_points / (n_points + old_alpha))  # eq. (49)
        w = stats.beta.rvs(old_alpha + 1.0, n_points)  # eq. (48)
        # eq. (47): Gamma with shape a + k - s and rate b - log(w)
        return float(np.random.gamma(self.a + k - s, 1.0 / (self.b - np.log(w))))

    def save_model(
        self,
        out_dir,
        cluster_params,
        cluster_assignment,
        data,
        it_index,
        curr_alpha,
        ll,
    ):
        """
        Serializes and saves the current model state to disk.

        Args:
            out_dir (str): Directory where the snapshot should be saved.
            cluster_params (dict): The current cluster parameters.
            cluster_assignment (list): The current mapping of points to clusters.
            data (torch.Tensor): The input dataset (saved only on iteration 0).
            it_index (int): The current iteration index.
            curr_alpha (float): The current value of alpha.
            ll (float): The current log-likelihood of the assignment.
        """
        obj = {
            "cluster_assignment": cluster_assignment,
            "cluster_params": cluster_params,
            "init_strategy": self.init_strategy,
            "alpha": curr_alpha,
            "ass_ll": ll,
            "prior_params": self._prior_params,
        }
        try:
            if it_index == 0:
                obj.update({"data": data})
            fs_utils.write_pickle(obj, op.join(out_dir, "cgs_%d.pkl" % it_index))
        except Exception as e:
            logger.error(e)

    def _wandb_config(self) -> dict:
        return {
            "init_strategy": self.init_strategy,
            "init_clusters_num": self.init_clusters_num,
            "prior_clusters_num": self.prior_clusters_num,
            "batch_size": self.batch_size,
            "a": self.a,
            "b": self.b,
            "alpha_init": self.alpha,
            "alpha_update": self.alpha_update,
            "device": str(self.device),
        }

    def _init_wandb(self) -> None:
        if wandb.api.api_key is None:
            self._log("W&B API key not found, skipping W&B tracking.")
            return
        self._wandb_run = wandb.init(
            entity=os.environ.get("WANDB_ENTITY"),
            project=os.environ.get("WANDB_PROJECT", "dpgmm"),
            name=os.environ.get("WANDB_RUN_NAME"),
            config=self._wandb_config(),
            settings=wandb.Settings(silent=not self.verbose),
        )
        if self._wandb_run is not None:
            self._log(f"W&B run initialised: {self._wandb_run.url}")

    def print_model(self) -> str:
        """
        Formats the model's initialization parameters as a readable string.

        Returns:
            str: A formatted string representing the model setup.
        """
        return (
            f"CollapsedGibbsSampler(init_strategy={self.init_strategy}, "
            f"init_clusters_num={self.init_clusters_num}, "
            f"prior_clusters_num={self.prior_clusters_num}, "
            f"batch_size={self.batch_size}, "
            f"a={self.a}, b={self.b}, "
            f"alpha={self.alpha}, alpha_update={self.alpha_update}, "
            f"skip_epochs_logging={self.skip_epochs_logging}, "
            f"skip_epochs_ll_calc={self.skip_epochs_ll_calc}, "
            f"restore_snapshot_pkl_path={self.restore_snapshot_pkl_path})"
        )

    @property
    def device(self) -> torch.device:
        """The device the sampler's tensors live on, always with an explicit index."""
        return self._device

    @device.setter
    def device(self, device: torch.device) -> None:
        # A bare "cuda" would never equal the "cuda:0" that data tensors report.
        self._device = resolve_device(device)

    def to(self, device: torch.device) -> CollapsedGibbsSampler:
        """
        Moves the sampler to another device. Call it before `fit` when the data
        lives on a different device.

        Args:
            device (torch.device): The target device.

        Returns:
            The sampler itself, so calls can be chained.
        """
        self.device = device
        return self
