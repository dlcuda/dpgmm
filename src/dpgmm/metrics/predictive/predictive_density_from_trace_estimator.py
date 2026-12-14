from __future__ import annotations

import os
from typing import Dict, Optional, Sequence, Union

import torch

from dpgmm.metrics.predictive.predictive_density_estimator import (
    PredictiveDensityEstimator,
)
from dpgmm.metrics.predictive.snapshot_predictive import ArrayLike, SnapshotPredictive
from dpgmm.utils import file_system as fs_utils

Trace = Union[str, Dict]


class PredictiveDensityFromTraceEstimator(PredictiveDensityEstimator):
    """
    Posterior predictive density estimated from saved snapshots.

    Works with both full and diagonal covariances. Pass the snapshots kept after
    burn-in, for example every saved snapshot from iteration 50 on.

    Example:
        >>> from glob import glob
        >>> paths = sorted(glob("out/run/cgs_*.pkl"))
        >>> estimator = PredictiveDensityFromTraceEstimator(paths)
        >>> estimator.mean_log_density(test_data)
    """

    def __init__(
        self,
        traces: Union[Trace, Sequence[Trace]],
        include_new_cluster: bool = True,
        prior_params: Optional[Dict[str, ArrayLike]] = None,
        device: torch.device = torch.device("cpu"),
    ):
        """
        Args:
            traces (str | dict | Sequence): A snapshot path or loaded snapshot,
                or a sequence of them.
            include_new_cluster (bool, optional): Whether each state's density
                includes the probability of a new cluster. Defaults to True.
            prior_params (dict, optional): Prior parameters for snapshots that
                do not store them (see `SnapshotPredictive`).
            device (torch.device, optional): Device for the computations.
                Defaults to CPU.

        Raises:
            ValueError: If a snapshot file does not exist.
        """
        if isinstance(traces, (str, dict)):
            traces = [traces]
        states = []
        for trace in traces:
            if isinstance(trace, str):
                if not os.path.exists(trace):
                    raise ValueError(f"Trace file not found: {trace}")
                trace = fs_utils.read_pickle(trace)
            states.append(
                SnapshotPredictive(
                    trace,
                    include_new_cluster=include_new_cluster,
                    prior_params=prior_params,
                    device=device,
                )
            )
        super().__init__(states)
