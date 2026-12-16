import os

import torch

from dpgmm.metrics.cgs_trace import FullCovTraceReader
from dpgmm.metrics.entanglement.entanglement_estimator import EntanglementEstimator


class EntanglementFromTraceEstimator(EntanglementEstimator):
    """
    `EntanglementEstimator` for a full-covariance snapshot saved by ``fit``.
    """

    def __init__(
        self,
        trace_path: str,
        samples_num: int = 2000,
    ):
        """
        Reads the mixture from a snapshot.

        Args:
            trace_path (str): The snapshot to measure, e.g. ``out/cgs_99.pkl``.
            samples_num (int, optional): Number of samples for Monte Carlo DKL
                estimation. Defaults to 2000.

        Raises:
            ValueError: If the trace_path does not exist.
        """
        if not os.path.exists(trace_path):
            raise ValueError(f"Trace file not found: {trace_path}")
        trace_reader = FullCovTraceReader(trace_path)

        joint_distr = trace_reader.prepare_t_student_mixture()
        all_params = [
            trace_reader.prepare_full_cov_t_student_params(k)
            for k in range(trace_reader.clusters_num)
        ]

        means = torch.stack([p.mean for p in all_params])
        cov_chols = torch.stack([p.cov_chol for p in all_params])
        dofs = torch.stack([p.dof for p in all_params])

        weights_np = trace_reader.get_cluster_unnormalized_weights()
        weights = torch.as_tensor(weights_np, dtype=torch.float32, device=means.device)

        super().__init__(
            joint_distr=joint_distr,
            weights=weights,
            means=means,
            cov_chols=cov_chols,
            dofs=dofs,
            samples_num=samples_num,
        )
