# Metrics

```{eval-rst}
.. currentmodule:: dpgmm.metrics
```

Complexity, entanglement and posterior predictive density of a fitted mixture,
and readers that turn snapshots into `torch.distributions` mixtures. See
[](../guide/metrics.md).

```{eval-rst}
.. autosummary::
   :nosignatures:

   ComplexityFromTraceEstimator
   EntanglementFromTraceEstimator
   PredictiveDensityFromTraceEstimator
   ComplexityEstimator
   EntanglementEstimator
   PredictiveDensityEstimator
   SnapshotPredictive
   FullCovTraceReader
   DiagCovTraceReader
```

## From snapshots

```{eval-rst}
.. autoclass:: ComplexityFromTraceEstimator
   :members: estimate_entropy_with_sampling, estimate_entropy_on_data

.. autoclass:: EntanglementFromTraceEstimator
   :members: calculate_joint_and_prod_dkl, calculate_symmetric_dkl

.. autoclass:: PredictiveDensityFromTraceEstimator
   :members: mean_log_density, log_density
```

## From distributions

```{eval-rst}
.. autoclass:: ComplexityEstimator
   :members: estimate_entropy_with_sampling, estimate_entropy_on_data, estimate_entropy, sample_points_from_mixture

.. autoclass:: EntanglementEstimator
   :members: calculate_joint_and_prod_dkl, calculate_symmetric_dkl, pq_ratio_for_samples

.. autoclass:: PredictiveDensityEstimator
   :members: mean_log_density, log_density

.. autoclass:: SnapshotPredictive
   :members: log_prob
```

## Snapshot readers

```{eval-rst}
.. autoclass:: FullCovTraceReader
   :members: prepare_t_student_mixture, prepare_full_cov_t_student_params, get_cluster_unnormalized_weights

.. autoclass:: DiagCovTraceReader
   :members: prepare_t_student_mixture, prepare_diag_cov_t_student_params, get_cluster_unnormalized_weights
```
