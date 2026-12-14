# Snapshots and resuming

## Saving snapshots

Pass `out_dir` to `fit` to save the state of the chain as it runs. The
directory is created if it does not exist.

```python
sampler = FullCovarianceCollapsedGibbsSampler(
    init_strategy="init_data_stats",
    init_clusters_num=10,
    skip_epochs_logging=5,  # save every 5th iteration
)
sampler.fit(iterations_num=25, data=data, out_dir="out/run")
```

Snapshots are named `cgs_<i>.pkl` after their iteration. With
`skip_epochs_logging=5` this run writes `cgs_0.pkl`, `cgs_5.pkl`, …, `cgs_20.pkl`
and, because the last iteration is always saved, `cgs_24.pkl`.

Each snapshot is a pickled dictionary:

:::{list-table}
:header-rows: 1
:widths: 28 72

* - Key
  - Content
* - `cluster_assignment`
  - One set of point indices per cluster.
* - `cluster_params`
  - The clusters' posterior parameters, as in the result of `fit`.
* - `alpha`
  - The concentration at that iteration.
* - `ass_ll`
  - The assignment log-likelihood (see [](tracking.md#logged-metrics)).
* - `init_strategy`
  - The `init_strategy` of the sampler.
* - `prior_params`
  - The prior's mean and scale (`mean_0` with `cov_chol_0` or `var_0`), used
    for the probability of a new cluster in the predictive density.
* - `data`
  - The data. Only in `cgs_0.pkl`, to keep the other snapshots small.
:::

Read one with `dpgmm.utils.file_system.read_pickle`. Snapshots are also the
input of the [metrics](metrics.md).

## Scoring data with the posterior predictive density

The predictive density averages the densities of several saved states, so it
reflects the uncertainty of the chain rather than only its last state. Drop the
burn-in snapshots and score held-out data:

```python
from dpgmm.metrics import PredictiveDensityFromTraceEstimator

paths = [f"out/run/cgs_{i}.pkl" for i in range(10, 25, 5)]
estimator = PredictiveDensityFromTraceEstimator(paths)
estimator.mean_log_density(test_data)  # nats per point; higher is better
```

`log_density` returns the value for every point. For a single snapshot and
`include_new_cluster=False`, the result equals `DPGMM.density`.

## Resuming a run

To continue a chain, create a sampler with `restore_snapshot_pkl_path` pointing
to a snapshot **file** and call `fit` with the same data:

```python
sampler = FullCovarianceCollapsedGibbsSampler(
    init_strategy="init_data_stats",
    init_clusters_num=10,
    restore_snapshot_pkl_path="out/run/cgs_24.pkl",
)
result = sampler.fit(iterations_num=50, data=data, out_dir="out/run")
```

The sampler restores the assignment, the cluster parameters and $\alpha$, and
continues at iteration 25. `iterations_num` is the index of the last iteration
plus one, so this call runs iterations 25 to 49.

### What a snapshot does not record

- **Data order.** `cluster_assignment` holds row indices into the data passed
  to `fit`. Resume with the same rows in the same order.
- **Sampler settings.** On resume the prior is rebuilt from the data and the
  sampler's arguments, not read from the snapshot. Pass the same covariance
  type, prior settings (for example `prior_clusters_num`), `batch_size`,
  `alpha_update` schedule, device and `cholesky_backend` as in the original
  run, and keep a record of them next to the snapshots.
- **Random state.** The random number generator state and the current scan
  permutation are not saved. A resumed run starts again from the data order
  and can follow a different path from an uninterrupted run of the same
  length.
- **Device.** Snapshots keep tensors on the device they were saved from, so a
  snapshot written on a GPU needs a CUDA-enabled PyTorch to load.

:::{warning}
Snapshots are pickle files. Only load snapshots that you trust: unpickling a
file can run arbitrary code.
:::
