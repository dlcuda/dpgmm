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
* - `data`
  - The data. Only in `cgs_0.pkl`, to keep the other snapshots small.
:::

Read one with `dpgmm.utils.file_system.read_pickle`. Snapshots are also the
input of the metrics in [`dpgmm.metrics`](../api/metrics.md).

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

:::{warning}
Snapshots are pickle files. Only load snapshots that you trust: unpickling a
file can run arbitrary code.
:::
