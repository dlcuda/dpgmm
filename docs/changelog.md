# Changelog

## Unreleased

### Fixed

- A sampler created with `device="cuda"` (as returned by
  `dpgmm.utils.device.get_device`) rejected its own data in `fit`, because CUDA
  tensors report `cuda:0` and `torch.device("cuda") != torch.device("cuda:0")`.
  Samplers now resolve the device index when the device is set.

### Added

- `PredictiveDensityFromTraceEstimator` estimates the posterior predictive
  density from saved snapshots, averaging the densities of several states of
  the chain. Its `mean_log_density` scores held-out or fitting points in nats
  per point. Unlike `DPGMM.density`, it includes the probability of a new
  cluster by default.
- Snapshots store the prior parameters under `prior_params`.

## 1.0.0

### Fixed

- `EntanglementEstimator` used the diagonal of the Cholesky factor as the scale
  of the marginals, and `calculate_symmetric_dkl` inverted the log-ratio instead
  of negating it. Both estimates are now correct.
- `ComplexityEstimator` divided the variance of its baseline Gaussian by
  $K^{2/D}$, which inflated the relative entropy. The baseline now has the
  data's maximum-likelihood variance, as in Jamroż et al. (2020), and the
  `clusters_num` argument is removed. `samples_num` is keyword-only.
- `DiagCovTraceReader.prepare_t_student_mixture` passed variances where standard
  deviations were expected.
- Mixtures from `FullCovTraceReader.prepare_t_student_mixture` return one
  log-density per point.
- `MultivariateStudentT.log_prob` lost precision for large degrees of freedom,
  which biased the entanglement of large clusters.

## 0.3.0

### Fixed

- The concentration $\alpha$ is now sampled from its exact conditional. The
  Gamma shape was $a + k - 1 + s$ instead of $a + k - s$, which biased $\alpha$
  upwards (see [the concentration parameter](guide/concentration.md)).
- The Triton Cholesky update kernel had a race condition and used approximate
  square roots and divisions. It now matches PyTorch to `float32` precision.
- Sampling from the inverse-Wishart distribution, used for the assignment
  log-likelihood, is numerically stable.
- `DPGMM.density` and `DPGMM.soft_cluster` used the Normal-inverse-Wishart scale
  matrix as the covariance, which made every cluster far too wide. They now use
  the clusters' posterior predictive Student-t distributions.
- `fit` creates `out_dir` if it does not exist. Before, snapshots were silently
  not saved.
- Importing `dpgmm.visualisation` before `dpgmm.datasets` no longer fails with
  a circular import.

### Changed

- `max_clusters_num` is renamed to `init_clusters_num`; the old name still
  works but warns. It now sets only the random initial assignment.
- The prior scale no longer depends on the initial assignment. Its $K_0$ is the
  prior expected number of clusters, $\alpha \log(1 + N / \alpha)$, as in
  Jamroż et al. (2020), and is the same when resuming from a snapshot (before,
  it was the snapshot's number of clusters). **Results differ from 0.2.0.**

### Added

- `prior_clusters_num` sets $K_0$ of the prior scale directly.
- `alpha_update` chooses when $\alpha$ is resampled: once per sweep (the
  default), before every mini-batch, or never.
- `cholesky_backend` chooses the implementation of the Cholesky updates.
- `DPGMM` can be imported from the top-level package: `from dpgmm import DPGMM`.
- `DPGMM.result` gives the raw result of the last `fit`.
- This documentation site.

### Removed

- The experimental Triton Cholesky kernels other than the default one.

## 0.2.0

- `DPGMM`, a high-level model with `fit`, `cluster`, `soft_cluster` and `density`.
- Samplers take a `device` argument.
- Weights & Biases tracking, and a `verbose` option to silence logging.
- `fit` returns the last sampled $\alpha$ instead of the initial one.

## 0.1.0

First release: full- and diagonal-covariance collapsed Gibbs samplers with
Triton kernels, synthetic data, metrics and plots.
