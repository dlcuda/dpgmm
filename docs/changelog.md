# Changelog

## Unreleased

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

### Added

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
