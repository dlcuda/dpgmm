<p align="center">
  <img src="https://raw.githubusercontent.com/dlcuda/dpgmm/main/docs/_static/logo.svg" alt="dpgmm logo" width="120">
</p>

<h1 align="center">dpgmm</h1>

**dpgmm** is a library for Bayesian density estimation with Dirichlet process Gaussian mixture models (`DPGMM`). It fits the mixture by collapsed Gibbs sampling, so the number of components is inferred from the data, and a clustering comes with every fit. Built on `PyTorch` and accelerated with `Triton` kernels on CUDA, it is designed for high-dimensional data.

📖 **Documentation:** https://dlcuda.github.io/dpgmm/

## Key Features

**Models**: Full-covariance mixtures with a normal-inverse-Wishart prior and diagonal-covariance mixtures with a per-coordinate prior. Inputs can be NumPy arrays or `PyTorch` tensors on CPU or CUDA.

**Density estimation**: Score new points under the fitted mixture, get soft and hard cluster assignments, and estimate the posterior predictive density from several states of the chain.

**GPU acceleration**: In the full-covariance model, cluster Cholesky factors are changed by rank-one updates instead of being recomputed. On CUDA these updates run as `Triton` kernels.

**Snapshots**: Save the sampler state during a fit, rescore saved fits and resume sampling later.

**Metrics**: Complexity (how far the fitted density departs from a diagonal Gaussian), dimension entanglement (dependence among coordinates) and mean log predictive density.

**Utilities**: Synthetic Gaussian data generators, cluster plots and optional `Weights & Biases` tracking.

## Installation

The package is available on [PyPI](https://pypi.org/project/dpgmm/):

```bash
pip install dpgmm
```

On CUDA devices `dpgmm` uses `Triton` kernels, which come with the Linux CUDA builds of `PyTorch`. Without `Triton` it falls back to plain `PyTorch`. For development on HPC clusters, we recommend building this package from source using `uv` or `pip`.

## Usage

### Quick start

The `DPGMM` interface fits a mixture and scores points under it.

```py
import torch
from dpgmm import DPGMM
from dpgmm.datasets import GaussianDataGenerator

data = GaussianDataGenerator(cov_type="full").generate(
    n_points=500, data_dim=2, num_components=4
)["data"]
x = torch.as_tensor(data, dtype=torch.float32)

model = DPGMM(covariance_type="full", init_clusters_num=10, init_strategy="init_data_stats")
model.fit(x, iterations_num=50, out_dir="run")  # saves run/cgs_<i>.pkl

log_p = model.density(x[:5])       # (5,) log densities
probs = model.soft_cluster(x[:5])  # (5, K) cluster probabilities
labels = model.cluster()           # (N,) cluster labels
```

The sections below use the samplers directly.

### 1. Running the sampler

Initialize the generator and the Gibbs sampler.

```py
import torch
from dpgmm.datasets import GaussianDataGenerator
from dpgmm.samplers import FullCovarianceCollapsedGibbsSampler, DiagCovarianceCollapsedGibbsSampler

# 1. Generate synthetic data
data_generator = GaussianDataGenerator(cov_type="full")
data_payload = data_generator.generate(n_points=256, data_dim=2, num_components=4)
data_tensor = torch.as_tensor(data_payload["data"])

# 2. Initialize the Sampler
sampler = FullCovarianceCollapsedGibbsSampler(
    init_strategy="init_data_stats",
    init_clusters_num=10,
    batch_size=1
)

# 3. Fit the model
result = sampler.fit(iterations_num=100, data=data_tensor)

# Access results
cluster_params = result["cluster_params"]
cluster_assignment = result["cluster_assignment"]
alpha = result["alpha"]
```

### 2. Visualizing results

Visualize the clusters, covariance matrices, and assignments.

```py
from dpgmm.visualisation import ClusterParamsVisualizer

data_visualizer = ClusterParamsVisualizer()

data_visualizer.plot_params_full_covariance(
    data_payload["data"],
    centers=cluster_params["mean"],
    cov_chol=cluster_params["cov_chol"],
    assignment=cluster_assignment,
    trace_alpha=alpha,
)
```

### 3. Checkpointing

You can save checkpoints during training and resume from them later.

```py
# To save during training, specify an out_dir
sampler.fit(iterations_num=25, data=data_tensor, out_dir="out/save_and_load")

# To resume, pass the path of a snapshot file; this continues from iteration 25
sampler_restored = FullCovarianceCollapsedGibbsSampler(
    init_strategy="init_data_stats",
    init_clusters_num=10,
    batch_size=1,
    restore_snapshot_pkl_path="out/save_and_load/cgs_24.pkl",
)
sampler_restored.fit(iterations_num=50, data=data_tensor, out_dir="out/save_and_load")
```

### 4. Calculating metrics

#### Complexity

Complexity is the KL divergence from the fitted mixture to a diagonal Gaussian with the data's mean and variances. `estimate_entropy_with_sampling()` estimates it by Monte Carlo from points drawn from the mixture; `estimate_entropy_on_data()` averages the same log-density ratio over the given points.

```py
from dpgmm.metrics import ComplexityFromTraceEstimator

estimator = ComplexityFromTraceEstimator(
    trace_path="out/save_and_load/cgs_49.pkl",
    data_trace_path="out/save_and_load/cgs_0.pkl",
    samples_num=100_000,
)

entropy_sampled = estimator.estimate_entropy_with_sampling()
entropy_data = estimator.estimate_entropy_on_data(data_tensor)

print(f"Complexity (sampled): {entropy_sampled:.4f}")
print(f"Complexity (on data): {entropy_data:.4f}")
```

#### Dimension entanglement

Dimension entanglement is the KL divergence from the fitted mixture to the product of its one-dimensional marginals (the total correlation).

```py
from dpgmm.metrics import EntanglementFromTraceEstimator

estimator = EntanglementFromTraceEstimator(
    trace_path="out/save_and_load/cgs_49.pkl",
    samples_num=100_000,
)

entanglement = estimator.calculate_joint_and_prod_dkl()

print(f"Dimension entanglement: {entanglement:.4f}")
```

#### Predictive density

The mean log predictive density scores points under the posterior predictive density, averaged over several saved states. Use held-out points to compare fits.

```py
from dpgmm.metrics import PredictiveDensityFromTraceEstimator

paths = [f"out/save_and_load/cgs_{i}.pkl" for i in range(25, 50)]
score = PredictiveDensityFromTraceEstimator(paths).mean_log_density(data_tensor)

print(f"Mean log predictive density: {score:.4f} nats per point")
```

See the [documentation](https://dlcuda.github.io/dpgmm/) for what each metric measures and how to use snapshots.

## Integrations & observability

The sampler supports W&B out of the box for tracking loss curves, cluster evolution, and system metrics. To enable experiment tracking, run `wandb login` once on your machine (credentials should be cached) or export your API key:

```bash
export WANDB_API_KEY=your_key_here
```

Optionally, configure the project and run name:

```bash
export WANDB_PROJECT=dpgmm
export WANDB_ENTITY=your_team
export WANDB_RUN_NAME=experiment-1
```

If neither `wandb login` nor `WANDB_API_KEY` is set, tracking is silently skipped and the sampler runs normally.

## Benchmarks

On CUDA, `dpgmm` runs the full-covariance sampler with `Triton` kernels. The table shows the mean time of one sweep (in seconds) over N = 1000 points with the full-covariance model on one GH200 node, on its CPU with `PyTorch` and on its GPU. The GPU gains most in high dimensions.

| Data dim | PyTorch CPU [s]       | GPU [s]            | Speedup        |
| -------- | --------------------- | ------------------ | -------------- |
| 128      | 2.893 ± 0.702     | 0.656 ± 0.004  | ×4.41  |
| 256      | 6.300 ± 1.237     | 0.520 ± 0.027  | ×12.11 |
| 512      | 23.857 ± 1.843    | 0.456 ± 0.018  | ×52.36 |
| 1024     | 53.204 ± 2.394    | 1.196 ± 0.024  | ×44.47 |
| 2048     | 140.795 ± 4.535   | 3.141 ± 0.138  | ×44.83 |
| 4096     | 494.269 ± 6.651   | 13.414 ± 0.611 | ×36.85 |
| 8192     | 3479.447 ± 72.901 | 37.880 ± 1.458 | ×91.85 |

## Development

This project uses `uv` for dependency management and `Task` (`go-task`) for orchestrating development workflows.

```bash
# Install dependencies
uv sync

# Install pre-commit hooks
uv run pre-commit install
```

### Task Automation

A `Taskfile.yml` is provided to simplify common development commands. Use the following commands:

```bash
# Run linter and formatter (Ruff)
uv run task lint

# Run security audits (Bandit & Safety)
uv run task audit

# Check code complexity (Xenon)
uv run task complexity

# Run all quality and security checks
uv run task check-all

# Build documentation
uv run task build-docs

# Run all tests
uv run task run-tests
```
