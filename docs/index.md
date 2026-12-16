---
html_theme.sidebar_secondary.remove: true
---

# dpgmm

::::{div} hero

:::{div} tagline
Dirichlet process Gaussian mixture models in PyTorch: the number of clusters is
learned from the data, and sampling runs on the GPU.
:::

```{button-ref} guide/fitting
:ref-type: doc
:color: primary
:class: sd-mr-2
Get started
```
```{button-ref} api/index
:ref-type: doc
:color: secondary
:outline:
API reference
```

::::

::::{grid} 1 1 3 3
:gutter: 3

:::{grid-item-card} {fas}`diagram-project` Nonparametric
A Dirichlet process prior lets the data choose the number of clusters, and a
Gamma hyperprior learns the concentration $\alpha$ too.
:::

:::{grid-item-card} {fas}`bolt` Fast on GPU
Batched collapsed Gibbs sampling in PyTorch, with a fused Triton kernel for the
rank-1 Cholesky updates behind every reassignment.
:::

:::{grid-item-card} {fas}`chart-line` Built for analysis
Complexity, entanglement and predictive density metrics, checkpointing, and Weights & Biases
tracking out of the box.
:::

::::

## Install

::::{tab-set}

:::{tab-item} pip
```bash
pip install dpgmm
```
:::

:::{tab-item} uv
```bash
uv add dpgmm
```
:::

:::{tab-item} From source
```bash
git clone https://github.com/dlcuda/dpgmm.git
cd dpgmm
uv sync
```
:::

::::

On a CUDA device, `dpgmm` uses its Triton kernel automatically and falls back to
PyTorch if Triton is not available.

## Quickstart

```python
from dpgmm import DPGMM
from dpgmm.datasets import GaussianDataGenerator

# 500 points from four Gaussian clusters in 2D
dataset = GaussianDataGenerator(cov_type="full").generate(
    n_points=500, data_dim=2, num_components=4
)

model = DPGMM(init_strategy="init_data_stats", init_clusters_num=10)
model.fit(dataset["data"], iterations_num=100)

labels = model.cluster()                   # cluster of every point
log_p = model.density(dataset["data"])     # log-density of the fitted mixture
print(len(set(labels)), "clusters")
```

The number of clusters is not given anywhere: the sampler opens and closes
clusters as it goes. Head to [](guide/fitting.md) for the options and the
samplers behind `DPGMM`, or to [](background.md) for the model.

```{toctree}
:hidden:

guide/index
background
api/index
benchmarks
development
changelog
citing
references
```
