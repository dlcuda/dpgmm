# User guide

Short, task-focused pages, each covering one part of the library. New to
Dirichlet process mixtures? Start with [](../background.md).

::::{grid} 1 2 2 2
:gutter: 3

:::{grid-item-card} {fas}`play` Fitting a model
:link: fitting
:link-type: doc
`DPGMM` and the samplers, their options, and what `fit` returns.
:::

:::{grid-item-card} {fas}`sliders` The concentration $\alpha$
:link: concentration
:link-type: doc
Learn $\alpha$ or fix it, and how it is sampled.
:::

:::{grid-item-card} {fas}`microchip` Running on a GPU
:link: gpu
:link-type: doc
Devices, Triton kernels and batch sizes.
:::

:::{grid-item-card} {fas}`floppy-disk` Snapshots and resuming
:link: checkpointing
:link-type: doc
Save the chain as it runs and continue it later.
:::

:::{grid-item-card} {fas}`ruler` Metrics
:link: metrics
:link-type: doc
Complexity and entanglement of a fitted mixture.
:::

:::{grid-item-card} {fas}`chart-simple` Experiment tracking
:link: tracking
:link-type: doc
Weights & Biases runs and logged metrics.
:::

:::{grid-item-card} {fas}`shapes` Synthetic data and plots
:link: data-and-plots
:link-type: doc
Test data with known clusters, and plots of the fit.
:::

::::

```{toctree}
:hidden:

fitting
concentration
gpu
checkpointing
metrics
tracking
data-and-plots
```
