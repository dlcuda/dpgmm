# Running on a GPU

## Choosing the device

Pass the device to the sampler (or to `DPGMM`) and put the data on the same
device. `get_device` picks CUDA when it is available:

```python
import torch
from dpgmm.samplers import FullCovarianceCollapsedGibbsSampler
from dpgmm.utils.device import get_device

device = get_device()  # cuda if available, else cpu
sampler = FullCovarianceCollapsedGibbsSampler(
    init_strategy="init_data_stats", init_clusters_num=10, device=device
)
result = sampler.fit(iterations_num=100, data=data.to(device))
```

An existing sampler or model moves with `.to(device)`. `fit` raises an error if
the data is on another device. All computations use `float32`.

## Triton kernels

On a CUDA device the full-covariance sampler runs two hot spots with
[Triton](https://triton-lang.org) kernels:

- the Student-t log-densities of a batch of points under every cluster, in one
  fused kernel;
- the rank-1 updates of the clusters' Cholesky factors when points move between
  clusters (see [](../background.md#rank-1-cholesky-updates)).

Triton comes with the Linux CUDA builds of PyTorch, so it usually needs no extra
install. If it is missing or a kernel fails to compile, `dpgmm` logs a warning
and falls back to PyTorch. The diagonal sampler is PyTorch only.

## Cholesky backend

`FullCovarianceCollapsedGibbsSampler` takes a `cholesky_backend` argument that
picks the implementation of the rank-1 updates:

:::{list-table}
:header-rows: 1
:widths: 20 80

* - Value
  - Behaviour
* - `"auto"` (default)
  - Triton on CUDA, PyTorch elsewhere. Falls back to PyTorch if Triton fails.
* - `"torch"`
  - Always PyTorch.
* - `"triton"`
  - Always Triton. Raises an error instead of falling back.
:::

Both implementations compute the same update. The Triton kernel uses
correctly rounded square roots and divisions, so its results match PyTorch's to
`float32` precision even over long sequences of updates.

To run the Triton kernel on a CPU, for debugging or testing, set
`TRITON_INTERPRET=1` before importing `dpgmm` and use `cholesky_backend="triton"`.
The interpreter is slow; use it only for small inputs.

## Batch size

With `batch_size=1` every point is a separate step, which leaves a GPU mostly
idle. A larger `batch_size` reassigns many points in parallel and is much
faster, but it is an approximation of Gibbs sampling (see
[](../background.md#batched-sampling)). The approximation is mild when there are
many more points than clusters. To check it on your data, fit a subset with
`batch_size=1` and compare the clusters.
