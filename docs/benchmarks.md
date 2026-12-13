# Benchmarks

Average time of one iteration (a sweep over all points) of the
full-covariance sampler on $N = 1000$ points, mean ± standard deviation over
iterations. The CPU column runs the PyTorch implementation; the GPU column runs
the Triton kernels.

:::{list-table}
:header-rows: 1
:widths: 16 28 28 28
:align: center

* - $D$
  - PyTorch, CPU [s]
  - Triton, GPU [s]
  - Speed-up
* - 128
  - 2.893 ± 0.702
  - 0.656 ± 0.004
  - 4.4×
* - 256
  - 6.300 ± 1.237
  - 0.520 ± 0.027
  - 12.1×
* - 512
  - 23.857 ± 1.843
  - 0.456 ± 0.018
  - 52.4×
* - 1024
  - 53.204 ± 2.394
  - 1.196 ± 0.024
  - 44.5×
* - 2048
  - 140.795 ± 4.535
  - 3.141 ± 0.138
  - 44.8×
* - 4096
  - 494.269 ± 6.651
  - 13.414 ± 0.611
  - 36.9×
* - 8192
  - 3479.447 ± 72.901
  - 37.880 ± 1.458
  - 91.9×
:::

Measured with `dpgmm` 0.1.0.

The cost of an iteration grows as $O(N K D^2)$ for $K$ clusters: every point is
scored against every cluster with a triangular solve, and every move updates
two Cholesky factors. The GPU runs these operations in parallel across points
and clusters, and a larger `batch_size` gives it more to run at once (see
[](guide/gpu.md#batch-size)).
