# Synthetic data and plots

## Generating data

`GaussianDataGenerator` samples a Gaussian mixture with known clusters, which is
handy for testing and benchmarks:

```python
from dpgmm.datasets import GaussianDataGenerator

dataset = GaussianDataGenerator(cov_type="full").generate(
    n_points=500, data_dim=2, num_components=4
)
dataset["data"]        # (500, 2) array of points, in random order
dataset["centers"]     # (4, 2) array of the true means
dataset["assignment"]  # list of 4 sets: the indices of each cluster's points
```

The means are drawn uniformly from $[-5, 5]^D$ and the points are split evenly
between the clusters. With `cov_type="full"` every cluster has a random
covariance $A A^\top$ with standard normal entries in $A$. With `cov_type="diag"`
the variances are drawn uniformly from $[0.5, 2]$.

The generator uses NumPy's and Python's global random state: call
`numpy.random.seed` and `random.seed` first for reproducible data.

## Plotting data

`dataset` can be plotted directly, coloured by the true clusters:

```python
GaussianDataGenerator.plot(dataset, title="Four clusters")
```

## Plotting a fitted model

`ClusterParamsVisualizer` draws the points coloured by their fitted cluster,
each cluster's mean, an ellipse holding 95% of its mass, and the same ellipse
for the whole mixture in black:

```python
from dpgmm.visualisation import ClusterParamsVisualizer

ClusterParamsVisualizer.plot_params_full_covariance(
    dataset["data"],
    centers=result["cluster_params"]["mean"],
    cov_chol=result["cluster_params"]["cov_chol"],
    assignment=result["cluster_assignment"],
    trace_alpha=result["alpha"],
    out_file="clusters.png",
)
```

Use `plot_params_diag_covariance` with `variances=result["cluster_params"]["var"]`
for the diagonal sampler. The ellipses use the posterior mean of each
covariance (see [](fitting.md#the-result)).

Both plots are for two-dimensional data. They display the figure unless
`out_file` is given, in which case they save it there.
