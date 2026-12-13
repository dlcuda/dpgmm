# Fitting a model

There are two ways to fit a mixture: the high-level `DPGMM` model and the
samplers it wraps. Both run the same collapsed Gibbs sampler.

## With `DPGMM`

`DPGMM` has a scikit-learn-like interface: create it, call `fit`, then ask for
labels, cluster probabilities or densities.

```python
from dpgmm import DPGMM
from dpgmm.datasets import GaussianDataGenerator

dataset = GaussianDataGenerator(cov_type="full").generate(
    n_points=500, data_dim=2, num_components=4
)

model = DPGMM(
    covariance_type="full",
    init_strategy="init_data_stats",
    init_clusters_num=10,
)
model.fit(dataset["data"], iterations_num=100)

labels = model.cluster()                   # (N,) cluster of every point
probs = model.soft_cluster(dataset["data"])  # (N, K) cluster probabilities
log_p = model.density(dataset["data"])     # (N,) log-density of the mixture
```

`cluster` returns the assignment in the **last** sample of the chain, not a
posterior mode. `soft_cluster` and `density` score points with each cluster's
posterior predictive distribution, a Student-t that accounts for the uncertainty
in the cluster's mean and covariance (see [](../background.md#posterior-predictive)).
They work on new points too.

Every keyword argument that `DPGMM` does not use itself goes to the sampler,
so all the options below are available on both.

## With a sampler

The samplers live in `dpgmm.samplers` and work on tensors:

```python
import torch
from dpgmm.samplers import FullCovarianceCollapsedGibbsSampler

data = torch.as_tensor(dataset["data"])
sampler = FullCovarianceCollapsedGibbsSampler(
    init_strategy="init_data_stats", init_clusters_num=10
)
result = sampler.fit(iterations_num=100, data=data)
```

## Choosing the covariance

:::{list-table}
:header-rows: 1
:widths: 24 38 38

* -
  - Full covariance
  - Diagonal covariance
* - Sampler
  - `FullCovarianceCollapsedGibbsSampler`
  - `DiagCovarianceCollapsedGibbsSampler`
* - `DPGMM`
  - `covariance_type="full"`
  - `covariance_type="diag"`
* - Cluster shape
  - Any ellipsoid
  - Ellipsoids aligned with the axes
* - Prior
  - Normal-inverse-Wishart
  - Normal-scaled-inverse-$\chi^2$ per dimension
* - Cost per point and cluster
  - $O(D^2)$
  - $O(D)$
:::

Start with the full covariance. Use the diagonal one when the dimension is
high and the features are roughly independent within a cluster, or when the
full model is too slow.

## Main options

`init_strategy`
: How the prior is set. Only `"init_data_stats"` is available: the prior mean is
  the data mean and the prior scale is derived from the data variance (see
  [](../background.md#prior-hyperparameters)).

`init_clusters_num`
: Number of clusters in the random initial assignment. This is **not** an upper
  bound: the sampler opens and closes clusters as it runs. A value a bit above
  the number of clusters you expect mixes well. It replaces `max_clusters_num`,
  which still works but is deprecated.

`prior_clusters_num`
: The number of clusters expected a priori, $K_0$, which sets the scale of the
  prior covariance: the smaller $K_0$, the wider the clusters the prior expects.
  It defaults to $\alpha \log(1 + N / \alpha)$, as in
  {cite:t}`jamroz2020bayesian` (see
  [](../background.md#prior-hyperparameters)).

`iterations_num`
: Number of sweeps over the data. Each sweep reassigns every point once.

`batch_size`
: Number of points reassigned together. `1` (the default) is exact collapsed
  Gibbs sampling. Larger batches use the GPU better but are an approximation:
  points in a batch don't see each other's new assignments (see
  [](../background.md#batched-sampling)).

`device`
: Where the sampler runs. The data must be on the same device; see
  [](gpu.md).

The concentration $\alpha$ has [its own options](concentration.md). Snapshots
and resuming are covered in [](checkpointing.md).

## The result

`fit` returns a dictionary:

`cluster_assignment`
: A list with one set of point indices per cluster.

`cluster_params`
: The posterior parameters of every cluster, as tensors with the clusters along
  the first dimension. For the full covariance: `mean` of shape $(K, D)$ and
  `cov_chol` of shape $(K, D, D)$. For the diagonal covariance: `mean` and `var`,
  both of shape $(K, D)$.

`alpha`
: The last sampled concentration.

`cov_chol` is the Cholesky factor of the Normal-inverse-Wishart scale matrix
$\Psi_k$, **not** of the covariance. $\Psi_k$ grows with the size of the cluster.
The posterior mean of the covariance is

$$
\mathbb{E}[\Sigma_k \mid x] = \frac{\Psi_k}{\nu_k - D - 1},
\qquad \nu_k = D + 2 + n_k,
$$

where $n_k$ is the number of points in cluster $k$:

```python
L = result["cluster_params"]["cov_chol"]
sizes = torch.tensor([len(c) for c in result["cluster_assignment"]])
nu = data.shape[1] + 2 + sizes
cov = (L @ L.transpose(-1, -2)) / (nu - data.shape[1] - 1).view(-1, 1, 1)
```

For the diagonal covariance, `var` is the posterior scale $\sigma_k^2$ and the
posterior mean of the variances is $\sigma_k^2 \, \nu_k / (\nu_k - 2)$.

`DPGMM` keeps the dictionary in `DPGMM.result`.
