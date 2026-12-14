# Background

This page describes the model and the sampler that `dpgmm` implements. The
notation follows {cite:t}`neal2000markov`.

## The model

A Dirichlet process mixture explains $N$ points $x_1, \dots, x_N \in \mathbb{R}^D$
with an unbounded number of Gaussian clusters:

$$
\begin{aligned}
\alpha &\sim \operatorname{Gamma}(a, b), \\
G \mid \alpha &\sim \operatorname{DP}(\alpha, H), \\
(\mu_i, \Sigma_i) \mid G &\sim G, \\
x_i \mid \mu_i, \Sigma_i &\sim \mathcal{N}(\mu_i, \Sigma_i).
\end{aligned}
$$

$G$ is discrete, so points share parameters, and points with the same
parameters form a cluster. The base distribution $H$ is the prior of a
cluster's mean and covariance, and the concentration $\alpha$ controls how
readily new clusters appear (see [the concentration parameter](guide/concentration.md)).

Integrating out $G$ gives the Chinese restaurant process. With $z_i$ the cluster
of point $i$ and $n_{k,-i}$ the size of cluster $k$ without point $i$,

$$
p(z_i = k \mid z_{-i}) =
\begin{cases}
\dfrac{n_{k,-i}}{N - 1 + \alpha} & \text{for an existing cluster } k, \\[2ex]
\dfrac{\alpha}{N - 1 + \alpha} & \text{for a new cluster.}
\end{cases}
$$

## Conjugate prior

For full covariances $H$ is the Normal-inverse-Wishart distribution

$$
\Sigma \sim \mathcal{W}^{-1}(\Psi_0, \nu_0), \qquad
\mu \mid \Sigma \sim \mathcal{N}(m_0, \Sigma / \kappa_0).
$$

It is conjugate, so the posterior of a cluster with $n$ points, sample mean
$\bar x$ and scatter matrix $C = \sum_j (x_j - \bar x)(x_j - \bar x)^\top$ is a
Normal-inverse-Wishart distribution with

$$
\begin{aligned}
\kappa_n &= \kappa_0 + n, &
m_n &= \frac{\kappa_0 m_0 + n \bar x}{\kappa_n}, \\
\nu_n &= \nu_0 + n, &
\Psi_n &= \Psi_0 + C + \frac{\kappa_0 n}{\kappa_n} (\bar x - m_0)(\bar x - m_0)^\top.
\end{aligned}
$$

The sampler stores $m_n$ and the Cholesky factor of $\Psi_n$ for every cluster.
These are the `mean` and `cov_chol` that `fit` returns.

For diagonal covariances every dimension $d$ has its own variance with a
Normal-scaled-inverse-$\chi^2$ prior,

$$
\sigma_d^2 \sim \operatorname{Scale\text{-}inv\text{-}\chi^2}(\nu_0, \sigma_{0,d}^2), \qquad
\mu_d \mid \sigma_d^2 \sim \mathcal{N}(m_{0,d}, \sigma_d^2 / \kappa_0),
$$

with the posterior $\kappa_n$, $\nu_n$ and $m_n$ as above and

$$
\nu_n \sigma_{n,d}^2 = \nu_0 \sigma_{0,d}^2 + \sum_j x_{j,d}^2
+ \kappa_0 m_{0,d}^2 - \kappa_n m_{n,d}^2 .
$$

The sampler stores $m_n$ and $\sigma_n^2$, the `mean` and `var` that `fit`
returns.

### Prior hyperparameters

With `init_strategy="init_data_stats"` the prior is set from the data, as in
{cite:t}`jamroz2020bayesian`:

:::{list-table}
:header-rows: 1
:widths: 25 75

* - Hyperparameter
  - Value
* - $\kappa_0$
  - $0.01$, a weak prior on the mean.
* - $\nu_0$
  - $D + 2$, the smallest integer for which the prior mean of $\Sigma$ exists.
* - $m_0$
  - The mean of the data.
* - $\Psi_0$
  - $\operatorname{diag}(s^2) / K_0^{2/D}$
* - $\sigma_{0}^2$
  - $2 s^2 / (\nu_0 K_0^{2/D})$
:::

Here $s^2$ holds the per-dimension variances of the data and $K_0$ is the
number of clusters expected a priori. With $\nu_0 = D + 2$ the prior mean of
$\Sigma$ is $\Psi_0 / (\nu_0 - D - 1) = \Psi_0$: if the data were split into
$K_0$ clusters of equal volume, each would span $K_0^{-1/D}$ of the data along
every axis, hence the variance $s^2 / K_0^{2/D}$.

By default $K_0$ is the expected number of clusters of $N$ points under the
Dirichlet process prior, as in {cite:t}`jamroz2020bayesian`:

$$
K_0 = \alpha \log\left(1 + \frac{N}{\alpha}\right),
$$

with $\alpha$ the given starting value or, when none is given, the prior mean
$a / b$, and $K_0 \ge 1$. It is not rounded. The `prior_clusters_num` option
sets $K_0$ directly. The size of the initial assignment (`init_clusters_num`)
does not affect the prior.

## Collapsed Gibbs sampling

The sampler integrates out the cluster parameters and samples only the
assignments, one point at a time {cite:p}`neal2000markov` (Algorithm 3). The
point is removed from its cluster, then assigned to cluster $k$ with
probability

$$
p(z_i = k \mid z_{-i}, x) \propto
\begin{cases}
n_{k,-i} \; p(x_i \mid x_{k,-i}) & \text{for an existing cluster } k, \\
\alpha \; p(x_i) & \text{for a new cluster,}
\end{cases}
$$

where $x_{k,-i}$ are the other points of cluster $k$. A cluster that loses its
last point disappears. A sweep visits every point once; the order is shuffled
after every sweep.

### Posterior predictive

Under the Normal-inverse-Wishart prior, the predictive density of a new point
given the $n$ points of a cluster is a multivariate Student-t distribution
{cite:p}`murphy2012machine`:

$$
p(x \mid x_{k}) = t_{\nu_n - D + 1}\!\left(x \;\middle|\; m_n,\;
\frac{\kappa_n + 1}{\kappa_n (\nu_n - D + 1)} \Psi_n\right),
$$

with the log-density

$$
\log t_\nu(x \mid m, S) =
\log \Gamma\!\left(\tfrac{\nu + D}{2}\right) - \log \Gamma\!\left(\tfrac{\nu}{2}\right)
- \tfrac{D}{2} \log(\nu \pi) - \tfrac12 \log \lvert S \rvert
- \tfrac{\nu + D}{2} \log\!\left(1 + \tfrac{1}{\nu} (x - m)^\top S^{-1} (x - m)\right).
$$

For a new cluster ($n = 0$) this is the prior predictive $p(x_i)$. With
diagonal covariances every dimension contributes an independent univariate
Student-t term with $\nu_n$ degrees of freedom and squared scale
$\sigma_{n,d}^2 (\kappa_n + 1) / \kappa_n$.

The Mahalanobis term and the determinant both come from the Cholesky factor
$L$ of $\Psi_n$: one triangular solve per point and the sum of $\log L_{dd}$.

### Rank-1 Cholesky updates

Moving a point changes the posterior of two clusters. With $\kappa = \kappa_0 + n$
for a cluster of $n$ points, adding $x$ gives

$$
m' = \frac{\kappa m + x}{\kappa + 1}, \qquad
\Psi' = \Psi + \frac{\kappa + 1}{\kappa} (x - m')(x - m')^\top,
$$

and removing it gives

$$
m' = \frac{\kappa m - x}{\kappa - 1}, \qquad
\Psi' = \Psi - \frac{\kappa}{\kappa - 1} (x - m)(x - m)^\top.
$$

Both change $\Psi$ by a rank-1 term $\beta v v^\top$. Instead of factorising
$\Psi'$ again in $O(D^3)$, the sampler updates its Cholesky factor in place in
$O(D^2)$, so that $L' L'^\top = L L^\top + \beta v v^\top$. On a GPU a Triton
kernel runs these updates for a whole batch of clusters in parallel (see
[](guide/gpu.md)).

### Batched sampling

With `batch_size` $B > 1$ the sampler removes $B$ points from their clusters at
once, samples their new clusters in parallel, and then adds them back. Every
point in the batch sees the clusters without the other points of the batch,
and if several of them choose a new cluster, they share it. This is no longer
an exact Gibbs step, but it does far more work per kernel launch. With
$B = 1$ the sampler is exact.

### Sampling the concentration

$\alpha$ is resampled with the auxiliary-variable method of
{cite:t}`escobar1995bayesian`, described in [the concentration guide](guide/concentration.md).

## Further reading

The collapsed sampler and its alternatives are compared by
{cite:t}`neal2000markov`. Hierarchical extensions of the model, and the form of
the $\alpha$ update used here, are given by {cite:t}`teh2006hierarchical`.
{cite:t}`jamroz2020bayesian` use this model to measure the complexity of
neural network representations; their measures are described in
[](guide/metrics.md), together with the posterior predictive density averaged
over saved states of the chain.
