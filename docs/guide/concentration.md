# The concentration parameter $\alpha$

$\alpha$ controls how readily the sampler opens new clusters. In the Chinese
restaurant process view of the Dirichlet process, a point joins an existing
cluster in proportion to its size, and starts a new one in proportion to
$\alpha$:

$$
p(z_i = k \mid z_{-i}, \alpha) \;\propto\;
\begin{cases}
  n_{k,-i} & \text{for an existing cluster } k, \\
  \alpha   & \text{for a new cluster.}
\end{cases}
$$

Rather than fixing $\alpha$, `dpgmm` puts a $\mathrm{Gamma}(a, b)$ prior on it,
with shape $a$ and **rate** $b$ (both default to $1$), and samples it along with
the cluster assignments.

## Choosing when $\alpha$ is updated

Set `alpha_update` when you create the sampler:

| `alpha_update`      | $\alpha$ is resampled           | Use it when                                         |
| ------------------- | ------------------------------- | --------------------------------------------------- |
| `"sweep"` (default) | once, at the start of each sweep | you want the standard Gibbs schedule               |
| `"batch"`           | before every mini-batch          | you need to reproduce runs with per-batch updates  |
| `"fixed"`           | never                            | you want a known $\alpha$, e.g. for an ablation    |

::::{tab-set}

:::{tab-item} Learned (default)
```python
sampler = FullCovarianceCollapsedGibbsSampler(
    "init_data_stats", init_clusters_num=10, a=1.0, b=1.0
)
```
:::

:::{tab-item} Fixed
```python
sampler = FullCovarianceCollapsedGibbsSampler(
    "init_data_stats", init_clusters_num=10, alpha_update="fixed", alpha=1.0
)
```
:::

::::

With `"sweep"` or `"batch"`, `alpha` sets the starting value; if you leave it
out, the start is drawn from the prior. With `"fixed"`, `alpha` is required.

## How $\alpha$ is sampled

Given $k$ clusters over $n$ points, the conditional $p(\alpha \mid k, n)$ is not
a standard distribution. `dpgmm` samples it exactly with the auxiliary-variable
method of {cite:t}`escobar1995bayesian`, in the form given by
{cite:t}`teh2006hierarchical` (Appendix A, eqs. 47–49). Each update draws two
auxiliary variables from the current $\alpha$ and then a new $\alpha$:

$$
\begin{aligned}
s &\sim \mathrm{Bernoulli}\!\left(\frac{n}{n + \alpha}\right), \\
w &\sim \mathrm{Beta}(\alpha + 1,\; n), \\
\alpha \mid s, w &\sim \mathrm{Gamma}\big(a + k - s,\;\; b - \log w\big).
\end{aligned}
$$

:::{note}
Versions up to 0.2.0 used the shape $a + k - 1 + s$, which biased $\alpha$
upwards: by about 11% on the posterior mean for $k = 10$, $n = 1000$. The bias
shrinks as $k$ grows.
:::
