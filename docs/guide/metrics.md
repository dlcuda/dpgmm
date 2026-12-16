# Metrics

`dpgmm.metrics` implements the two measures of {cite:t}`jamroz2020bayesian`,
computed from a fitted mixture: its *complexity*, the relative entropy with
respect to a simple Gaussian, and its *entanglement*, the total correlation
between its dimensions. Both are Monte Carlo estimates computed from snapshots
saved by `fit` (see [](checkpointing.md)). A third metric, the
[mean log predictive density](#predictive-density), scores data under the
fitted model.

## The posterior predictive

Every snapshot holds one state of the Markov chain: an assignment $c$ of the
points to $K$ clusters. Given $c$, the posterior predictive density of a new
point is a mixture of the clusters' Student-t predictives
{cite:p}`jamroz2020bayesian` (supplement, eqs. 15–16):

$$
p(x^* \mid \mathcal{D}, c) = \sum_{k=1}^{K} w_k \,
\mathrm{St}\!\left(x^* \;\middle|\; m_k,\; \beta_k S_k,\; \nu_k - D + 1\right),
$$

$$
\beta_k = \frac{\kappa_k + 1}{\kappa_k (\nu_k - D + 1)},
\qquad
w_k = \frac{N_k + \alpha}{\sum_{j=1}^{K} (N_j + \alpha)},
$$

where $m_k, \kappa_k, \nu_k, S_k$ are the Normal-inverse-Wishart posterior
parameters of cluster $k$ (see [](../background.md#conjugate-prior)), $N_k$ is
its size and $\alpha$ the concentration saved in the snapshot.
`FullCovTraceReader` builds this mixture as a `torch.distributions` object:

```python
from dpgmm.metrics import FullCovTraceReader

mixture = FullCovTraceReader("out/run/cgs_99.pkl").prepare_t_student_mixture()
log_p = mixture.log_prob(points)  # (N,)
mixture.sample((1000,))           # (1000, D)
```

`DiagCovTraceReader` does the same for diagonal-covariance snapshots.

## Complexity

The complexity of the mixture is its relative entropy with respect to a
least-assumption distribution $m$: the Gaussian with the data's mean and
per-dimension variance, both maximum-likelihood estimates
{cite:p}`jamroz2020bayesian` (eq. 7):

$$
m = \mathcal{N}\!\left(\bar x,\; \operatorname{diag}(s^2)\right),
$$

$$
D_{\mathrm{KL}}(p \,\|\, m) \approx \frac{1}{S} \sum_{s=1}^{S}
\left[\log p(x^*_s \mid \mathcal{D}, c) - \log m(x^*_s)\right],
\qquad x^*_s \sim p(x^* \mid \mathcal{D}, c).
$$

It measures how much structure the mixture has beyond the mean and variance of
the data: it is zero when the mixture is that Gaussian, and grows with the
number of well-separated clusters and with correlations within them.

```python
from dpgmm.metrics import ComplexityFromTraceEstimator

estimator = ComplexityFromTraceEstimator(
    trace_path="out/run/cgs_99.pkl",     # the snapshot to measure
    data_trace_path="out/run/cgs_0.pkl",  # the first snapshot holds the data
    samples_num=100_000,
)
relative_entropy = estimator.estimate_entropy_with_sampling()
```

`estimate_entropy_on_data(points)` averages the same log-density ratio over
the given points instead of samples from the mixture. It is not part of the
paper and is not a divergence, but on held-out data it shows how well the
mixture generalises compared with $m$.

## Entanglement

Entanglement is the total correlation between the dimensions of the mixture:
the divergence between the mixture and the product of its one-dimensional
marginals {cite:p}`jamroz2020bayesian` (eqs. 8–10). The marginals of a
Student-t distribution are Student-t distributions, so every marginal is again
a mixture with the same weights:

$$
p_{\mathrm{ind}}(x^*) = \prod_{d=1}^{D} p(x^*_d \mid \mathcal{D}, c),
$$

$$
p(x^*_d \mid \mathcal{D}, c) = \sum_{k=1}^{K} w_k \,
\mathrm{St}\!\left(x^*_d \;\middle|\; m_{k,d},\; \beta_k S_{k,dd},\; \nu_k - D + 1\right).
$$

`calculate_joint_and_prod_dkl` estimates
$D_{\mathrm{KL}}(p \,\|\, p_{\mathrm{ind}})$ with samples from $p$, as in the
paper. It is zero only when the dimensions are independent under $p$; for a
Gaussian with correlation $\rho$ it equals the mutual information
$-\tfrac12 \log(1 - \rho^2)$.

`calculate_symmetric_dkl` adds the reverse divergence
$D_{\mathrm{KL}}(p_{\mathrm{ind}} \,\|\, p)$, estimated with samples from
$p_{\mathrm{ind}}$. This symmetric variant is an extension that is not in the
paper.

```python
from dpgmm.metrics import EntanglementFromTraceEstimator

estimator = EntanglementFromTraceEstimator(
    "out/run/cgs_99.pkl", samples_num=100_000
)
total_correlation = estimator.calculate_joint_and_prod_dkl()
```

## Averaging over the chain

Each estimator measures a single state of the chain. The paper averages over
the posterior instead: it runs 2,000 sweeps, discards the first 1,000 as
burn-in, keeps every 20th of the rest, and reports the mean, minimum and
maximum over the kept states, with $10^5$ samples per state. The same
procedure with `dpgmm`:

```python
import numpy as np
from dpgmm.samplers import FullCovarianceCollapsedGibbsSampler

sampler = FullCovarianceCollapsedGibbsSampler(
    init_strategy="init_data_stats",
    init_clusters_num=10,
    skip_epochs_logging=20,  # snapshot every 20th sweep
)
sampler.fit(iterations_num=2000, data=data, out_dir="out/run")

values = [
    ComplexityFromTraceEstimator(
        f"out/run/cgs_{i}.pkl", "out/run/cgs_0.pkl", samples_num=100_000
    ).estimate_entropy_with_sampling()
    for i in range(1000, 2000, 20)
]
print(np.mean(values), np.min(values), np.max(values))
```

## Predictive density

`PredictiveDensityFromTraceEstimator` scores points under the posterior
predictive density, averaged over saved states $s = 1, \dots, S$:

$$
\hat p(x) = \frac{1}{S} \sum_{s=1}^{S} \left[
\sum_{k=1}^{K_s} \frac{N_k}{N + \alpha_s}\, \mathrm{St}_k(x)
+ \frac{\alpha_s}{N + \alpha_s}\, \mathrm{St}_0(x) \right],
$$

where $\mathrm{St}_k$ are the cluster predictives above and $\mathrm{St}_0$ is
the prior predictive, the density under a new cluster. Unlike the mixture used
for complexity and entanglement, the weights are the Dirichlet process
predictive weights. `mean_log_density` returns the average of $\log \hat p$
over the points, in nats per point; on held-out data it compares fits and
prior settings.

```python
from dpgmm.metrics import PredictiveDensityFromTraceEstimator

paths = [f"out/run/cgs_{i}.pkl" for i in range(1000, 2000, 20)]
estimator = PredictiveDensityFromTraceEstimator(paths)
estimator.mean_log_density(test_data)
```

With `include_new_cluster=False` the new-cluster term is dropped and the
weights become $N_k / N$; for one snapshot this equals `DPGMM.density`.

## Without snapshots

`ComplexityEstimator` and `EntanglementEstimator` take the mixture and its
parameters directly, for mixtures that do not come from a snapshot. The
`...FromTraceEstimator` classes build them from a full-covariance snapshot.
