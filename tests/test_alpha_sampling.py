import numpy as np
import pytest
from scipy import special

from dpgmm.samplers.cgs.variants.diag_cov.algorithm import (
    DiagCovarianceCollapsedGibbsSampler,
)


def _exact_posterior_mean(a: float, b: float, n: int, k: int) -> float:
    """Mean of p(alpha | k, n) ∝ Gamma(alpha; a, rate b) alpha^k Γ(alpha)/Γ(alpha + n)."""
    grid = np.linspace(1e-4, 50.0, 500_001)
    log_p = (
        (a - 1 + k) * np.log(grid)
        - b * grid
        + special.gammaln(grid)
        - special.gammaln(grid + n)
    )
    weights = np.exp(log_p - log_p.max())
    return float((grid * weights).sum() / weights.sum())


@pytest.mark.parametrize("a,b,n,k", [(1.0, 1.0, 1000, 10), (2.0, 0.5, 200, 3)])
def test_update_alpha_targets_the_exact_posterior(a, b, n, k):
    # With the shape sign reversed (a + k - 1 + s), the chain's mean for the
    # first case is ~1.54 instead of the exact ~1.39.
    sampler = DiagCovarianceCollapsedGibbsSampler(
        "init_data_stats", 2, a=a, b=b, verbose=False
    )
    np.random.seed(0)
    alpha, draws = 1.0, []
    for _ in range(20_000):
        alpha = sampler.update_alpha(alpha, n_points=n, k=k)
        draws.append(alpha)
    chain_mean = np.mean(draws[500:])
    exact_mean = _exact_posterior_mean(a, b, n, k)
    assert chain_mean == pytest.approx(exact_mean, rel=0.03)


@pytest.mark.parametrize("a,b", [(1.0, 1.0), (2.0, 4.0)])
def test_sample_alpha_draws_from_gamma_with_rate_b(a, b):
    # scipy's second positional argument is `loc`, not the rate: passing b
    # there shifts every draw by b (mean a + b instead of a / b).
    sampler = DiagCovarianceCollapsedGibbsSampler(
        "init_data_stats", 2, a=a, b=b, verbose=False
    )
    np.random.seed(0)
    draws = [sampler.sample_alpha() for _ in range(5_000)]
    assert np.mean(draws) == pytest.approx(a / b, rel=0.05)
    assert np.var(draws) == pytest.approx(a / b**2, rel=0.15)
