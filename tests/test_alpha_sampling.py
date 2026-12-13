import numpy as np
import pytest
import torch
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


@pytest.fixture
def toy_data():
    rng = np.random.default_rng(0)
    blobs = [rng.normal(loc=c, scale=0.5, size=(20, 2)) for c in ([-2, -2], [2, 2])]
    return torch.tensor(np.vstack(blobs), dtype=torch.float32)


def _fit_counting_updates(monkeypatch, toy_data, **kwargs):
    sampler = DiagCovarianceCollapsedGibbsSampler(
        "init_data_stats", 3, batch_size=5, verbose=False, **kwargs
    )
    monkeypatch.setattr(sampler, "_init_wandb", lambda: None)
    calls = []

    def counting_update(old_alpha, n_points, k):
        calls.append(old_alpha)
        return old_alpha + 1.0

    monkeypatch.setattr(sampler, "update_alpha", counting_update)
    result = sampler.fit(iterations_num=2, data=toy_data)
    return sampler, calls, result


def test_alpha_is_updated_once_per_sweep_by_default(monkeypatch, toy_data):
    sampler, calls, result = _fit_counting_updates(monkeypatch, toy_data, alpha=0.5)
    assert sampler.alpha_update == "sweep"
    assert len(calls) == 2  # one per iteration
    assert result["alpha"] == 2.5


def test_alpha_is_updated_before_every_batch(monkeypatch, toy_data):
    _, calls, result = _fit_counting_updates(
        monkeypatch, toy_data, alpha=0.5, alpha_update="batch"
    )
    assert len(calls) == 2 * 8  # 40 points / batch_size 5, for 2 iterations
    assert result["alpha"] == 16.5


def test_fixed_alpha_is_never_updated(monkeypatch, toy_data):
    _, calls, result = _fit_counting_updates(
        monkeypatch, toy_data, alpha=0.7, alpha_update="fixed"
    )
    assert calls == []
    assert result["alpha"] == 0.7


def test_given_alpha_is_used_as_the_initial_value():
    sampler = DiagCovarianceCollapsedGibbsSampler(
        "init_data_stats", 3, alpha=2.0, verbose=False
    )
    assert sampler.alpha == 2.0
    assert sampler._wandb_config()["alpha_update"] == "sweep"


@pytest.mark.parametrize(
    "kwargs,message",
    [
        ({"alpha_update": "fixed"}, "requires an alpha value"),
        ({"alpha_update": "epoch"}, "Unknown alpha_update"),
        ({"alpha": 0.0}, "alpha must be positive"),
    ],
)
def test_invalid_alpha_settings_raise(kwargs, message):
    with pytest.raises(ValueError, match=message):
        DiagCovarianceCollapsedGibbsSampler(
            "init_data_stats", 3, verbose=False, **kwargs
        )
