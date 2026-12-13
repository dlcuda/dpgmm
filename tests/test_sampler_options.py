import math

import pytest
import torch

from dpgmm.samplers import (
    DiagCovarianceCollapsedGibbsSampler,
    FullCovarianceCollapsedGibbsSampler,
)

SAMPLERS = [FullCovarianceCollapsedGibbsSampler, DiagCovarianceCollapsedGibbsSampler]


@pytest.mark.parametrize("sampler_cls", SAMPLERS)
def test_max_clusters_num_is_a_deprecated_alias(sampler_cls):
    with pytest.warns(FutureWarning, match="init_clusters_num"):
        sampler = sampler_cls("init_data_stats", max_clusters_num=7, verbose=False)
    assert sampler.init_clusters_num == 7


@pytest.mark.parametrize("sampler_cls", SAMPLERS)
def test_both_names_are_rejected(sampler_cls):
    with pytest.raises(TypeError):
        sampler_cls(
            "init_data_stats", init_clusters_num=5, max_clusters_num=7, verbose=False
        )


@pytest.mark.parametrize("sampler_cls", SAMPLERS)
def test_init_clusters_num_is_required(sampler_cls):
    with pytest.raises(TypeError):
        sampler_cls("init_data_stats", verbose=False)


def test_prior_clusters_num_defaults_to_expected_clusters_under_prior_mean_alpha():
    sampler = FullCovarianceCollapsedGibbsSampler(
        "init_data_stats", init_clusters_num=10, a=2.0, b=1.0, verbose=False
    )
    # alpha is learned and no starting value is given: use the prior mean a / b.
    assert sampler.get_prior_clusters_num(1000) == pytest.approx(
        2.0 * math.log1p(1000 / 2.0)
    )


def test_prior_clusters_num_uses_given_alpha():
    sampler = FullCovarianceCollapsedGibbsSampler(
        "init_data_stats",
        init_clusters_num=10,
        alpha=0.5,
        alpha_update="fixed",
        verbose=False,
    )
    assert sampler.get_prior_clusters_num(1000) == pytest.approx(
        0.5 * math.log1p(1000 / 0.5)
    )


def test_prior_clusters_num_can_be_set_and_is_at_least_one():
    sampler = FullCovarianceCollapsedGibbsSampler(
        "init_data_stats", init_clusters_num=10, prior_clusters_num=3.5, verbose=False
    )
    assert sampler.get_prior_clusters_num(1000) == 3.5

    tiny_alpha = FullCovarianceCollapsedGibbsSampler(
        "init_data_stats", init_clusters_num=10, alpha=1e-3, verbose=False
    )
    assert tiny_alpha.get_prior_clusters_num(5) == 1.0


def test_prior_scale_does_not_depend_on_init_clusters_num():
    torch.manual_seed(0)
    data = torch.randn(200, 3)
    priors = [
        FullCovarianceCollapsedGibbsSampler(
            "init_data_stats", init_clusters_num=k, verbose=False
        ).compute_prior_params(data, 4.0)
        for k in (2, 20)
    ]
    assert torch.allclose(priors[0]["cov_chol_0"], priors[1]["cov_chol_0"])
