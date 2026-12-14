import pytest
import torch

from dpgmm import DPGMM
from dpgmm.samplers import (
    DiagCovarianceCollapsedGibbsSampler,
    FullCovarianceCollapsedGibbsSampler,
)
from dpgmm.utils.device import resolve_device

SAMPLERS = [FullCovarianceCollapsedGibbsSampler, DiagCovarianceCollapsedGibbsSampler]


def test_resolve_device_keeps_cpu_and_explicit_indices():
    assert resolve_device("cpu") == torch.device("cpu")
    assert resolve_device(torch.device("cuda:1")) == torch.device("cuda:1")


def test_resolve_device_adds_the_current_cuda_index(monkeypatch):
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)
    assert resolve_device("cuda") == torch.device("cuda:1")


@pytest.mark.parametrize("sampler_cls", SAMPLERS)
def test_sampler_resolves_a_bare_cuda_device(sampler_cls, monkeypatch):
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)

    sampler = sampler_cls(
        "init_data_stats", init_clusters_num=2, device="cuda", verbose=False
    )
    assert sampler.device == torch.device("cuda:0")

    sampler.to(torch.device("cpu"))
    assert sampler.device == torch.device("cpu")

    sampler.to(torch.device("cuda"))
    assert sampler.device == torch.device("cuda:0")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
@pytest.mark.parametrize("covariance_type", ["full", "diag"])
def test_fit_accepts_a_bare_cuda_device(covariance_type):
    x = torch.randn(64, 3)
    model = DPGMM(
        covariance_type=covariance_type,
        init_strategy="init_data_stats",
        init_clusters_num=2,
        device=torch.device("cuda"),
        verbose=False,
    )
    model.fit(x, iterations_num=2)
    assert model.cluster().shape == (64,)
