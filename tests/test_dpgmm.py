import numpy as np
import pytest
import torch
from torch.distributions import MultivariateNormal

from dpgmm.core.model import DPGMM

MEANS = [torch.tensor([-4.0, 0.0]), torch.tensor([4.0, 0.0])]
COVS = [
    torch.tensor([[1.0, 0.5], [0.5, 1.0]]),
    torch.tensor([[1.0, -0.3], [-0.3, 0.5]]),
]


@pytest.fixture(scope="module")
def two_blobs():
    torch.manual_seed(0)
    np.random.seed(0)
    data = torch.cat(
        [MultivariateNormal(m, c).sample((300,)) for m, c in zip(MEANS, COVS)]
    )
    true_log_density = torch.logsumexp(
        torch.stack(
            [MultivariateNormal(m, c).log_prob(data) for m, c in zip(MEANS, COVS)]
        ),
        dim=0,
    ) + np.log(0.5)
    return data, true_log_density


@pytest.fixture(scope="module", params=["full", "diag"])
def fitted(request, two_blobs):
    data, _ = two_blobs
    model = DPGMM(
        covariance_type=request.param,
        init_strategy="init_data_stats",
        init_clusters_num=10,
        verbose=False,
    )
    model.sampler._init_wandb = lambda: None
    return model.fit(data, iterations_num=20)


def test_density_is_close_to_the_true_density(fitted, two_blobs):
    data, true_log_density = two_blobs
    log_density = fitted.density(data)

    assert log_density.shape == (data.shape[0],)
    assert log_density.mean().item() == pytest.approx(
        true_log_density.mean().item(), abs=0.25
    )


def test_soft_cluster_rows_are_probabilities(fitted, two_blobs):
    data, _ = two_blobs
    probs = fitted.soft_cluster(data[:10])

    assert probs.shape == (10, len(fitted.result["cluster_assignment"]))
    assert torch.allclose(probs.sum(dim=1), torch.ones(10), atol=1e-5)


def test_single_point_is_accepted(fitted, two_blobs):
    data, _ = two_blobs
    assert fitted.density(data[0]).shape == (1,)


def test_unfitted_model_raises():
    model = DPGMM(init_strategy="init_data_stats", init_clusters_num=5)
    with pytest.raises(RuntimeError):
        model.cluster()
