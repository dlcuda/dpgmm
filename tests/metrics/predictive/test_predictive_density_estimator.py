import math
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.distributions import MultivariateNormal

from dpgmm.core.model import DPGMM
from dpgmm.metrics import (
    PredictiveDensityEstimator,
    PredictiveDensityFromTraceEstimator,
    SnapshotPredictive,
)
from dpgmm.utils.file_system import read_pickle

ITERATIONS = 6


@pytest.fixture(scope="module")
def data():
    torch.manual_seed(0)
    np.random.seed(0)
    means = [torch.tensor([-4.0, 0.0]), torch.tensor([4.0, 0.0])]
    cov = torch.tensor([[1.0, 0.5], [0.5, 1.0]])
    return torch.cat([MultivariateNormal(m, cov).sample((150,)) for m in means])


@pytest.fixture(scope="module", params=["full", "diag"])
def fitted_run(request, data, tmp_path_factory):
    out_dir = tmp_path_factory.mktemp(f"run_{request.param}")
    model = DPGMM(
        covariance_type=request.param,
        init_strategy="init_data_stats",
        init_clusters_num=5,
        verbose=False,
    )
    model.sampler._init_wandb = lambda: None
    model.fit(data, iterations_num=ITERATIONS, out_dir=str(out_dir))
    paths = [str(out_dir / f"cgs_{i}.pkl") for i in range(ITERATIONS)]
    return model, paths


def test_last_snapshot_without_new_cluster_matches_model_density(fitted_run, data):
    model, paths = fitted_run
    estimator = PredictiveDensityFromTraceEstimator(
        paths[-1], include_new_cluster=False
    )

    assert torch.allclose(estimator.log_density(data), model.density(data), atol=1e-4)


def test_new_cluster_term_matches_its_definition(fitted_run, data):
    _, paths = fitted_run
    snapshot = read_pickle(paths[-1])
    n_points = sum(len(c) for c in snapshot["cluster_assignment"])
    alpha = float(snapshot["alpha"])

    with_new = SnapshotPredictive(snapshot).log_prob(data)
    without_new = SnapshotPredictive(snapshot, include_new_cluster=False).log_prob(data)
    # The prior predictive is the predictive of a cluster with no points.
    empty = {
        **snapshot,
        "cluster_assignment": [{0}],
        "cluster_params": {
            name: [values[0]] for name, values in snapshot["cluster_params"].items()
        },
    }
    prior = SnapshotPredictive(empty)
    log_prior_pdf = prior.components.log_prob(
        data if prior.full_covariance else data.unsqueeze(-2)
    )[:, -1]
    expected = torch.logaddexp(
        math.log(n_points / (n_points + alpha)) + without_new,
        math.log(alpha / (n_points + alpha)) + log_prior_pdf,
    )

    assert torch.allclose(with_new, expected, atol=1e-4)


def test_densities_are_averaged_before_the_log(fitted_run, data):
    _, paths = fitted_run
    states = [SnapshotPredictive(read_pickle(p)) for p in paths[-2:]]
    log_pdfs = torch.stack([s.log_prob(data) for s in states])
    expected = torch.log(torch.exp(log_pdfs).mean(dim=0))

    estimator = PredictiveDensityFromTraceEstimator(paths[-2:])

    assert torch.allclose(estimator.log_density(data), expected, atol=1e-4)
    assert estimator.mean_log_density(data) == pytest.approx(
        expected.mean().item(), abs=1e-4
    )


def test_batching_does_not_change_the_result(fitted_run, data):
    _, paths = fitted_run
    estimator = PredictiveDensityFromTraceEstimator(paths)

    assert torch.allclose(
        estimator.log_density(data, batch_size=7),
        estimator.log_density(data),
        atol=1e-5,
    )


def test_snapshot_without_prior_needs_prior_params(fitted_run, data):
    _, paths = fitted_run
    snapshot = read_pickle(paths[-1])
    prior = snapshot.pop("prior_params")

    with pytest.raises(ValueError, match="prior_params"):
        SnapshotPredictive(snapshot)

    given = SnapshotPredictive(snapshot, prior_params=prior).log_prob(data)
    stored = SnapshotPredictive(read_pickle(paths[-1])).log_prob(data)
    assert torch.allclose(given, stored)


def test_accepts_torch_distributions():
    normal = MultivariateNormal(torch.zeros(2), torch.eye(2))
    estimator = PredictiveDensityEstimator([normal, normal])
    x = torch.randn(10, 2)

    assert torch.allclose(estimator.log_density(x), normal.log_prob(x), atol=1e-6)


def test_missing_file_raises():
    with pytest.raises(ValueError, match="not found"):
        PredictiveDensityFromTraceEstimator(str(Path("missing") / "cgs_0.pkl"))
