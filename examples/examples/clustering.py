import torch

from dpgmm.core.model import DPGMM
from dpgmm.datasets import GaussianDataGenerator
from dpgmm.visualisation import ClusterParamsVisualizer

for cov_type in ["full", "diag"]:
    dataset = GaussianDataGenerator(cov_type=cov_type).generate(
        n_points=256, data_dim=2, num_components=4
    )

    model = DPGMM(
        covariance_type=cov_type,
        init_strategy="init_data_stats",
        init_clusters_num=10,
        verbose=False,
    )
    model.fit(dataset["data"], iterations_num=100)

    labels = model.cluster()
    print(f"[{cov_type}] clusters found: {len(set(labels))} (true: 4)")

    x_test = torch.as_tensor(dataset["data"][:5], dtype=torch.float32)
    print(f"[{cov_type}] log-densities: {model.density(x_test).numpy().round(3)}")

    probs = model.soft_cluster(x_test)
    for i, row in enumerate(probs):
        print(f"  point {i}: {row.numpy().round(3)} -> cluster {row.argmax().item()}")

    result = model.result
    params = result["cluster_params"]
    if cov_type == "full":
        ClusterParamsVisualizer.plot_params_full_covariance(
            dataset["data"],
            centers=params["mean"],
            cov_chol=params["cov_chol"],
            assignment=result["cluster_assignment"],
            trace_alpha=result["alpha"],
        )
    else:
        ClusterParamsVisualizer.plot_params_diag_covariance(
            dataset["data"],
            centers=params["mean"],
            variances=params["var"],
            assignment=result["cluster_assignment"],
            trace_alpha=result["alpha"],
        )
