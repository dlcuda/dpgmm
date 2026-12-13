import torch

from dpgmm.datasets import GaussianDataGenerator
from dpgmm.samplers import FullCovarianceCollapsedGibbsSampler

data_generator_full = GaussianDataGenerator(cov_type="full")
data = data_generator_full.generate(n_points=256, data_dim=2, num_components=4)
data_tensor = torch.as_tensor(data["data"])

# Save a snapshot every 5 iterations (and always after the last one).
sampler = FullCovarianceCollapsedGibbsSampler(
    init_strategy="init_data_stats",
    init_clusters_num=10,
    skip_epochs_logging=5,
)
sampler.fit(iterations_num=25, data=data_tensor, out_dir="out/save_and_load")

# Resume from the last snapshot (iteration 24) and run up to iteration 50.
sampler_restored = FullCovarianceCollapsedGibbsSampler(
    init_strategy="init_data_stats",
    init_clusters_num=10,
    skip_epochs_logging=5,
    restore_snapshot_pkl_path="out/save_and_load/cgs_24.pkl",
)
result = sampler_restored.fit(
    iterations_num=50, data=data_tensor, out_dir="out/save_and_load"
)
print(f"Clusters after resuming: {len(result['cluster_assignment'])}")
