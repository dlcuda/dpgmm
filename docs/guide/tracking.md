# Experiment tracking

`dpgmm` logs runs to [Weights & Biases](https://wandb.ai) when it finds W&B
credentials. There is nothing to configure in code.

## Turning it on

Log in once, or export an API key:

```bash
wandb login
# or
export WANDB_API_KEY=<your key>
```

Every `fit` then starts a W&B run, and finishes it when sampling ends. Without
credentials, tracking is skipped and the sampler runs as usual.

To turn tracking off on a machine that has credentials, set

```bash
export WANDB_MODE=disabled
```

## Naming runs

:::{list-table}
:header-rows: 1
:widths: 30 70

* - Variable
  - Meaning
* - `WANDB_PROJECT`
  - Project name. Defaults to `dpgmm`.
* - `WANDB_ENTITY`
  - Team or user that owns the project.
* - `WANDB_RUN_NAME`
  - Name of the run. W&B picks one if not set.
:::

## Logged metrics

The run's config holds the sampler's options: `init_strategy`,
`init_clusters_num`, `prior_clusters_num` (`None` for the default),
`batch_size`, `a`, `b`, the initial `alpha`, `alpha_update`, `device` and, for
the full covariance, `cholesky_backend`.

Every iteration in which the log-likelihood is computed (see
`skip_epochs_ll_calc`) logs:

`num_clusters`
: The number of clusters.

`alpha`
: The current concentration.

`log_likelihood`
: The log-likelihood of the current assignment. The full-covariance sampler
  draws a mean and covariance for every cluster from its posterior and sums
  $\log \mathcal{N}(x_i \mid \mu_{z_i}, \Sigma_{z_i})$ over the points, so the
  value is noisy. The diagonal sampler sums the log-densities of the points
  under their clusters' posterior predictive Student-t distributions. Either way
  it is a summary of the fit, useful to see when the chain has settled, and not
  the marginal likelihood of the model.

The same values are printed to the log when `verbose=True`.
