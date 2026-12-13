# Samplers

```{eval-rst}
.. currentmodule:: dpgmm.samplers
```

Collapsed Gibbs samplers for Dirichlet process Gaussian mixtures
{cite:p}`neal2000markov`. Pick the covariance structure that fits your data:

```{eval-rst}
.. autosummary::
   :nosignatures:

   FullCovarianceCollapsedGibbsSampler
   DiagCovarianceCollapsedGibbsSampler
```

## Full covariance

```{eval-rst}
.. autoclass:: FullCovarianceCollapsedGibbsSampler
   :members: fit, to
```

## Diagonal covariance

```{eval-rst}
.. autoclass:: DiagCovarianceCollapsedGibbsSampler
   :members: fit, to
```

## Shared options

Both samplers accept the options of their base class as keyword arguments.

```{eval-rst}
.. autoclass:: CollapsedGibbsSampler
```
