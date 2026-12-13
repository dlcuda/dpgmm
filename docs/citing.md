# Citing

If you use `dpgmm` in your research, please cite the software:

```bibtex
@software{dpgmm,
  title  = {dpgmm: Dirichlet process Gaussian mixture models in PyTorch},
  author = {Lampert, Mateusz},
  url    = {https://github.com/dlcuda/dpgmm},
  year   = {2026},
}
```

If you use the complexity or entanglement metrics, please also cite
{cite:t}`jamroz2020bayesian`, who introduced them. The sampler itself
implements the collapsed Gibbs sampler of {cite:t}`neal2000markov` and the
concentration update of {cite:t}`escobar1995bayesian`.
