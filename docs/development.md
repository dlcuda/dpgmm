# Development

`dpgmm` uses [uv](https://docs.astral.sh/uv/) for dependencies and
[Task](https://taskfile.dev) for common commands.

```bash
git clone https://github.com/dlcuda/dpgmm.git
cd dpgmm
uv sync --all-groups
uv run pre-commit install
```

## Common tasks

:::{list-table}
:header-rows: 1
:widths: 35 65

* - Command
  - What it does
* - `uv run task run-tests`
  - Run the test suite with pytest.
* - `uv run task lint`
  - Format and lint with Ruff, fixing what it can.
* - `uv run task check-all`
  - Lint, run the security audits (Bandit, Safety) and check complexity (Xenon).
* - `uv run task build-docs`
  - Build this site into `docs/_build/html`. Warnings are errors.
* - `uv run task serve-docs`
  - Build the site and serve it on <http://localhost:8000>.
* - `uv run task build`
  - Build the sdist and wheel.
:::

Tests of the Triton kernels need CUDA and are skipped elsewhere.

Set `WANDB_MODE=disabled` if you have W&B credentials and don't want test runs
to be tracked.

## Documentation

The docs are written in Markdown ([MyST](https://myst-parser.readthedocs.io))
under `docs/` and built with Sphinx. The API reference is generated from the
Google-style docstrings, which may contain math as `$...$` or `$$...$$`.
Every push to `main` publishes the site to GitHub Pages.

## Releases

Publishing a GitHub release tagged `vX.Y.Z` uploads version `X.Y.Z` to PyPI.
Record the changes in [](changelog.md) first.
