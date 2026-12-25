# Contributing

Start with Python 3.11 or newer and [uv](https://docs.astral.sh/uv/).
From a checkout, run `uv sync --locked`. This installs the library in editable
mode together with its development dependencies.

## Development loop

1. Reproduce the issue in a small network. Include expected states, costs or
   residuals when possible.
2. Add a regression test in `tests/`. Run a single test with
   `uv run pytest tests/test_network.py -k merge`.
3. Keep graph construction and rule evaluation independent of solver APIs.
   For changes to the shared linear subset, compare both adapters.
4. Run the checks below, then make a small Conventional Commit. Use a scope
   when it clarifies the change, such as `fix(model)` or `feat(scipy)`.

```sh
uv run ruff format --check .
uv run ruff check .
uv run mypy
uv run pytest --cov
uv build --no-sources
```

Use `uv run ruff format .` to apply formatting. CI enforces a combined
statement and branch coverage floor of 90%. Tests execute the runnable
examples. When changing the public API, update those examples and the README.

### Optional local checks

The [pre-commit configuration](.pre-commit-config.yaml) runs the same locked
Ruff and mypy commands as CI. To run it once without installing a Git hook,
use the following command.

```sh
uv run --locked --with pre-commit pre-commit run --all-files
```

To enable the checks on each commit in your checkout, run
`uv run --locked --with pre-commit pre-commit install`. The hooks report
problems without rewriting your files.

### Solver changes

Compare a small shared model with the other supported backends. Check the
objective and feasibility independently. Different optimal plans can have
the same cost. Include a test for the fallback if you change screening.

```sh
uv run --locked --extra screened pytest
uv run --locked --extra screened python experiments/gmpa/check.py
```

On x86-64 Linux or Windows with Python 3.12 or newer, also run
`uv run --locked --extra pardiso pytest`. The GMPA check uses built-in test
assets and needs no external data. Keep private input files and generated
reports out of commits. When reporting speedups, identify the model,
solver options, hardware, repetitions, warm-up policy, timing boundaries
and numerical checks. Use the same case and horizon for both timings.

### Submitting a change

Keep each pull request focused on one problem. Link the issue when relevant
and describe how to reproduce the result. Type and document public APIs.
Summarize user-visible changes in the [release notes](docs/release-notes.md).
Use the [pull request checklist](.github/pull_request_template.md) as a guide.

## Dependencies and releases

Declare runtime dependencies in `[project.dependencies]` and developer tools
in the dev dependency group. Use `uv add` or `uv add --dev` and commit
`uv.lock` with the metadata. Library consumers resolve from the version ranges
in the wheel. Contributors and CI use the locked environment.

Build both the sdist and wheel with `uv build --no-sources`. Verify a clean
wheel install by running an example outside the checkout. Keep the MIT
license and the `py.typed` marker in the distribution.
