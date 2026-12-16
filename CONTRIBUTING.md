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

## Dependencies and releases

Declare runtime dependencies in `[project.dependencies]` and developer tools
in the dev dependency group. Use `uv add` or `uv add --dev` and commit
`uv.lock` with the metadata. Library consumers resolve from the version ranges
in the wheel. Contributors and CI use the locked environment.

Build both the sdist and wheel with `uv build --no-sources`. Verify a clean
wheel install by running an example outside the checkout. Keep the MIT
license and the `py.typed` marker in the distribution.
