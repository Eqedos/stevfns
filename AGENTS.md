# Working on STEVFNs

- Use uv and a project-local environment. Run `uv sync --locked` after checkout.
- Keep the installable package in `src/stevfns`. Type public APIs and use small,
  focused Conventional Commits. Ship tests with behavior changes.
- Run `uv run ruff format --check .`, `uv run ruff check .`, `uv run mypy` and
  `uv run pytest --cov` before handing off. Keep the lockfile in sync.
- Update this file whenever a change establishes a durable design rule or alters
  the development workflow. Keep usage examples in the README and examples folder.
