# Working on STEVFNs

- Use uv and a project-local environment. Run `uv sync --locked` after checkout.
- Keep the installable package in `src/stevfns`. Type public APIs and use small,
  focused Conventional Commits. Ship tests with behavior changes.
- Run `uv run ruff format --check .`, `uv run ruff check .`, `uv run mypy` and
  `uv run pytest --cov` before handing off. Keep the lockfile in sync.
- Update this file whenever a change establishes a durable design rule or alters
  the development workflow. Keep usage examples in the README and examples folder.
- Keep CI's versions and supported Python range consistent with pyproject.toml.
  Check `uv build --no-sources` and a clean wheel install after packaging changes.
  Exercise runnable examples in tests and compare both backends on shared models.
- Keep hardware experiments under `experiments/gpu/` with dependencies in the
  optional `gpu` group. Never require an adapter to import or test the library.
  Keep generated reports under `benchmark-results/` and publish timings only
  with the adapter, warm-up policy, timing boundaries and accuracy checks.
  Run `uv run --locked --group gpu python experiments/gpu/check.py` for
  hardware-independent checks. A requested GPU must match the adapter used.
  Keep `benchmark.py --cpu-only` free of adapter enumeration and device setup.
  Pass the ring size explicitly across solver, pipeline and reference data.
  Test partial GPU vectors and wrap transfers only within one scenario.
  Keep fixed-work hardware comparisons separate from adaptive planning.
  Eliminate plans only by valid full-scenario bounds or proven dominance.
  Treat time windows as proposals only. Verify flows, prices and storage
  joins against each original full-horizon dispatch LP before accepting it.
  Compare solver forks in isolated environments. TZ-HiGHS and upstream
  HiGHS install the same Python module and must not share an environment.
- Keep external GMPA data in a separate checkout. Run
  `uv run --locked python experiments/gmpa/check.py` without external data.
  For real cases compare the same source revision, replay the solution
  against its original assets and distinguish fresh solves from updates.

## Model conventions

- Keep process definitions solver-independent. A state name is local to one
  process occurrence. Infer components from cost, limits and all arrow rules.
- Invalidate the compiled layout on every network edit. Bind callback values
  afresh on each compile and leave earlier model and result snapshots intact.
- Period spaces occurrences. Arrow delay is destination minus source. Resolve
  inputs at t - delay and outputs at t + delay, including negative delays.
  Never discard a resource endpoint because it falls outside the schedule.
- Use withdrawals minus supplies for compiled residuals. Conservation requires
  zero and curtailment allows nonpositive residuals. Public net inflow uses
  the opposite sign. Test both directions whenever editing incidence logic.
- Share columns across scenarios only for explicitly shared states, never
  across occurrences. Weight costs once and enforce every scenario's rows.
- Keep solver imports inside adapters. Backends must reject unsupported rules
  without relaxing them, preserve column and row ordering, and return only
  optimal solutions. Network.optimize independently checks primal feasibility.
  Retain a native HiGHS basis only across compatible continuous LPs. Rebuild
  on matrix or layout changes and discard failed updates.
- Group repeated CVXPY expressions by tree structure and constant sign. Test
  that grouped rows restore original dual ordering and preserve integer masks.
