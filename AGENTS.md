# Working on STEVFNs

- Use uv and a project-local environment. Run `uv sync --locked` after checkout.
- Keep the installable package in `src/stevfns`. Type public APIs and use small,
  focused Conventional Commits. Ship tests with behavior changes.
- Run `uv run ruff format --check .`, `uv run ruff check .`, `uv run mypy` and
  `uv run pytest --cov` before handing off. Keep the lockfile in sync.
- Update this file whenever a change establishes a durable design rule or alters
  the development workflow. Keep usage examples in the README and examples folder.
- Record user-visible changes in `docs/release-notes.md`. Keep optional
  pre-commit hooks aligned with CI and use the project's locked tools.
- Keep CI's versions and supported Python range consistent with pyproject.toml.
  Check `uv build --no-sources` and a clean wheel install after packaging changes.
  Exercise runnable examples in tests and compare both backends on shared models.
- Keep hardware experiments under `experiments/gpu/` with dependencies in the
  optional `gpu` group. Never require an adapter to import or test the library.
  Keep generated reports under `benchmark-results/` and publish timings only
  with the adapter, warm-up policy, timing boundaries and accuracy checks.
  Run `uv run --locked --group gpu python experiments/gpu/check.py` for
  hardware-independent checks. A requested GPU must match the adapter used.
  Compare solver forks in isolated environments. TZ-HiGHS and upstream
  HiGHS install the same Python module and must not share an environment.
- Keep external GMPA data in a separate checkout. Run
  `uv run --locked python experiments/gmpa/check.py` without external data.
  For real cases match the source revision, case, scenario and sampling
  horizon. Scale the 25-year samples in 600-step blocks in memory, preserving
  trade periods and delays. Replay the solution against its original assets
  and distinguish fresh solves from updates. Preserve each source variable's
  shape and bounds, including unused components. Check source domains without
  projecting the returned values before replay.
  For streamed GMPA solves, compare the assembled LP with the full compiler.
  Preserve row, column and coefficient order, including the source variable
  map. Index cost terms, unused states, limits, inputs and outputs in this
  order within each occurrence. Combine asset contributions
  before checking fixed balances and keep the one-shot solve independent
  of update sessions. For streamed exports, label decisions one asset
  at a time, keep prices in global balance order and compare all four
  tables against the regular renderer for the same solution.
  In the GMPA importer, accept a disabled sum of squares only after checking
  that its source coefficient is exactly zero. Preserve its decision domain.
  Rebuild the network when cost parameters change.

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
- Treat interior estimates as hints. Check screened solutions against every
  original row, column and bound, including dual feasibility, objective gap
  and complementarity. Fall back to the full LP if certification fails.
  A correction LP only proposes a plan. Certify the economic objective and
  original prices independently and never reuse the correction basis.
  After each partial correction, check all rows for new violations and
  include all eligible decisions touching the expanded row set.
  Preserve the original estimate and prices when refining feasibility.
  Check a joint prediction with its own prices. Retry the original point
  and prices if the refined proposals fail certification.
  A change of units is local to the estimate. Restore standard-form
  decisions before correction and certify in the original LP units.
  Retain the first estimate for restricted economic trials.
  To trim excess after correction, hold all nonzero-cost decisions fixed
  and move only toward zero along feasible, unbounded directions. Keep
  the certified plan unless its replacement passes the same checks.
  When confirming a borderline HiGHS infeasibility, discard the old basis,
  keep the original tolerances and independently certify the full retry.
  Run `uv run --locked --extra screened pytest` to exercise nested dissection.
  Keep PARDISO optional and reuse its symbolic analysis only within a fixed
  Newton pattern. Test both factorizations with `uv run --locked --extra
  pardiso pytest` on x86-64 Linux or Windows with Python 3.12+. Always
  reoptimize the full LP after preparing a basis for a parameter update.
  Keep Windows installs independent of PyMetis builds. Test both sparse
  factorizations without PyMetis and preserve the original LP ordering.
- Lift convex piecewise linear rules only in a direction where lowering
  the auxiliary variable preserves feasibility and cannot increase cost.
  Keep equality rows affine. Check the projected solution and objective
  against the original rules and keep auxiliary columns and prices private.
- Group repeated CVXPY expressions by tree structure and constant sign. Test
  that grouped rows restore original dual ordering and preserve integer masks.
