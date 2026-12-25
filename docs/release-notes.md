# Release notes

## Unreleased

### Screened HiGHS

- The optional PARDISO estimate can refine a proposed plan and its prices
  together. HiGHS can repair a small set of violated rows before trying a
  larger optimization. Each accepted screen must pass the original LP's
  feasibility, objective gap and complementarity checks.
- When correction stalls near an optimum, PARDISO can retry once with
  different units for the estimated decisions. The solver restores their
  units before correction. `backend.last_run.rescale_attempted` records
  whether it tried this step.
- Corrected plans can shed excess capacity along unbounded directions with
  zero cost. The solver holds priced decisions fixed and checks the entire
  revised plan. Optimal dispatch and prices can still vary between solves.
- A borderline infeasibility from a full HiGHS solve can trigger one cold
  retry with presolve disabled and the same feasibility tolerances.
- Inspect `backend.last_run` for correction size, refinement and the number
  of trimmed columns. See the [backend guide](backends.md#screened-highs).

### GMPA experiments

- The [GMPA runner](https://github.com/Eqedos/stevfns/tree/main/experiments/gmpa)
  accepts `--stream` for fresh screened solves with affine assets. It
  compiles one asset at a time and solves the whole network together.
  Use the standard in-memory path for parameter updates.
- Streamed solves can export decisions, flows, balances and costs after
  the source replay passes. Reports separate compilation, optimization,
  replay and export time.
