# Running GMPA assets in STEVFNs

This CPU experiment reads a **trusted local checkout** of
[MOYA-Analytics/stevfns-gmpa](https://github.com/MOYA-Analytics/stevfns-gmpa).
It executes that checkout's asset definitions and CSV readers. The checkout,
its data and any output files stay outside the installable package.

## Bring another case

Pass the folder name under `data/case_study/` followed by one or more
scenario folder names to both scripts. Each case needs
`Network_Structure.csv`. Each scenario needs `Location_Parameters.csv`,
`Asset_Parameters.csv` and `System_Parameters.csv`, along with the profiles
and budget trajectories expected by the source assets. The scripts record
checksums of the structure and parameter tables so a comparison can detect
edits to untracked cases at the same git revision. Profile files and the
source code still need to match across checkouts.

Omit `--timesteps` to keep the source schedule as written. Explicit
resampling is limited to cases with a common 0 to 600 schedule. Use
`--fresh` when parameter tables differ between scenarios. The translator
supports the continuous asset expressions described below. New asset
rules may require extending the translator. Always run the original
formulation and pass its report to `--reference` when checking a new case.

## Run the 25-year samples

The [parameter test revision](https://github.com/MOYA-Analytics/stevfns-gmpa/tree/d0696fcae99acaaf1da9517446a1e0a361718c3b)
includes the Singapore wind correction. Run both commands against the same
clean checkout. This example samples four days per year. It keeps the original
model's `presolve=off` and sets both HiGHS feasibility tolerances to `1e-9`
to match the screened backend. At 2,400 steps the default tolerances can
produce a cost difference larger than the independent `1e-6` check.
For a shorter first run, change 2400 to 600 throughout. Use a new output
path for each run.

```sh
root="$PWD"
source_dir="$root/../stevfns-gmpa-samples"
report="$root/benchmark-results/gmpa"
git clone --branch dev/params-test https://github.com/MOYA-Analytics/stevfns-gmpa.git "$source_dir"
(
  cd "$source_dir"
  git switch --detach d0696fcae99acaaf1da9517446a1e0a361718c3b
  uv sync --locked
  uv run --locked python "$root/experiments/gmpa/reference.py" sample_collab_4 2C --timesteps 2400 --tight-primal --tight-dual --output "$report/four-2400-source.json"
)
uv run --locked --extra screened python experiments/gmpa/benchmark.py "$source_dir" sample_collab_4 2C --timesteps 2400 --backend screened --defer-gc --repeat 1 --reference "$report/four-2400-source.json" --output "$report/four-2400-screened.json"
```

| Case | Countries | Assets | Shipped scenarios |
| --- | --- | ---: | --- |
| `sample_autarky` | Indonesia | 43 | `2C`, `2.5C` |
| `sample_collab_2` | Indonesia, Malaysia | 40 | `2C` |
| `sample_collab_4` | Singapore, Indonesia, Thailand, Vietnam | 187 | `2C` |

Each 600 steps adds a complete 24-hour day in each of 25 years. These samples
specify 600. Both scripts replace only the common `End_Time` in memory. The asset
definitions still select profiles and set the shipping schedules. Compare
objectives only within a case, scenario, revision and sample size.

Two details affect interpretation at this revision.

- The electricity demand loader samples each file according to its own
  length. Singapore and Indonesia have 25 years each. Thailand and Vietnam
  each have one year, so at 2,400 steps each supplies 100 days from that year.
- The two-country sample still requests `MYS_2050_GW.csv`. Commit `0fc8d89`
  renamed this file to `MY_el_demand.csv` without changing its contents.
  The scripts reject the missing input. For a separate comparison, use a
  disposable checkout of the same revision for both runs, verify the rename
  and create a local alias there. Label the timings with that change.

```sh
(
  cd "$source_dir" || exit 1
  profiles=src/assets/EL_Demand/profiles
  git show "0fc8d89^:$profiles/MYS_2050_GW.csv" | cmp - "$profiles/MY_el_demand.csv" &&
    ln -s MY_el_demand.csv "$profiles/MYS_2050_GW.csv"
)
```

To compare with direct HiGHS on the translated model, use the GMPA
interpreter and point it at this checkout's source. This uses the same
solver build and Python packages as the original. Omit `--presolve off`
to let HiGHS choose its presolve strategy.

```sh
PYTHONPATH="$root/src" "$source_dir/.venv/bin/python" experiments/gmpa/benchmark.py "$source_dir" sample_collab_4 2C --timesteps 2400 --backend highs --presolve off --tight-primal --tight-dual --defer-gc --repeat 1 --reference "$report/four-2400-source.json" --output "$report/four-2400-matched.json"
```

## Reproduce earlier cases

Run the following in Bash from this repository. Use a new report name for
each run. The original case uses the upstream checkout's locked packages.
The local run uses the STEVFNs environment. Both use the same data revision.

```sh
git clone https://github.com/MOYA-Analytics/stevfns-gmpa.git ../stevfns-gmpa
root="$PWD"
report="$root/benchmark-results/gmpa"
(
  cd ../stevfns-gmpa
  git switch --detach 42a8d01944511cabf46bf8ed1d739ac9a80d084b
  uv sync --locked
  uv run --locked python "$root/experiments/gmpa/reference.py" sample_autarky 2.5C 2C 1.5C 3C --output "$report/id-source.json"
)
uv run --locked python experiments/gmpa/benchmark.py ../stevfns-gmpa sample_autarky 2.5C 2C 1.5C 3C --reference "$report/id-source.json" --output "$report/id-local.json"
```

The two shipped Indonesia scenarios have identical parameter CSVs. The
1.5C and 3C cases use the 2C parameter files with the respective additional
CO₂ trajectories from the repository. Each solve is a separate deterministic
planning problem. The 600 ticks sample the 25-year project across five
investment periods. They are not 600 consecutive operating hours.

At the revision above the collaboration sample lacks a matching CO₂ budget
and points at a missing electricity demand file. Use the project's own
`dev/params-test` revision for a complete two-country case. It also changes
vehicle assumptions. Compare objective values only within one revision.

```sh
git -C ../stevfns-gmpa worktree add --detach ../stevfns-pair 76fa20823a0cfcd9f1296206958a439bc3efd79c
(
  cd ../stevfns-pair
  uv sync --locked
  uv run --locked python "$root/experiments/gmpa/reference.py" sample_collab 2C --output "$report/pair-source.json"
)
uv run --locked python experiments/gmpa/benchmark.py ../stevfns-pair sample_collab 2C --reference "$report/pair-source.json" --output "$report/pair-local.json"
```

For the upstream CLI including its CSV export, run
`uv run --locked python run_cases.py --name sample_autarky` from its checkout.
The CLI chooses scenario order from the filesystem. Record the order when
comparing runs since the first solve also compiles the model.

## What the local run does

Each asset is one process occurrence at tick zero with states for dispatch,
stock and investment. The translator accepts real continuous scalar and
vector decisions, including free, nonnegative, nonpositive, fixed and
individually bounded components. It handles affine sums, indexing,
constant weights in vector dot products and division by nonzero constants.
Integer, binary and matrix decisions require a different translation.

Offsets on the asset's input and output
arrows connect to the original resource times. The adapter preserves
location, conversion losses, stock continuity, equality balances and
curtailment overrides. It combines parallel ports at the same endpoint.
For a curtailing resource supplied with capacity minus peak dispatch,
a local peak state bounds each dispatch from above. The same construction
supports an additive charge on a vector's peak in the objective, such as
`rate * cp.max(dispatch) + price * cp.sum(dispatch)`. Here `rate` must be a
nonnegative scalar constant or parameter. A negative rate would reward
overstating the peak, so the importer rejects it. For elementwise
`cp.maximum` and `cp.abs`, use `--backend screened`. The backend can
lift these into LP constraints in convex costs and compatible inequalities.
Exact balance rows still require affine expressions. For example, a
tiered cost can use `cp.sum(cp.maximum(2 * x, 3 * x - 50))`. See the
[supported LP reformulations](../../docs/backends.md#screened-highs).

Some heater definitions include an optional charge
`rate * cp.sum(cp.power(flow, 2))`. The importer accepts this term only
when `rate` is a scalar constant or parameter with value **exactly zero**
and `flow` is a real continuous decision. It preserves the decision and
its bounds. Even a tiny nonzero coefficient requires a different solver.
Rebuild the network when changing a cost parameter.

Each series starts from scratch and includes all samples, including the
first. Further scenarios reuse the network only when their three parameter
files match. The first timer includes reading inputs and constructing the
source assets. The second covers translation into STEVFNs. The optimize
timer covers compilation, solving, independent feasibility checks and
objective evaluation. Total time excludes imports, CSV export and the
additional audit. Use `--fresh` to rebuild for each scenario. The JSON
records all per-scenario times and the median total across series.
For a single scenario or a fresh run, the importer releases the source
graph after recording every original flow, cost and decision expression.
Source replay still uses those expressions. When reusing a model across
scenarios it retains the loader for subsequent budget changes.
For large asset graphs, use `--defer-gc` to postpone Python's cyclic
garbage collection until the end of each series. This can increase peak
memory, especially with `--fresh`. The flag affects the local benchmark
process only. Compare `series_wall_s` for elapsed time including source
replay, checks, reporting and the deferred collection. The per-scenario
`total_s` still ends after objective evaluation.
For the original model, `total_s` includes the structure and network build
only on the first scenario. `solve_call_s` includes CVXPY compilation.
`highs_s` on both paths is the native HiGHS run time for that solve alone.
Use a separate process per scenario and `--repeat 1` for fresh process
timings. To measure an update, pass `sample_autarky 2C 2.5C` on both sides.
For long runs, add `--solver-log PATH` to either HiGHS command to record
iteration counts and remaining infeasibilities. Use a new log file per
command. Logging is off by default and its overhead is included when enabled.
If HiGHS reports optimality but the independent balance check fails,
rerun both commands with `--tight-primal` and new report paths. This sets
HiGHS' primal feasibility tolerance to 1e-9. Keep these measurements
separate from the defaults. The original acceptance checks stay in force.
If the source objective misses the threshold on otherwise matching inputs,
run the original model again with `--tight-primal --tight-dual` to set both
feasibility tolerances to 1e-9. Use the new reference with the screened
backend or set the same flags on the direct HiGHS run. The JSON records
each explicit tolerance. A null value means the solver used its default.
Add `--backend highs` to use the optional direct HiGHS adapter across
successive budgets with the same network. Use `uv run --locked --extra highs`
for that command. The default SciPy backend starts a fresh LP each time.
For a solver comparison, use `--backend highs --solver ipm` or
`--backend highs --solver hipo` in an environment with the corresponding
solver available. HiPO requires matching extras. Keep upstream HiGHS and
TZ-HiGHS in separate environments. Both supply the same `highspy` module.

For `--backend screened`, the `screening` record distinguishes a certified restricted solve
(`screened`), an ineligible problem solved directly (`direct`), a full
solve after an unsuccessful attempt (`fallback`) and a new solve using the
previous LP (`updated`). The backend sets both native feasibility tolerances
to 1e-9. Use `optimize_s` to include the interior estimate, all HiGHS calls
and the full optimality check. The `highs_s` field counts only time spent
inside HiGHS, including unsuccessful trials.

### Lower memory use for fresh LPs

Add `--stream` to a fresh `--backend screened` run to compile one asset at
a time. The importer indexes each asset's STEVFNs states as it reads
the cost, limits and flows. It keeps the sparse coefficients and source
variable map. All assets, network links and periods participate in one
optimization. The program checks every assembled row and bound, then
replays the decisions on the original GMPA assets.

```sh
uv run --locked --extra screened python experiments/gmpa/benchmark.py "$source_dir" sample_collab_4 2C --timesteps 2400 --backend screened --stream --defer-gc --repeat 1 --reference "$report/four-2400-source.json" --output "$report/four-2400-stream.json"
```

Use this option for affine asset rules, including supported peak charges.
Add `--export "$report/stream-tables"` to save the four CSVs after the
checks pass. The exporter revisits one asset at a time to label its values
and reads prices from the global solve. It does not run another solver.
Leave out `--export` for timing alone to skip retaining the table index.

Use the standard path for parameter updates and piecewise rules that
require the backend to lift expressions. Multiple streamed scenarios require
`--fresh`. In a streamed report, `translate_s` includes sparse compilation.
Compare `total_s` across paths to include all compilation. The separate
`export_s` field includes the time to reconstruct the local labels.

### Parallel CPU option

On x86-64 Linux or Windows with Python 3.12 or newer you can use PARDISO
for the interior estimate. The `pardiso` extra includes the screened
backend and adds PyDiso and Intel MKL. SuperLU remains the default.
Try the example below in Bash, using the same reference as above.

```sh
MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 KMP_BLOCKTIME=0 MKL_DYNAMIC=FALSE uv run --locked --extra pardiso python experiments/gmpa/benchmark.py "$source_dir" sample_collab_4 2C --timesteps 2400 --backend screened --factorization pardiso --defer-gc --repeat 1 --reference "$report/four-2400-source.json" --output "$report/four-2400-pardiso.json"
```

The report records the selected factorization, package versions and thread
environment. Use the same thread settings, repeat count and `--defer-gc`
choice for comparisons. Compare `total_s` for a fresh run and
`series_wall_s` for a complete set of updates including replay and cleanup.
The first update may also prepare a dual basis if the initial solve used
certified prices directly. See the [backend notes](../../docs/backends.md#optional-parallel-cpu-factorization).

### Export and replay

Add `--export "$report/tables"` to the local command to write checked
`states.csv`, `flows.csv`, `balances.csv` and `costs.csv` files. Choose a new
directory separate from the JSON report and log. The first scenario in
the first series goes under `tables/1/1/`, the next under `tables/1/2/`.
Each CSV has a scenario column. Use `resource_time` in the flow table for
the actual hour of an arrival or withdrawal. Asset occurrences are placed
at zero and the dispatch index is part of each state name. These are
STEVFNs tables, including auxiliary peak states introduced by the importer.
The JSON records `tables` and `export_s` for each scenario. CSV writing is
included in `series_wall_s` and excluded from `total_s`.

The audit checks each decision against the source variable's domain and
sends the returned values through the original expressions, including
each maximum before reformulation. Source bounds, balances and costs
must agree to an absolute tolerance of 1e-6. Providing `--reference`
also requires agreement with the separate optimal solve at that tolerance.
Use `uv run --locked python experiments/gmpa/check.py` to test the mapping on
both backends without downloading data.
