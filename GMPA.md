# Run a GMPA case with STEVFNs

This walkthrough solves the four-country `2C` sample on a CPU, exports
decisions and prices, and shows how to check the answer against the original
GMPA model. You can also point the runner at a case you already have.

For the four-thread configuration used in the [benchmarks](docs/gmpa/benchmarks.md),
follow [step 1](#1-set-up-two-folders) and then [run with PARDISO](#optional-faster-cpu-solve).
Use the full walkthrough to compare a case with an independent GMPA solve.

## 1. Set up two folders

Use Git and [uv](https://docs.astral.sh/uv/). Run these commands in a new
working directory. They work in Bash and PowerShell. The solver is on
`main`. These commands select the published solver and the same GMPA
inputs used in the benchmarks. Each project keeps its own Python environment.

```sh
git clone --branch main --single-branch https://github.com/Eqedos/stevfns.git stevfns
git -C stevfns switch --detach dae77abc446bb59ced6c915761dccc4c60c2a93c
git clone --branch dev/params-test --single-branch https://github.com/MOYA-Analytics/stevfns-gmpa.git stevfns-gmpa
git -C stevfns-gmpa switch --detach f5926e3d42dfdc27a16be18843a64b7f809ee11e
cd stevfns
uv sync --locked --extra screened
uv run --locked --extra screened python experiments/gmpa/check.py
```

The last command checks a small built-in model. Look for a line ending
in `passed.` If you already have a trusted GMPA checkout, you can skip the
second clone and the detached checkout. Substitute its path for
`../stevfns-gmpa` throughout. The runner executes the asset code from
that directory.

On Windows the screened solver uses the ordering routines included with
SuperLU or PARDISO. You can use the same commands without installing
PyMetis or a C++ compiler.

## 2. Solve one case and save the tables

From the `stevfns` folder, run this command once.

```sh
uv run --locked --extra screened python experiments/gmpa/benchmark.py ../stevfns-gmpa sample_collab_4 2C --timesteps 600 --backend screened --stream --defer-gc --repeat 1 --output benchmark-results/gmpa/four.json --export benchmark-results/gmpa/four-tables
```

This sample has 187 assets in Singapore, Indonesia, Thailand and Vietnam.
The number printed after `2C` is the objective in billion USD. The runner
checks the original asset balances and cost before exporting the solution.

Both compilation routes produce one STEVFNs linear program. The standard
route builds a `Network` in memory. The `--stream` option assembles the
same equations one asset at a time to save memory. The solver optimizes
the complete network and all sampled hours together. The exporter uses
the same solution to rebuild asset labels as it writes each file.
Omit `--export` to time a solve without writing the tables.

Open `benchmark-results/gmpa/four-tables/1/1/`. The two numbers select
the first run and its first scenario.

| File | What to look at |
| --- | --- |
| `costs.csv` | Sum `weighted_cost` to reproduce the objective. |
| `flows.csv` | Group by `resource` and `resource_time` for arrivals and withdrawals. The process time is zero because each asset holds its whole trajectory. |
| `balances.csv` | Check `net_inflow`, `curtailment` and `dual` at each resource and time. The dual is for withdrawals minus supplies. |
| `states.csv` | Inspect dispatch, investment and stock by asset and indexed state name. The importer also adds upper bounds on peak use. |

The JSON report is at `benchmark-results/gmpa/four.json`. Open
`runs[0][0]` for the scenario. Check `source_violation` and
`source_objective_difference` against the absolute tolerance of `1e-6`.
These measure agreement with the original bounds, balances and cost at
the returned decisions. To compare with an independent optimum, run step 3.

Use a **new JSON name and export directory** on each run. Omit `--export`
for timings alone. All generated files under `benchmark-results/` are
ignored by Git.

### Read investments and operating values

In `states.csv`, group by asset before interpreting the indexed state name.
In the supplied stock assets, `new_capacity` gives additions by investment
period and `carryover` gives capacity carried forward. The importer can add
a `peak[...]` state to represent a limit. It can be higher than actual use
when spare capacity is free. To report realized peaks, take the maximum of
the relevant operating series over the asset’s period using the same
units and direction. Distinguish a shipment from its arrival when there
is a transport delay.

The solver checks optimal cost and feasibility. It may return a different
optimal schedule or a different set of prices. If particular investments,
hourly trades or prices affect your conclusion, compare those values as
well as the total cost. The [decision comparison](docs/gmpa/benchmarks.md#does-the-answer-change)
shows the differences measured on the supplied four-country case.

### Read an electricity price

In `balances.csv`, filter to `resource = EL@0` and `time = 0`. In this
sample, `EL` means electricity and location `0` is Singapore. Look up
the location number in the scenario's `Location_Parameters.csv` for
other countries. Use `resource_time = 0` in `flows.csv` to see which
assets supplied or withdrew electricity at that time.

The `dual` estimates how much the objective changes per additional unit
withdrawn at that balance. For a small increase of 0.001 model units,
multiply `dual` by 0.001 to estimate the change in billion USD.
An extra withdrawal can cost zero when power is being curtailed.
The objective already reflects the model's sampling and cost weights.
Check those weights and the flow units before converting to USD/MWh.
For a large change, solve the modified case again.

To inspect the same row in Python, run
`uv run --locked --extra screened python` from `stevfns` and paste

```python
import pandas as pd

balances = pd.read_csv("benchmark-results/gmpa/four-tables/1/1/balances.csv")
hour = balances.set_index(["resource", "time"]).loc[("EL@0", 0)]
print(hour[["inflow", "outflow", "curtailment", "dual"]])
print("Estimated cost change in billion USD", 0.001 * hour["dual"])
```

Type `exit()` to return to the terminal.

## 3. Compare with the original model

The original solve can take considerably longer. Run it from the **GMPA
folder** so it uses GMPA's own dependencies. Then return to the solver
folder and pass the reference report to the same case, scenario and horizon.
The two tolerance flags set HiGHS' primal and dual feasibility tolerances
to `1e-9`, matching the screened solver. This matters in particular for
the 2,400-step case.

```sh
cd ../stevfns-gmpa
uv sync --locked
uv run --locked python ../stevfns/experiments/gmpa/reference.py sample_collab_4 2C --timesteps 600 --tight-primal --tight-dual --output ../stevfns/benchmark-results/gmpa/four-original.json
cd ../stevfns
uv run --locked --extra screened python experiments/gmpa/benchmark.py ../stevfns-gmpa sample_collab_4 2C --timesteps 600 --backend screened --stream --defer-gc --repeat 1 --reference benchmark-results/gmpa/four-original.json --output benchmark-results/gmpa/four-checked.json
```

Compare `objective` and `reference` in the checked report. The run stops
if the absolute difference reaches `1e-6`. Keep both checkouts and input
files unchanged between runs. The scripts compare the GMPA commit,
case, scenario, horizon and input table checksums. Profile files must
also match. Multiple optimal schedules can have the same cost.

If the comparison fails, check the inputs and sample size first. If you
already have an original run that used default tolerances, keep that file
and run step 3 with fresh output paths. Report a speedup only when the
comparison passes.

### Optional faster CPU solve

On x86-64 Linux or Windows with Python 3.12 or newer, try PARDISO for
the estimate. It adds a large Intel MKL download on the first run.
The regular command above works without MKL. Neither command needs a GPU.

Start with four MKL threads. In a **Bash** terminal in `stevfns`, run

```sh
export MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 KMP_BLOCKTIME=0 MKL_DYNAMIC=FALSE
```

In **PowerShell**, set the same options with

```powershell
$env:MKL_NUM_THREADS = "4"
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
$env:KMP_BLOCKTIME = "0"
$env:MKL_DYNAMIC = "FALSE"
```

For a first run from the `stevfns` folder, use the command below. It
includes the independent replay of costs, bounds and resource balances
using the original GMPA expressions.

```sh
uv run --locked --extra pardiso python experiments/gmpa/benchmark.py ../stevfns-gmpa sample_collab_4 2C --timesteps 600 --backend screened --factorization pardiso --stream --defer-gc --repeat 1 --output benchmark-results/gmpa/four-parallel.json
```

For a separate comparison with the independent optimum from step 3,
append `--reference benchmark-results/gmpa/four-original.json` and use
a new output filename. Compare `total_s` with the checked run above.
Run one benchmark at a time.
The benchmark used four distinct CPU cores. If other work is keeping the CPU
busy, try one or two MKL threads.
If you need the output tables,
add `--export benchmark-results/gmpa/four-parallel-tables`. The JSON records
the selected factorization and thread settings. Close the terminal to clear
these settings.

Look at `runs[0][0].screening` in the report. A close estimate can let
HiGHS repair a small number of balances. The solver then checks the
entire plan and prices against the original costs and constraints.
The [benchmark notes](docs/gmpa/benchmarks.md#where-the-speedup-comes-from)
explain why this can save time and when a larger solve is needed. The
[600-step comparison](docs/gmpa/benchmarks.md#release-check-at-600-steps)
shows the effect of the extra estimate on a difficult case.

## 4. Change the case or horizon

- **More time steps** — Each additional 600 steps adds one complete
  24-hour day in each of the 25 planning years. Use 600, 1,200 or 2,400
  for one, two or four sampled days per year. Use plain integers on the
  command line, such as `--timesteps 8400`. A reference must use the same
  horizon. See [what the calendar means](docs/gmpa/benchmarks.md#what-the-calendar-means)
  before running a larger case.
- **Your own case** — Replace `sample_collab_4` with its folder name under
  `data/case_study/` and `2C` with its scenario folder name. Omit
  `--timesteps` on both commands to preserve the source schedule. Check
  the [required CSV files](experiments/gmpa/README.md#bring-another-case).
- **Indonesia and Malaysia** — At the pinned revision,
  `sample_collab_2 2C` works with the supplied Malaysian electricity
  profile. The filename workaround in the older example only applies
  to the earlier GMPA revision used there.
- **Indonesia with two budgets** — Run the following from `stevfns`.
  The second scenario reuses the model for a budget change. Add
  `--fresh` for separate builds or when technology inputs differ.
  For several independent streamed solves, add both `--fresh` and
  `--stream`. Leave both off to reuse the model for a budget update.

```sh
uv run --locked --extra screened python experiments/gmpa/benchmark.py ../stevfns-gmpa sample_autarky 2C 2.5C --timesteps 600 --backend screened --defer-gc --repeat 1 --output benchmark-results/gmpa/indonesia.json --export benchmark-results/gmpa/indonesia-tables
```

Look in `1/1/` for `2C` and `1/2/` for `2.5C`.

## 5. Work with the results in Python

For interactive analysis without CSV files, start Python from the runner
folder. The adapter lives in the repository. These commands start in the
`stevfns` folder.

```sh
cd experiments/gmpa
uv run --locked --extra screened python
```

Paste this example into the Python prompt. It reuses the same network
and solver for Indonesia's two budgets.

```python
from pathlib import Path

import stevfns as st
from adapter import load_case

source = Path("../../../stevfns-gmpa").resolve()
case = load_case(source, "sample_autarky", "2C", timesteps=600)
network, decisions = case.network()
solver = st.ScreenedHighsBackend()

first = network.optimize(backend=solver)
print("2C", first.objective, solver.last_run.method, case.audit(first, decisions))

case.select("2.5C")
second = network.optimize(backend=solver)
print("2.5C", second.objective, solver.last_run.method, case.audit(second, decisions))
print(second.balances.head())
print(second.costs.sort_values("weighted_cost", ascending=False).head())
```

The two numbers in each audit are the largest bound or balance violation
and the absolute cost difference. Run the audit before changing the budget.
`first` retains its original results. In memory, each solve has one scenario
called `base`. The CSV exporter labels it with the GMPA name instead. For
different technology inputs, load a new case. Type `exit()` and then run
`cd ../..` to return to `stevfns`.

## Interpret the solver choice

The runner translates supported continuous GMPA assets into linear programs.
It accepts scalar and vector decisions with signed or fixed bounds.
The screened backend can represent peak limits, nonnegative peak charges,
absolute penalties and convex tiered costs exactly in the supported
directions. A heater can include a disabled sum of squared flows if its
coefficient is exactly zero. A nonzero coefficient needs a quadratic solver.
Integer investment choices and general nonlinear rules are outside this
solver's scope. Keep those decisions in the original model unless your
team has validated a continuous formulation for the case.

Use `--stream` for fresh screened solves with affine rules, including
peak charges handled by the importer. Omit it for updates or piecewise
rules that need extra solver variables. The [importer notes](experiments/gmpa/README.md#lower-memory-use-for-fresh-lps)
cover these choices.

The importer reads expressions from the asset definitions. A new
expression can need a translation rule even if its mathematics is linear.
An unsupported expression stops translation. The full LP fallback applies
only to models that translated successfully. Rebuild the network after
changing technology inputs or costs. Compare any new formulation with
the original on a small, representative horizon first.

| `screening.method` | Meaning |
| --- | --- |
| `screened` | A correction or a restricted solve passed the full LP checks. `certificate` records the four errors. |
| `direct` | HiGHS solved the full problem immediately, common on small cases. |
| `fallback` | The estimate or its checks failed, so HiGHS solved the full problem. |
| `updated` | HiGHS reoptimized the existing LP after a change. |

For a successful screen, check these fields in the same object.

| Field | What it tells you |
| --- | --- |
| `rescale_attempted` | A correction stalled close to an optimum. PARDISO tried the estimate once more in different units. The solver restored the original units before checking the solution. |
| `corrected_estimate` | HiGHS adjusted a proposed plan and the result passed all checks. |
| `correction_rows` | Rows in the last successful correction. The original LP size is in `runs[0][0].rows`. |
| `refined_estimate` | A further numerical step improved the plan used for correction. |
| `refined_prices` | That step also updated the proposed prices. |
| `trimmed_columns` | Number of changes above 1e-7 from removing excess in zero-cost decisions after the correction. |
| `certified_estimate_prices` | The proposed prices passed the full checks with the returned decisions. |

Compare `total_s` across fresh runs and compare budget updates separately.
It covers loading, translation, solving and evaluating the result. It
excludes imports, source replay and CSV export. Use `series_wall_s` for
the whole measured series including replay, export and deferred garbage
collection. In streamed mode, sparse compilation is in `translate_s`.
Use `optimize_s` to see how long the numerical work and checks took.
The narrower `highs_s` field omits the interior estimate and the external
checks. If memory is tight, omit `--defer-gc`. For direct HiGHS, remove
`--stream` and `--factorization pardiso`, replace `--backend screened` with
`--backend highs --presolve off` and choose new output names.
