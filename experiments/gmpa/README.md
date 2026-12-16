# Running GMPA assets in STEVFNs

This CPU experiment reads a **trusted local checkout** of
[MOYA-Analytics/stevfns-gmpa](https://github.com/MOYA-Analytics/stevfns-gmpa).
It executes that checkout's asset definitions and CSV readers. The checkout,
its data and any output files stay outside the installable package.

## Compare the same case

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

Each asset is one process occurrence at tick zero with a named vector of
states for dispatch, stock and investment. Offsets on its input and output
arrows connect to the original resource times. The adapter preserves
location, conversion losses, stock continuity, equality balances and
curtailment overrides. It combines parallel ports at the same endpoint.
For a curtailing resource supplied with capacity minus peak dispatch,
a local peak state bounds each dispatch from above. Other uses of maxima
are rejected. The experiment supports these two samples only.

Each series starts from scratch and includes all samples, including the
first. Further scenarios reuse the network only when their three parameter
files match. The first timer includes reading inputs and constructing the
source assets. The second covers translation into STEVFNs. The optimize
timer covers compilation, solving, independent feasibility checks and
objective evaluation. Total time excludes imports, CSV export and the
additional audit. Use `--fresh` to rebuild for each scenario. The JSON
records all per-scenario times and the median total across series.
Add `--backend highs` to use the optional direct HiGHS adapter across
successive budgets with the same network. Use `uv run --locked --extra highs`
for that command. The default SciPy backend starts a fresh LP each time.

The audit sends the decisions back through the original expressions,
including each maximum before reformulation. Source balances and costs
must agree to an absolute tolerance of 1e-6. Providing `--reference`
also requires agreement with the separate optimal solve at that tolerance.
Use `uv run --locked python experiments/gmpa/check.py` to test the mapping on
both backends without downloading data.
