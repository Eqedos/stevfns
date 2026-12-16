# Benchmark a Radeon RX 9070 XT

This experiment compares two ways to screen six investment plans for a
ring of energy zones. One runs threaded CPU code with Numba. The other
runs a WGSL compute shader with wgpu. Both use the same FP64 checks and CPU
network solver to finish the remaining plans, with a HiGHS fallback.
These scripts are separate from the installable STEVFNs library.

## Run from the repository root

You need Git, [uv](https://docs.astral.sh/uv/getting-started/installation/)
and a graphics driver exposing Vulkan on the target GPU. The locked
experiment group installs wgpu, Numba and highspy. You can run this
experiment without CUDA, ROCm or a separate Vulkan SDK.

```sh
git clone https://github.com/Eqedos/stevfns.git
cd stevfns
uv sync --locked --group gpu --python 3.14
uv run --locked --group gpu pytest -q
uv run --locked --group gpu python experiments/gpu/check.py
uv run --locked --group gpu python experiments/gpu/benchmark.py --list-adapters
```

For a CPU-only run, pass `--cpu-only` to `benchmark.py`. This runs the
same checked planning workload without enumerating or opening a graphics
adapter. It overrides GPU environment variables and rejects explicit GPU
options. The JSON contains CPU results only. Use this mode to isolate
display or driver issues before attempting GPU benchmarks.

For the GPU comparison, check for a physical RX 9070 XT with Vulkan. A separate integrated GPU
may also appear. The next command refuses to substitute a different GPU.
The adapter filter ignores case and spaces. If the driver reports a
different name, verify the physical card before changing the filter.

```sh
uv run --locked --group gpu python experiments/gpu/benchmark.py --device "9070 XT" --backend Vulkan --output benchmark-results/9070xt.json
uv run --locked --group gpu python experiments/gpu/report.py benchmark-results/9070xt.json
```

Pass `--zones 10` for a ten-zone ring. Eight is the default. Each location
can transfer energy to the next, with the last connected to the first.
The synthetic profiles spread the daily cycle evenly around the ring.
Changing zone count changes the data, so use matching reference reports.

The fused kernel runs all PDHG iterations in one GPU dispatch for up to
256 hours with eight zones or 170 hours with ten. Longer horizons use
overlapping time tiles with up to 20 iterations per dispatch. Both kernels
handle 2 to 32 zones. Larger rings use the step kernel, subject to device
buffer and dispatch limits. Use `--kernel step` to reproduce the original
dispatch per iteration. The JSON records the selected kernel. The laptop
reference files use the step kernel.
`stress.py` compares the two kernels before checking the fused path
against exhaustive dispatch. The default `--finish forest` uses a dual
simplex solver for this bounded network. Pass `--finish highs` to use
the original LP refinement on both paths.
When there are more workers than scenarios, long horizons can also
use overlapping windows to propose a solution. Every accepted dispatch
must pass checks over the entire horizon, including storage between windows.
Use `--workers 1` to benchmark a single scenario without this step.

Use `--adaptive` to compare two ways to solve the same planning problem
with less work. Both screen capacities with feasible inventory schedules
and price bounds. The CPU uses these schedules directly, while the GPU
runs PDHG only for surviving plans. This compares algorithms. Omit
`--adaptive` for identical PDHG work on both devices. The JSON records the
choice. A capacity that can be ruled out up front may need no GPU work.

```sh
uv run --locked --group gpu python experiments/gpu/benchmark.py --adaptive --zones 10 --workers 8 --scenarios 4 16 64 --device "9070 XT" --backend Vulkan --output benchmark-results/adaptive-ten.json
```

An existing output file is preserved. Choose a fresh name for a rerun.
If Vulkan is unavailable on Windows but the card appears under D3D12, try
`--backend D3D12` and label the API difference. Other GPU scripts accept
`STEVFNS_GPU` and `STEVFNS_BACKEND` environment variables. In PowerShell
set `$env:STEVFNS_GPU = "9070 XT"` and `$env:STEVFNS_BACKEND = "Vulkan"`
before using those scripts. Without filters they prefer discrete hardware.

## Interpret the comparison

These are warm wall-clock medians in milliseconds, from
[the reference file](reference-860m.json) on a Ryzen AI 7 350 and Radeon
860M under Windows. The CPU and GPU columns use the same specialized
algorithm. Stock `Network.optimize()` takes a different path.

| Scenarios | CPU screen | GPU screen | CPU path total | GPU path total | Optimal cost |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 44.46 | 28.80 | 88.53 | 66.05 | 4147.86867182 |
| 16 | 136.19 | 92.44 | 298.04 | 250.65 | 4149.52733373 |

Both choose three units per zone. Settings are seed 23, eight zones,
168 hours, 1,000 PDHG steps, eight CPU screening workers and four LP
workers. Each case discards one warm-up per path and alternates execution
order across seven timed repetitions. The runner checks every answer
against a separate HiGHS master using dual cuts. A different capacity or
objective discrepancy above `1e-6` fails the run.

- **Screen** includes allocation, transfer, shader dispatch, synchronized
  readback, FP64 bounds, schedule repair and candidate elimination. CPU
  timing includes corresponding preparation and checks.
- **Finish** includes building a shared sparse template, solving surviving
  plans by scenario in parallel and checking full-model feasibility and
  the primal-dual gap. The CPU performs this step on both paths. The
  first call can include Numba compilation of the finish as well as
  compilation of the CPU screen.
- **Total** is measured directly. It excludes imports, device and pipeline
  setup, reference solves, compilation of the CPU kernel, network-to-array
  compilation and result table construction. Stage medians need not sum
  to the median total. The report includes setup, first calls, ranges and
  raw samples. Device setup excludes enumeration.

Use the desktop CPU run to judge the benefit of acceleration on that
computer. A comparison to the laptop also reflects different CPUs, memory,
drivers and thermals. Keep the machine idle during measurements. Report
the processor model alongside the JSON if the OS exposes only a family ID.

## Get a complete operating schedule

[solve_ring](ring.py) returns a standard `stevfns.Result` for the
ring model, including states, flows, costs and balances. Use a
pair of arrays of shape `(scenarios * zones, hours)`, with each scenario's
zones contiguous. The repair assumes demands in `[1.47, 8.5]`,
base prices in `[0, 5]` and a nonnegative investment fee. These limits
allow the backup generator to serve any load after clipping transfers.

From the repository root on Linux, use the following for the 9070 XT.

```sh
STEVFNS_GPU="9070 XT" STEVFNS_BACKEND=Vulkan PYTHONPATH=experiments/gpu uv run --locked --group gpu python - <<'PY'
from gpu import setup
from linked import profiles
from ring import solve_ring

zones = 10
demand, price = profiles(4, 168, zones=zones)
device, pipeline = setup(168, zones, fused_iterations=1000)
result = solve_ring(demand, price, zones=zones, device=device, pipeline=pipeline)
print(result.objective, result.max_violation)
print(result.states.xs("invest", level="process"))
print(result.balances.head())
PY
```

For CPU screening, skip setup and call `solve_ring(demand, price, zones=zones)`.
This enables the CPU presolve described in [the method](method.md).
Pass `adaptive=True` to `plan_ring` or `solve_ring` for adaptive planning.
Use `benchmark.py --cpu-only --presolve` to measure it separately.
The matched CPU and GPU benchmark keeps the same six-plan screen on both
devices, even when the investment decision could be proved up front.
Both paths map the winning FP64 schedule back into STEVFNs column order,
check the full integer model and compare its objective with the solver.
Building this model and its labelled tables costs extra time outside
the array benchmark. This experiment supports the ring topology only.

For a compact operating schedule, use `plan_ring` with the same arguments.
It returns the winning checked dispatch and builds a single hourly table
on first access. The table reports inventory at the end of each hour,
received energy after losses, net inflow and probability-weighted
operating cost. Add `plan.capacity * plan.fee * hours` for the investment.
To get full STEVFNs results for successive profiles, reuse one `RingModel`
for the same number of scenarios, zones and hours. Each call refreshes the
prices, demand and fee while preserving earlier results.

```python
from ring import RingModel, plan_ring

layout = RingModel(4, 168, zones)
for fee in (3.7, 3.9):
    plan = plan_ring(demand, price, fee, zones=zones, device=device, pipeline=pipeline)
    print(plan.capacity, plan.objective, plan.hourly.head())
    result = layout.result(plan)  # Optional full graph and independent verification
```

## Optional scaling and validation

A full year keeps storage linked throughout all 8,760 hours. Use
`tiled_iterations=1000` instead of `fused_iterations=1000` in the
Python example for a long horizon. For a checked full-year comparison
from the command line, run

```sh
uv run --locked --group gpu python experiments/gpu/benchmark.py --device "9070 XT" --backend Vulkan --scenarios 1 --hours 8760 --repeat 5 --output benchmark-results/year.json
```

A larger run tests whether more scenarios amortize device overhead. The
independent CPU reference may take considerably longer than the GPU pass.

```sh
uv run --locked --group gpu python experiments/gpu/benchmark.py --device "9070 XT" --backend Vulkan --scenarios 64 --repeat 5 --output benchmark-results/9070xt-64.json
uv run --locked --group gpu python experiments/gpu/report.py benchmark-results/9070xt-64.json --reference experiments/gpu/reference-860m-64.json
```

The [64-scenario baseline](reference-860m-64.json) took 1,135 ms on the CPU
path and 961 ms on the GPU path. The expected objective is 4152.20652133.
For additional GPU checks, set the two device environment
variables above and run individual scripts as needed.

## Compare with HiGHS and TZ-HiGHS

[lp_baseline.py](lp_baseline.py) runs a CPU-only capacity master on the
same input profiles as an existing checked report. It shares one sparse
template across scenarios and reuses a single-threaded solver per scenario
across capacity changes. Cut selection uses a verified dual bound for each
scenario. The default worker count matches the report's CPU finish. Use
`--workers 8` to match an eight-thread screening budget.

```sh
OPENBLAS_NUM_THREADS=1 uv run --locked --group gpu python experiments/gpu/lp_baseline.py benchmark-results/9070xt-64.json --workers 8 --output benchmark-results/highs-64.json
```

The script defaults to simplex. HiPO needs the matching extras. The
[TransitionZero fork](https://github.com/transition-zero/TZ-HiGHS) and
stock HiGHS both provide the module `highspy`. Install only one per
environment. These optional Linux commands keep the fork out of the
locked project environment.

```sh
uv venv --python 3.14 .venv/tz
uv pip install --python .venv/tz/bin/python numpy scipy pandas wgpu 'tz-highspy[extras]==1.0.1+highs1.16.1' --find-links https://github.com/transition-zero/TZ-HiGHS/releases/expanded_assets/v1.0.1
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 .venv/tz/bin/python experiments/gpu/lp_baseline.py benchmark-results/9070xt-64.json --workers 8 --output benchmark-results/tz-64.json
```

For HiPO, add `--solver hipo` and select a new output file. For upstream
HiPO use another isolated environment and `'highspy[extras]==1.16.1'`
in place of the fork, omitting the GitHub link.

Each measured trial includes template construction, solver creation, all
required LPs, verification and capacity selection. It excludes input
generation, pool setup and the external reference check. The script
discards one warm-up and matches the report's repetition count. Every
trial must match its choice and objective within `1e-6`. A speed ratio
against this master reflects both algorithms and hardware. Compare the
two paths in `benchmark.py` to isolate the benefit of GPU screening.
Vary the investment cost with `benchmark.py --fee 4.1` or `--fee 3.7`.
The LP comparison reads the fee from that report, with 3.9 as the
historical value for older reports. Compare first calls separately
when the application only solves once.

## Other experiments

| Script under `experiments/gpu` | Purpose |
| --- | --- |
| `compare.py` | Profile library stages, direct sparse assembly and warm CPU cuts |
| `storage.py` | Exact dynamic programming for an isolated inventory chain |
| `gpu.py` | GPU screening on that chain, checked against six LPs |
| `linked.py` | Eight-zone screening and full LP finish |
| `polish.py` | Sensitivity to active-set thresholds |
| `same_math.py` | Compare CPU and GPU screening alone |
| `end_to_end.py` | Compare paths using one joint final LP per remaining size |
| `split.py` | Compare sequential and four-worker scenario finishes |
| `windows.py` | Propose flows and prices for full-horizon verification |
| `validate.py` | Build a full STEVFNs MILP and check held-out demand profiles |
| `stress.py` | Check both devices against exhaustive dispatch for 48 cases including ties |

Run each with `uv run --locked --group gpu python experiments/gpu/SCRIPT.py`.
Leave assertions enabled. The scripts use deterministic synthetic data and
require no downloads of external models. See [the method](method.md) for
the mathematical assumptions, observed limits and research references.

For an agent-assisted run, use the [desktop handoff prompt](HANDOFF.md).
