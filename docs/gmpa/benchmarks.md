# GMPA CPU benchmarks

[Run the sample](../../GMPA.md) · [Measurements](timings.csv) · [Earlier HiGHS and TZ-HiGHS comparisons](earlier-comparisons.md) · [Reproduce](#reproduce-the-comparison)

**The four-country sample solved 20 times as many hourly steps in 2.85 times the original runtime.** The original GMPA workflow took 113.73 seconds for 600 steps. On the same machine, STEVFNs took 1 minute 39 seconds for 6,000 steps and 5 minutes 24 seconds for 12,000. Both finished inside the stricter fivefold time budget of 9 minutes 29 seconds.

There are two different questions here.

- **Same problem.** At 600 steps, STEVFNs took 6.60 seconds, a **17.22× speedup** over the original workflow. The two objectives agreed within the independent comparison tolerance.
- **More detail.** At 12,000 steps, STEVFNs took 49.0× its *own* 600-step time. The larger problem fits the budget because the starting point is much faster. The measurements do not show sublinear scaling or a same-size speedup at 12,000 steps.

![Four-country runtime by sampled hours. The original 600-step run is the horizontal reference.](sample-size.png)

[Calendar](#what-the-calendar-means) · [Accuracy](#does-the-answer-change) · [Countries](#more-countries) · [Technologies](#more-technologies) · [CPU cores](#choosing-a-cpu-thread-count)

## Four countries, one planning case

These runs used the supplied `sample_collab_4` case and `2C` scenario with 187 assets across Singapore, Indonesia, Thailand and Vietnam. The solver retained all six electricity links, six hydrogen routes and six ammonia routes. The time index spans the whole network.

| Hourly steps | Days per year | Fresh total | Optimize | Full process | Peak RAM | Time vs original 600 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 600 | 1 | 6.60 s | 3.91 s | 8.46 s | 0.79 GiB | 0.06× |
| 1,200 | 2 | 14.08 s | 9.11 s | 16.47 s | 1.39 GiB | 0.12× |
| 2,400 | 4 | 27.26 s | 17.74 s | 30.71 s | 2.59 GiB | 0.24× |
| 6,000 | 10 | 98.93 s | 75.57 s | 105.72 s | 6.37 GiB | 0.87× |
| 8,400 | 14 | 155.63 s | 123.14 s | 164.62 s | 8.64 GiB | 1.37× |
| 12,000 | 20 | 323.67 s | 276.89 s | 336.29 s | 12.34 GiB | 2.85× |

**Fresh total** starts at input loading and includes translation, compilation, optimization, solver checks and objective evaluation. **Optimize** is the portion in `network.optimize`. **Full process** also counts startup, imports, independent replay and cleanup. The original 600-step process took 122.34 s. RAM is peak resident memory for one process, in GiB. Allow extra space for the operating system and other applications.

The 600-step STEVFNs number is the median of three new processes (6.57–6.71 s). Each larger entry and the original reference are one fresh run. We discarded no warm-up, reused no basis between sizes and left the OS file cache alone. Small timing differences may be run-to-run variation.

### What the calendar means

Each block of 600 adds one representative 24-hour day in each of 25 planning years. The five investment periods, trade delays, budget selection and hourly resolution stay fixed. A larger horizon resamples the inputs. It can change the optimal investment plan and its cost.

- **6,000 steps** give 10 sampled days per year, or 250 in total.
- **8,400 steps** give 14 per year, or 350 in total. This is the largest whole block below 8,760. The sampler cannot split 8,760 into the same whole number of days in each planning year.
- **12,000 steps** give 20 per year, or 500 in total. For an input with a single 365-day profile, 135 selections repeat dates. That affects, among others, electricity demand in Thailand and Vietnam. This is a computational stress test. It cannot add new weather observations.

One input detail matters for interpretation. At the pinned GMPA revision, the supplied four-country case selects budget type 1, labelled `sample_autarky` in the source. Its five period limits are 1,350, 1,150, 550, 500 and 450 MtCO₂e. The benchmark preserves that selection. Confirm the intended trajectory before using these runs for policy analysis.

## Where the speedup comes from

The original workflow builds the asset model in CVXPY and turns it into solver arrays. At 600 steps, CVXPY compilation alone took 45.90 s and native HiGHS took 46.24 s. STEVFNs reads the same input definitions, builds sparse linear constraints directly and uses a CPU interior-point estimate to suggest which activities are likely to matter. HiGHS still solves for the decisions.

At 6,000 steps, the estimator selected **234,699 of 800,154 columns** for the restricted solve. The estimate took 56.38 s and HiGHS took 10.10 s. The remaining time went to reading, translation, assembly and checks. A fixed 160-iteration cutoff would have stopped before the best estimate on that run. The current solver allows further blocks while the estimate improves, up to 320 iterations.

Screening never deletes a country, time step or technology from the original model. It restores the full decision vector and checks every original row, variable and bound. A candidate must pass primal and dual feasibility, objective gap and complementarity checks. If the candidate fails, the solver can widen the restriction or solve the full LP. A fallback can cost more time than a direct solve.

### Does the answer change?

The target is an optimal cost within numerical tolerances. Several schedules can have the same cost. In a separate 600-step check on the same complete LP, direct and screened HiGHS agreed within 5.5 × 10⁻¹² billion USD. All 810 investment and 810 carryover values agreed within 1.8 × 10⁻¹⁰. Yet 3,183 of 79,800 operating values and two of 2,400 electricity prices differed by more than 10⁻⁶. Other cases can also have multiple optimal investment plans.

If an individual dispatch or price matters, compare it explicitly. For a new formulation, first run the [independent reference check](../../GMPA.md#3-compare-with-the-original-model) at a small matching horizon. The larger four-country timings here use a full LP optimality check and replay against the original assets. They have no separate original-workflow timing at the same larger size.

## More countries

![CPU times at 600 and 1,200 steps with all pairs connected, for four to seven countries.](connected-countries.png)

Every additional country brings its own assets and a connection to each existing country. With `n` countries there are `n(n−1)/2` unordered pairs. Each pair has one HVDC link, one hydrogen route and one ammonia route.

| Countries | Assets | HVDC links | Fuel routes | STEVFNs 600 | STEVFNs 1,200 | Original 600 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 187 | 6 | 12 | 6.60 s | 14.08 s | 113.73 s |
| 5 | 241 | 10 | 20 | 12.13 s | 48.24 s | 245.55 s |
| 6 | 298 | 15 | 30 | 17.65 s | 83.97 s | 590.50 s |
| 7 | 358 | 21 | 42 | 22.83 s | 87.20 s | 593.95 s |

The added sites use Malaysian, Cambodian and Philippine weather and electricity demand. They borrow the other portfolio and industrial inputs from Thailand, Singapore and Vietnam, respectively. The regional budget stays fixed as demand grows. These synthetic extensions test the solver and do not represent validated national scenarios. They change several things at once, so the timing differences cannot be attributed to links alone.

The seven-country reference at default tolerances missed the 10⁻⁶ billion USD cost check by returning a difference of 1.93 × 10⁻⁶. The table uses the repeat at 10⁻⁹ native feasibility tolerances, which agreed within 7.3 × 10⁻¹¹ billion USD. A later four-core, seven-country 2,400-step attempt was stopped during a retry after the first restriction failed. It contributes no timing.

## More technologies

These are four-country, 600-step variants. The count includes demand and budget classes. An available technology can receive zero investment or dispatch. Each row compares fresh workflows on matching inputs.

| Portfolio | Classes | Assets | Original | STEVFNs | Ratio | Accepted solve |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Four-country sample | 46 | 187 | 113.73 s | 6.60 s | 17.22× | Screened |
| Industrial heat | 50 | 203 | 230.34 s | 68.26 s | 3.37× | Full LP after retry |
| Generation options | 56 | 219 | 127.73 s | 8.33 s | 15.33× | Screened |
| Generation and heat | 60 | 235 | 279.26 s | 8.09 s | 34.51× | Screened |
| Additional wind and heat | 72 | 250 | 264.19 s | 8.60 s | 30.71× | Screened |
| All registered classes | 74 | 252 | 297.14 s | 8.64 s | 34.38× | Screened |

The generation variant adds thermal, solar and wind options. The heat variants use the populated rows of the source heat-demand parameter file, excluding trailing blank records. The 74-class stress test also supplies missing inputs for two legacy wind definitions from corresponding wind-band data. Some options overlap and the extended portfolios are local tests. The three supplied cases are the starting point for reproducing work with the upstream repository.

**Coverage is different from activity.** The 74-class model took 19.91 s at 1,200 steps. In independent activity checks, 39 of its 67 supply classes produced measurable output at 600 steps and 40 did at 1,200.

In a separate 600-step stress test, each supply class had to produce at least 0.01 of its own native units across the sample, before curtailment. All 67 did. The screen fell back to the full LP. With one core per run, STEVFNs took 191.87 s and original GMPA took 422.74 s, about **2.2×** as long. Those clocks include extra test setup and the STEVFNs replay. This deliberately changes the economics and the timing boundary.

The 72- and 74-class reference runs used CVXPY's `ignore_dpp=True` to limit compilation memory. It changes the compilation path while preserving the model. The 74-class comparison differed by 9.66 × 10⁻⁷ billion USD, close to the absolute 10⁻⁶ cutoff. Treat large ratios as case-specific observations. This experiment does not establish support for every parameter combination, integer investment rule or quadratic cost.

## Choosing a CPU thread count

![The four-country sample gained about one third in throughput from one to four physical cores. Additional cores helped less.](cpu-cores.png)

Four physical cores are a reasonable starting point on this CPU. The estimate benefits from parallel sparse factorization. Loading, model construction and simplex work limit the end-to-end gain. In this earlier sweep, the 2,400-step run took 36.08 s on one core, 27.15 s on four, 26.29 s on six and 26.51 s on eight. The last two are single runs, too close to rank confidently.

## Reproduce the comparison

Use the [pinned setup](../../GMPA.md#1-set-up-two-folders) and [four-thread environment settings](../../GMPA.md#optional-faster-cpu-solve). The regular workflow lives on [STEVFNs `b54046a`](https://github.com/Eqedos/stevfns/commit/b54046a8010d44ae6b6a7017750808173951fc76). The external [GMPA inputs are at `f5926e3`](https://github.com/MOYA-Analytics/stevfns-gmpa/tree/f5926e3d42dfdc27a16be18843a64b7f809ee11e).

This Bash example runs the original 600-step baseline with its default tolerances, then checks the screened answer against that optimum. Start in `stevfns`. Choose unused output names on repeat runs.

```bash
cd ../stevfns-gmpa
uv sync --locked
uv run --locked python ../stevfns/experiments/gmpa/reference.py sample_collab_4 2C --timesteps 600 --solver-log ../stevfns/benchmark-results/gmpa/source-600.log --output ../stevfns/benchmark-results/gmpa/source-600.json
cd ../stevfns
uv run --locked --extra pardiso python experiments/gmpa/benchmark.py ../stevfns-gmpa sample_collab_4 2C --timesteps 600 --backend screened --factorization pardiso --defer-gc --repeat 1 --reference benchmark-results/gmpa/source-600.json --solver-log benchmark-results/gmpa/screen-600.log --output benchmark-results/gmpa/screen-600.json
```

Increase the horizon gradually. This loop creates a fresh process for each size. Stop at a size that fits your available memory. For another reference comparison, generate a separate reference at the matching size first.

```bash
for steps in 1200 2400 6000 8400 12000
do
  uv run --locked --extra pardiso python experiments/gmpa/benchmark.py \
    ../stevfns-gmpa sample_collab_4 2C --timesteps "$steps" \
    --backend screened --factorization pardiso --defer-gc --repeat 1 \
    --solver-log "benchmark-results/gmpa/screen-$steps.log" \
    --output "benchmark-results/gmpa/screen-$steps.json" || break
done
```

### Measurement details

- **Machine.** AMD Ryzen 7 9800X3D, 8 physical cores, 30.5 GiB usable RAM, Linux Mint 22.3. CPU only. Each main run had access to four distinct physical cores. No other solver benchmark ran alongside the published four-country scaling series.
- **Versions.** Python 3.14.10, HiGHS 1.16.0, CVXPY 1.9.4, NumPy 2.5.5, SciPy 1.18.1 and pandas 3.1.1. The screened path added MKL 2026.3.0, pydiso 0.3.1 and PyMetis 2025.2.2. We ran both paths with the source environment's numerical packages, adding the STEVFNs checkout and the optional factorization libraries to the screened process. The two-environment commands above are easier to run. Check the package versions in the JSON before comparing machines.
- **Solvers.** Original GMPA used CVXPY and HiGHS with presolve off. STEVFNs used `ScreenedHighsBackend`, PARDISO with four MKL threads and HiGHS simplex. HiGHS used presolve for the restricted trials and 10⁻⁹ native primal and dual feasibility tolerances. The original workflow kept its default tolerances unless marked `tight`. The walkthrough uses the tighter settings for independent verification of new cases.
- **Accuracy.** The maximum allowed error for each full LP certificate component is 10⁻⁷ in original units. Estimated prices also require dual infeasibility at most 10⁻⁹. Every accepted workflow passed its own solver checks. STEVFNs also replayed the complete decisions against the original asset bounds, balances and cost with errors below 10⁻⁶. All same-size comparisons in the tables passed the absolute 10⁻⁶ billion USD objective check.
- **Scope.** The country and technology tables include exploratory CPU runs, some concurrent on separate core sets sharing memory bandwidth. Extra countries used `67215c3` at 600 and `663083c` at 1,200. Their solver code matches `b54046a`. The heat pilots used `1ec4941` before later retry improvements. The generation-only run used `67215c3`. The all-class run used `b54046a`. The thread sweep used `47bc867`. The additional reference portfolios and input patches are local, so these rows provide context rather than a turnkey reproduction.
- **Data.** [timings.csv](timings.csv) gives individual configuration medians, repetition counts, stage times, process memory and validation errors. An empty reference field means no paired reference is claimed. An empty certificate field marks a full native solve. `nodpp` denotes the alternate CVXPY compilation setting. The CSV contains aggregate measurements only.
