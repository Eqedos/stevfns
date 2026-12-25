# GMPA CPU benchmarks

[Run a case](../../GMPA.md) · [Scaling data](timings.csv) · [Release check](release-600.csv) · [Earlier HiGHS and TZ-HiGHS comparisons](earlier-comparisons.md) · [Reproduce](#reproduce-the-comparison)

**The supplied four-country case solved 20 times as many hourly steps in 1.49× the original time.** The original GMPA workflow took 113.73 seconds at 600 steps. STEVFNs took 1m 06s at 6,000 steps and 2m 50s at 12,000.

At the **same 600 steps**, the [released solver](https://github.com/Eqedos/stevfns/commit/dae77abc446bb59ced6c915761dccc4c60c2a93c) took **5.53 s**, a **20.6× speedup** against original GMPA. The objective agreed with the independent solve.

We ran two series on 25 December 2026. The scaling series used [`97fbc8c`](https://github.com/Eqedos/stevfns/commit/97fbc8c7e90868ea4fd81d268826994aecc32783) for every sample size. Its own 600-step time was 5.66 s. Increasing to 12,000 steps took 29.96× as long within STEVFNs. The faster starting point makes the larger cases affordable. The [release check](#release-check-at-600-steps) repeated all 15 portfolios at 600 steps after a change to handle a slow six-country case.

[Four countries](#four-countries) · [More countries](#more-countries) · [Technologies](#more-technologies) · [Accuracy](#does-the-answer-change) · [CPU cores](#choosing-a-cpu-thread-count) · [Timing details](#measurement-details)

![Runtime and the contribution from loading and compilation as the four-country sample grows.](sample-size.png)

## Four countries

The supplied `sample_collab_4 2C` case has 187 assets in Singapore, Indonesia, Thailand and Vietnam. All six pairs have electricity, hydrogen and ammonia transport.

| Hourly steps | Days per year | Fresh total | Optimize | Full process | Peak RAM | Time vs original 600 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 600 | 1 | 5.66 s | 3.11 s | 7.44 s | 0.50 GiB | 0.05× |
| 1,200 | 2 | 10.27 s | 5.67 s | 12.45 s | 0.83 GiB | 0.09× |
| 2,400 | 4 | 21.09 s | 12.22 s | 24.10 s | 1.30 GiB | 0.19× |
| 6,000 | 10 | 65.94 s | 43.53 s | 71.59 s | 3.00 GiB | 0.58× |
| 8,400 | 14 | 104.77 s | 73.26 s | 112.17 s | 4.59 GiB | 0.92× |
| 12,000 | 20 | 169.71 s | 123.69 s | 180.09 s | 5.92 GiB | 1.49× |

**Fresh total** includes loading, sparse compilation, solving, solver checks and objective evaluation. **Optimize** starts after compilation. **Full process** also includes startup, imports, separate source replay and cleanup. No CSV export ran during these timings. A 12,000-step model has 1,598,154 decisions and 1,504,749 rows.

For the four-country 600-step entry in the scaling series we use the median of three fresh processes. The range was 5.60 s to 5.68 s. All other entries in the scaling series are single fresh runs. The [measurement table](timings.csv) includes all stage timings, repeat counts and verification errors.

### What the calendar means

The model samples whole 24-hour days in each of 25 planning years. A time step covers the whole network. Adding a country increases the number of decisions within each step.

- **600 steps** give one sampled day per year. **6,000** give ten days per year.
- **8,400 steps** give fourteen days per year, or 350 sampled days in total. This is the largest complete block below 8,760. An 8,760-step calendar cannot give the same whole number of days in every year.
- **12,000 steps** give twenty days per year, or 500 sampled days. A source series with one year of data has 135 repeated date selections. This applies to electricity demand in Thailand and Vietnam. The test increases computational work without adding weather observations.

The four-country case at the pinned revision selects budget type 1, labelled `sample_autarky` in the source. The runs preserve that selection. Confirm the intended trajectory before interpreting policy results.

## More countries

Each added country keeps connections to every other country. The number of pairs grows as `N(N−1)/2`. There are 6, 10, 15 and 21 HVDC pairs respectively, with one hydrogen and one ammonia route per pair.

![Breakdown of fresh runtime at 12,000 steps on four to seven countries with every transport pair retained.](connected-countries.png)

| Countries | HVDC pairs | Steps | LP variables | LP rows | Fresh total | Optimize | Peak RAM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 6 | 12,000 | 1,598,154 | 1,504,749 | 169.71 s | 123.69 s | 5.92 GiB |
| 5 | 10 | 12,000 | 2,062,805 | 1,946,010 | 250.25 s | 192.04 s | 7.87 GiB |
| 6 | 15 | 12,000 | 2,553,501 | 2,413,301 | 445.14 s | 372.68 s | 9.15 GiB |
| 7 | 21 | 12,000 | 3,070,242 | 2,906,622 | 588.88 s | 502.75 s | 11.09 GiB |

The extra sites use Malaysian, Cambodian and Philippine locations, weather and electricity demand. Other sector inputs use the corresponding Thai, Singaporean and Vietnamese portfolios as placeholders. These are synthetic scaling tests. Changes in load, technologies and routes all affect runtime.

### Does a 20-fold increase fit the time budget?

Using the original four-country reference of 113.73 seconds gives a fivefold budget of **9m 29s** and a tenfold budget of **18m 57s**. Comparing each larger network with its own original 600-step control answers a second question. The last column shows how time grows using STEVFNs for both sizes.

| Countries | Original 600 | STEVFNs 12,000 | vs original four | vs original same network | vs STEVFNs 600 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4 | 113.73 s | 169.71 s | 1.49× | 1.49× | 29.96× |
| 5 | 245.55 s | 250.25 s | 2.20× | 1.02× | 27.80× |
| 6 | 590.50 s | 445.14 s | 3.91× | 0.75× | 34.93× |
| 7 | 593.95 s | 588.88 s | 5.18× | 0.99× | 33.86× |

![Runtime at 12,000 steps relative to the four-country control and to a control with the same number of countries.](runtime-budget.png)

### Earlier development measurements

The intermediate horizons below ran on earlier solver revisions. Some shared memory bandwidth with separate jobs. The [earlier measurement table](earlier-mesh.csv) includes code revisions, process times and verification errors. Use these as context. They are excluded from the release charts.

| Steps | Earlier revision | 5 countries | 6 countries | 7 countries |
| --- | ---: | ---: | ---: | ---: |
| 6,000 | [904e106](https://github.com/Eqedos/stevfns/commit/904e1064e9d91af422c5aa563b39c77d3964e43f) | 125.10 s | 195.16 s | 247.90 s |
| 8,400 | [b2a0ab6](https://github.com/Eqedos/stevfns/commit/b2a0ab6cd4f31ef88107ad0bf7027a37aa179452) | 171.71 s | 389.18 s | 363.11 s |

## More technologies

These portfolios build on the four-country sample. The generation variant adds thermal, solar and wind choices. The industrial heat variant adds heat demand, electric and ammonia heating and ammonia production. The remaining variants combine them and add further wind and heat options.

| Four-country portfolio | Classes | Assets | Original 600 | STEVFNs 600 | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: |
| Supplied four-country model | 46 | 187 | 113.73 s | 5.66 s | 20.08× |
| More generation | 56 | 219 | 127.73 s | 6.26 s | 20.41× |
| Heat and ammonia conversion | 50 | 203 | 230.34 s | 5.96 s | 38.63× |
| Generation and heat | 60 | 235 | 279.26 s | 6.55 s | 42.64× |
| Additional wind and heat | 72 | 250 | 264.19 s | 6.67 s | 39.59× |
| All 74 classes | 74 | 252 | 165.52 s | 6.72 s | 24.64× |

The **74-class** model includes 67 supply and conversion classes, six demand classes and one budget class. To test technology mix and network size together, the expanded versions keep the extra technologies on the first four sites. Each added site has the base portfolio and all transport connections. Several technology options overlap. Treat these cases as stress tests.

The local heat inputs omit trailing blank records in a parameter file. Two legacy wind definitions use missing inputs supplied from corresponding wind bands. The heat sampler uses an integer stride. Stay at or below 8,400 steps in these 25-year samples. Going above 365 sampled days would make that stride zero and repeatedly select the first day.

| All 74 classes | Assets | HVDC pairs | Scaling series, 600 | Release, 600 | Release peak RAM |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4 countries | 252 | 6 | 6.72 s | 6.75 s | 0.58 GiB |
| 5 countries | 306 | 10 | 10.83 s | 10.59 s | 0.62 GiB |
| 6 countries | 363 | 15 | 535.79 s | 26.57 s | 0.78 GiB |
| 7 countries | 423 | 21 | 23.11 s | 22.36 s | 0.85 GiB |

The larger 74-class runs have full LP checks and original-asset replay. We did not time separate original solves on these three combinations.

### Release check at 600 steps

The six-country, 74-class case had a nearly feasible estimate. The solver could not certify the corrected plan at the required tolerances. After more attempts, HiGHS solved the full LP in the earlier run. The fresh total was **535.79 s**.

[The released solver](https://github.com/Eqedos/stevfns/commit/dae77abc446bb59ced6c915761dccc4c60c2a93c) can retry once when a joint estimate of decisions and prices was available and HiGHS could not certify a correction. It multiplies standard-form right-hand sides by 16, then converts the estimated decisions back before correction. This can help when tiny storage flows multiply large coefficients. It keeps prices in their original units, preserves the model and checks the same error limits.

**The three fresh runs with the retry took a median of 26.57 s**, a 20.16× improvement over that earlier fallback. They ranged from 26.26 to 26.73 s. Each objective matched the earlier full solve to within 10⁻⁹ billion USD. The earlier timing includes unsuccessful screening work and the full solve. A separate diagnostic shared the machine during part of that run. The three repeats ran one at a time without other solver jobs.

The [release data](release-600.csv) cover all 15 portfolios in 19 fresh processes. Only this one portfolio used the extra estimate. The supplied four-country sample took 5.53 s at 600 steps, a 20.56× speedup against original GMPA. All 12 independent 600-step cost comparisons passed again. All larger horizons in the scaling series passed screening. We did not repeat them after the retry was added.

**Activity test.** Offering an asset does not guarantee it runs. In a separate four-country, 600-step test we required at least 0.01 model units of aggregate gross output from each of the 67 supply classes, including 28 that had been idle. Both formulations met all 67 requirements. The checked STEVFNs run took 14.46 s in the scaling series and 14.48 s on the release. The checked reference took 422.74 s. The absolute objective difference was below 10⁻⁶ billion USD. This experiment adds constraints and includes replay in the timing. It uses the standard in-memory compiler and a non-DPP reference. Keep these times separate from the main table.

## Equal-size comparisons

The speedup column compares the original workflow with the scaling series at exactly 600 steps. The [release check](release-600.csv) gives the newer 600-step times. The last column measures the time to run a model with 20 times as many steps. For a case with multiple solutions, the objective comparison can pass even if individual decisions differ.

| Supplied case | Original 600 | STEVFNs 600 | 600 speedup | STEVFNs 12,000 | 12,000 vs original 600 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Indonesia 2C | 15.04 s | 0.93 s | 16.12× | 19.80 s | 1.32× |
| Indonesia 2.5C | 14.93 s | 0.91 s | 16.37× | 19.18 s | 1.28× |
| Two countries | 18.35 s | 1.26 s | 14.54× | 21.40 s | 1.17× |
| Four countries | 113.73 s | 5.66 s | 20.08× | 169.71 s | 1.49× |

![Speedups and paired 600-step times for four supplied scenarios and eight synthetic portfolios.](same-size.png)

For all 12 paired case and horizon combinations in the main series, the absolute cost difference was below 10⁻⁶ billion USD. Each timing in the chart compares full workflows, including data and compilation. The solver engine in the original model is also HiGHS. At 600 steps the Indonesia and two-country cases went directly to HiGHS. Their gains came from changes to model construction and the solve configuration. Screening played no role in those three results. The [earlier solver comparisons](earlier-comparisons.md) used a different input revision.

## Where the speedup comes from

GMPA still provides the assets, equations and input profiles. Both routes compile a STEVFNs model and solve all assets and time steps together. The standard route builds an in-memory `Network`. The streamed route writes the same sparse coefficients directly into the STEVFNs linear program.

```mermaid
flowchart LR
    A["GMPA assets"] --> B["STEVFNs Network"]
    A --> C["Streamed assembly"]
    B --> D["One STEVFNs LP"]
    C --> D
    D --> E["CPU solver"]
    E --> F["GMPA replay"]
```

At 600 steps the two compilers agreed exactly on each of the 15 cases and scenarios. We compared the sparse matrices, objective coefficients, right-hand sides, bounds and source variable mappings, covering 1,411,320 source decision components and 6,271,241 stored matrix entries.

The 600-step, four-country example shows how the work changed. The original process spent 45.90 s compiling with CVXPY and 46.24 s inside HiGHS. STEVFNs spent 0.68 s assembling the sparse LP, 3.02 s estimating the plan and 0.04 s inside HiGHS. The workflows divide the work differently. Use the full fresh totals of 113.73 s and 5.66 s to compare them.

1. **Compile one asset at a time.** The original workflow builds a CVXPY model. The streamed importer reads the same asset expressions and assembles one sparse LP, releasing temporary expressions between assets.
2. **Estimate both decisions and prices.** An interior-point method uses PARDISO to solve sparse systems on the CPU. Prices measure the cost impact of balance errors. Numerical refinement can improve the plan and prices together.
3. **Let HiGHS repair a near-optimum.** When possible, HiGHS finds the smallest changes needed to satisfy the remaining violated rows. If a change disturbs another row, that row joins the next attempt. All the original constraints and prices still have to pass the final tests.

The size of the correction depends on the problem. The four-country 12,000-step run needed all 1,504,749 rows in its final correction. HiGHS could change a subset of decisions while keeping the others at their estimated values. It spent 8.62 s in native calls.

On the five-country 12,000-step run, the estimator used 188.98 s. The final correction touched 51 rows out of 1,946,010. All native HiGHS calls together took 1.73 s. These numbers describe different stages. The estimate and the final certificate both use the full model.

If a correction cannot be certified, HiGHS can optimize the economic objective on a restricted LP and then widen it. A failed screen leads to the full LP. Small cases can go directly to HiGHS. A new technology, tighter budget or a different sampling pattern can change which route succeeds. A fallback can cost more than solving the full LP directly.

**What to try next.** On seven countries the estimate alone took 489.79 s of 588.88 s, or 83% of the total. Reducing the number or cost of sparse factorizations is the first place to look for faster fresh solves. For a series of budget changes, try [reusing the in-memory model](../../GMPA.md#5-work-with-the-results-in-python) and measure update time separately. Reuse still requires solving the updated LP and checking its answer.

### Does the answer change?

The target is an optimal cost within numerical tolerances. In a separate 600-step comparison on the **identical translated four-country LP**, screened and unscreened HiGHS differed by less than 2.78 × 10⁻⁹ billion USD in total cost. Both passed source replay.

| Quantity | Values compared | Differences above 10⁻⁶ |
| --- | ---: | ---: |
| New capacity | 810 | 2 |
| Carryover | 810 | 1 |
| Operating decisions | 79,800 | 13,599 |
| Electricity balance prices | 2,400 | 0 |
| All balance prices, including electricity | 24,049 | 13,504 |

The largest absolute difference in new capacity was less than 1.18 × 10⁻⁶ model units. Electricity prices agreed within 10⁻⁶ at every sampled hour and site. Other resource prices and dispatch schedules differed substantially. When several plans or sets of prices achieve the same optimum, the two methods can choose different ones. Check any dispatch, investment or price that drives your conclusion.

For example, the sample charges for ammonia shipments but has zero installation cost and no upper bound on the corresponding capacity. An interior solution can leave arbitrary spare capacity. After a correction the solver can reduce zero-cost decisions along directions that could grow indefinitely. It keeps all priced decisions fixed and certifies the revised plan against the original LP. This removes excess on those routes without making all optimal schedules unique.

For another formulation, first run the [independent reference check](../../GMPA.md#3-compare-with-the-original-model) at a small matching horizon. A blank reference in the CSV means there is no same-size speedup claim. In particular the large runs use optimality checks and source replay, without a separate 12,000-step original solve.

## Choosing a CPU thread count

PARDISO can use multiple cores for its part of the interior estimate. Reading, translation and HiGHS can respond differently to the thread setting. Run one case at a time and compare the fresh total on your machine.

![Fresh times on one, two, four and eight CPU cores for the supplied four-country case.](cpu-cores.png)

This [earlier thread sweep](https://github.com/Eqedos/stevfns/blob/0da644e8df78b0ca1da07cb02390d449d5bd458e/docs/gmpa/timings.csv) used solver revision [47bc867](https://github.com/Eqedos/stevfns/commit/47bc867). At 2,400 steps the measured time fell from 36.08 s on one core to 27.15 s on four. Six and eight cores were within a second of that. The new timings use four cores throughout.

## Reproduce the comparison

Start with [the pinned checkouts](../../GMPA.md#1-set-up-two-folders). The supplied sample is available there. For the original scaling series, switch the STEVFNs checkout to `97fbc8c7e90868ea4fd81d268826994aecc32783` and run `uv sync --locked` again. The extra sites, extended portfolios and activity requirements are local tests. This branch contains aggregate timings and charts. It excludes external input data and raw solver logs.

The commands below use Bash. Start in `stevfns`. For PowerShell use [the environment settings in the walkthrough](../../GMPA.md#optional-faster-cpu-solve). Always use fresh paths for output files.

```bash
export MKL_NUM_THREADS=4 MKL_DYNAMIC=FALSE OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 KMP_BLOCKTIME=0
cd ../stevfns-gmpa
uv sync --locked
uv run --locked python ../stevfns/experiments/gmpa/reference.py sample_collab_4 2C --timesteps 600 --solver-log ../stevfns/benchmark-results/gmpa/source-600.log --output ../stevfns/benchmark-results/gmpa/source-600.json
cd ../stevfns
uv run --locked --extra pardiso python experiments/gmpa/benchmark.py ../stevfns-gmpa sample_collab_4 2C --timesteps 600 --backend screened --factorization pardiso --stream --defer-gc --repeat 1 --reference benchmark-results/gmpa/source-600.json --solver-log benchmark-results/gmpa/screen-600.log --output benchmark-results/gmpa/screen-600.json
```

Each iteration below starts a fresh process. Check available RAM before increasing the size. Generate a separate reference at the matching size to compare objectives independently.

```bash
for steps in 1200 2400 6000 8400 12000
do
  uv run --locked --extra pardiso python experiments/gmpa/benchmark.py \
    ../stevfns-gmpa sample_collab_4 2C --timesteps "$steps" \
    --backend screened --factorization pardiso --stream --defer-gc --repeat 1 \
    --solver-log "benchmark-results/gmpa/screen-$steps.log" \
    --output "benchmark-results/gmpa/screen-$steps.json" || break
done
```

## Measurement details

- **Revisions.** The main timing series used [STEVFNs 97fbc8c](https://github.com/Eqedos/stevfns/tree/97fbc8c7e90868ea4fd81d268826994aecc32783) and [GMPA f5926e3](https://github.com/MOYA-Analytics/stevfns-gmpa/tree/f5926e3d42dfdc27a16be18843a64b7f809ee11e). The [walkthrough revision](https://github.com/Eqedos/stevfns/commit/dae77abc446bb59ced6c915761dccc4c60c2a93c) adds a retry for stalled corrections and a typed NumPy minimum call. See the separate [release measurements](release-600.csv). All supplied cases use the unmodified input revision. The synthetic heat and wind inputs are described above.
- **Machine.** AMD Ryzen 7 9800X3D, eight physical cores, 30.5 GiB usable RAM, Linux Mint 22.3. CPU only. Each main run had access to four distinct physical cores.
- **Method.** No discarded warm-up or reused basis between sizes. Each primary STEVFNs measurement ran in a fresh process. We ran these measurements one at a time. Normal desktop activity and occasional development checks could share the machine. Each original control uses one fresh process. Some historical reference measurements shared memory bandwidth with separate jobs. Treat small timing differences cautiously.
- **Versions.** Python 3.14.10, HiGHS 1.16.0, CVXPY 1.9.4, NumPy 2.5.5, SciPy 1.18.1 and pandas 3.1.1. The screened path also used MKL 2026.3.0, PyDiso 0.3.1 and PyMetis 2025.2.2. Both paths used the GMPA environment’s numerical packages, with STEVFNs and its optional libraries added to the screened process. The separate environments in the walkthrough are easier to set up. Compare package versions before comparing machines.
- **Reference policy.** Original GMPA used CVXPY with HiGHS presolve off. `default` keeps its native tolerances. `tight` sets primal and dual feasibility to 10⁻⁹. `nodpp` selects CVXPY’s `ignore_dpp=True` compilation route with the same expressions. `nodpptight` combines that route and the tighter settings. The seven-country reference at default tolerances missed the objective check, so the comparison uses the tighter run. The CSV identifies the policy for each same-size comparison.
- **Acceptance.** STEVFNs used the screened backend with PARDISO and HiGHS simplex. Each successful screen required original LP errors at most 10⁻⁷ for primal feasibility, dual feasibility, absolute objective gap and total absolute complementarity. Estimated prices also needed dual error at most 10⁻⁹. All STEVFNs runs replayed original decisions against GMPA bounds, balances and cost with errors below 10⁻⁶. The [CSV](timings.csv) leaves certificate fields empty for full native solves without a screening certificate.
- **Aggregation.** RAM is peak resident memory in MiB, with 1,024 MiB per GiB. Time fields are medians for each configuration. Medians of individual stages may not add to the median total. Error, memory and correction-size fields are maxima across the accepted repetitions.

### Reading the timing data

In [timings.csv](timings.csv) and [release-600.csv](release-600.csv), each row is one portfolio, scenario and horizon. Times are in seconds. Cost differences are in billion USD. Empty fields mean the comparison or check does not apply.

| Column | How to read it |
| --- | --- |
| `rescale_attempts` | Number of fresh solves that tried a second estimate in different units. This field appears only in the release data. |
| `same_size_speedup` | Original total divided by STEVFNs total for matching inputs and steps. Higher is faster. |
| `vs_four_country_original_600` | STEVFNs total divided by the original four-country 600-step time. |
| `vs_original_600` | STEVFNs total divided by the original 600-step time for that portfolio. |
| `vs_own_600` | STEVFNs total divided by its own 600-step time for that portfolio. |
| `estimate_s` and `highs_s` | Time spent on the interior estimate and in native HiGHS calls. Both are part of `optimize_s`. |
| `source_replay_s` | Time to check the returned decisions against the original asset expressions. This is outside `total_s`. |
| `series_wall_s` and `process_s` | The measured series includes replay and deferred collection. The outer process clock also counts interpreter startup and shutdown. |
