# Earlier same-size solver comparisons

[Current CPU scaling results](benchmarks.md) · [GMPA walkthrough](../../GMPA.md)

These measurements answer two questions about the **same four-country
problem at each size**. How much time did changing the complete workflow
save? How much did screening save after both paths used the same model
builder?

These runs used the [earlier GMPA inputs](https://github.com/MOYA-Analytics/stevfns-gmpa/tree/d0696fcae99acaaf1da9517446a1e0a361718c3b)
and [STEVFNs source tree](https://github.com/Eqedos/stevfns/tree/57b691fd73a6d776b2869fa6f57a65c40c2cd47b)
from the 20 December 2026 comparison. Keep these figures separate from
the newer sample-size experiment. In particular, the 2,400-step ratio
does not predict a 12,000-step speedup.

## Original GMPA workflow versus screened STEVFNs

The original workflow constructed a CVXPY model and solved it in HiGHS
with presolve off. STEVFNs used the same numerical package versions,
assembled a sparse LP, estimated an active set with PARDISO and used
HiGHS with presolve for restricted trials.

| Steps | Original GMPA | STEVFNs median | STEVFNs range | Speedup | Peak RAM, original → STEVFNs |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 600 | 122.14 s | 6.88 s | 6.87–7.28 s | 17.7× | 2,441 → 855 MiB |
| 1,200 | 997.46 s | 15.26 s | 15.14–15.72 s | 65.4× | 4,628 → 1,520 MiB |
| 2,400 | 4,196.99 s | 34.50 s | 31.12–35.80 s | 121.7× | 9,092 → 2,845 MiB |

There was one original run and three fresh screened processes at each
size. Both paths used HiGHS 1.16.0 and pandas 3.1.1. These ratios include
the changes in model construction, presolve, factorization and screening.

## Direct HiGHS and TZ-HiGHS on the translated LP

Here the three paths shared the STEVFNs model builder. The two direct
paths used automatic presolve. The screened path used PARDISO and HiGHS.
Upstream HiGHS 1.16.1 and TZ-HiGHS 1.0.1, based on HiGHS 1.16.1, ran
in separate environments because both install the `highspy` module.

| Steps | Direct HiGHS | Direct TZ-HiGHS | Screened | Gain vs HiGHS | Gain vs TZ-HiGHS |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 600 | 45.77 s | 46.61 s | 7.05 s | 6.5× | 6.6× |
| 1,200 | 234.76 s | 225.84 s | 17.83 s | 13.2× | 12.7× |

The 600-step direct numbers are medians of three alternating runs.
The 1,200-step direct numbers are single observations on four logical
CPUs sharing two physical cores. The screened medians use three fresh
runs on four physical cores. That difference in CPU allocation limits
the 1,200-step comparison. The project lock used pandas 3.1.2.

## Measurement conditions

Both tables use `sample_collab_4`, scenario `2C`, on an AMD Ryzen 7
9800X3D running Linux. The screened process used four MKL threads. Python
3.14.10, CVXPY 1.9.4, NumPy 2.5.5 and SciPy 1.18.1 were common. No GPU
was used. No warm-up was discarded. File caches could be warm and other
work sometimes used separate cores.

Elapsed time includes loading, building, compilation, solving and
objective evaluation. It excludes imports, external replay, file export
and deferred cleanup. Both native feasibility tolerances were 10⁻⁹.
Each reported comparison passed the independent objective check within
10⁻⁶ billion USD. STEVFNs replayed the original asset constraints and
cost. Screened solutions also passed the unscaled full LP checks on
primal and dual feasibility, objective gap and complementarity.
