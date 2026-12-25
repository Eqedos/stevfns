# Writing a solver adapter

The network compiler owns time expansion, data substitution, variable
identity and probability weights. A backend receives a read-only
`stevfns.Model`. It can use any solver that represents the model faithfully.

## Interface

`Backend` is a structural protocol. Implement `solve(model) -> Solution`.
Here is a complete adapter that records the size of the model and delegates
the numerical solve to HiGHS.

```python
import stevfns as st


class CountingBackend:
    def __init__(self) -> None:
        self.columns = 0
        self.rows = 0

    def solve(self, model: st.Model) -> st.Solution:
        self.columns = len(model.variables)
        self.rows = len(model.rows)
        return st.SciPyBackend().solve(model)


n = st.Network()
x = st.State("purchased", upper=20)
n.add_process("Buy", outputs={"Water": x}, cost=3 * x)
n.add_process("Use", inputs={"Water": 4})
adapter = CountingBackend()
result = n.optimize(backend=adapter)
assert (adapter.columns, adapter.rows) == (1, 1)
assert round(result.objective, 6) == 12
```

## Translating the model

1. Create one variable per `model.variables` entry, preserving order.
   Read the lower bound, upper bound and kind from `variable.state`.
   `model.columns` maps each scenario, process, time and state name to a
   column. Shared decisions already have matching indices.
2. Compiled expressions have three node types. A `stevfns.model.Ref`
   holds a column index. A `stevfns.expressions.Constant` holds a scalar.
   A `stevfns.expressions.Call` combines arguments using `add`, `mul`,
   `square`, `abs`, `sqrt` or `max`. Evaluate them with
   `stevfns.model.evaluate(rule, values)` for a numeric vector.
3. Weight each entry in `model.costs` by `model.probabilities[key[0]]` and
   minimize their sum. Node costs include constant terms. The public
   objective is recomputed from the rules.
4. Sum the signed terms in each row of `model.rows`. Constrain the sum
   to equal zero for `conserve` and to be at most zero for `curtail` or
   `limit`. Keep every row, including the ones outside the default schedule.
   `model.flows` are observables whose expressions already appear in rows.
5. Return `st.Solution(values, solver, duals)` with finite values in column
   order. Supply multipliers in row order using the residual sign convention
   or leave `duals=None`. Return only a successful optimum. Raise
   `st.OptimizationError(status, message)` on unsuccessful termination and
   `st.UnsupportedModelError` for unsupported rules.

`Network.optimize` independently checks bounds, integrality, residuals
and finite values. Its `tolerance` defaults to an absolute `1e-6` in the
model's units. This checks primal feasibility. It cannot certify optimality
for a custom backend. Configure solver-specific tolerances on the adapter
and use sensible units for well-scaled models.

## Built-in adapters

The [CVXPY adapter](../src/stevfns/backends/cvxpy.py) checks convex costs,
affine equality rows and convex inequality residuals using
[disciplined convex programming](https://www.cvxpy.org/tutorial/dcp/index.html).
For instance, `x**2 <= y` is convex. Substituting the same withdrawal
into an exact balance would impose `x**2 == y`, which fails the affine
equality requirement. Use curtailment only if discarding the surplus is
physically meaningful. Choose a solver compatible with the resulting
problem using [CVXPY's solver table](https://www.cvxpy.org/tutorial/solvers/index.html).

The [SciPy adapter](../src/stevfns/backends/scipy.py) collects affine
coefficients into a sparse matrix and calls HiGHS directly through
`scipy.optimize.linprog`. It accepts `linprog` options as keyword arguments,
for example `st.SciPyBackend(presolve=True)`. Use it for large linear time
grids or mixed-integer linear models.

The [direct HiGHS adapter](../src/stevfns/backends/highs.py) accepts
continuous LPs. Install `stevfns[highs]` or run `uv sync --locked --extra highs`.
Create one `backend = st.HighsBackend()` and keep passing it to
`network.optimize(backend=backend)` as parameters change. Cost and right-hand
side updates can reuse the native LP and its simplex basis. A new network
layout or changed matrix coefficients trigger a rebuild. Use one instance
per independently evolving problem. Keyword options go to highspy.

## Screened HiGHS

Install `stevfns[screened]` and use `backend = st.ScreenedHighsBackend()`.
This experimental CPU backend handles continuous LPs, including negative,
fixed, free and two-sided variable bounds. It uses the compiled matrix, so
the number of assets, time steps, locations and scenarios can vary.

The [order example](../examples/order_fulfillment.py) uses two exact LP
reformulations. For a cost `maximum(a, b)`, minimize a new variable with
lower limits `a` and `b`. For `abs(x)`, use limits `x` and `-x`. The same
construction works inside convex upper limits, convex withdrawals and
concave supplies at curtailing resources. For example, the residual
`demand - (capacity - maximum(a, b)) <= 0` can only improve when the
auxiliary variable is lowered to its minimum. The solver checks that
direction after applying all signs. Exact balances must stay affine.
The argument of an absolute value must also be affine. Other nonlinear
expressions and integer decisions raise `UnsupportedModelError`. The public
result contains the original decisions, expressions and row prices.

Screening targets sparse LPs with at least `min_columns` connected
decisions (default 25,000). Independent small problems and dense LPs go
directly to HiGHS. The interior iteration proposes columns to keep and
limits that may bind. HiGHS can first try a small correction to a close
PARDISO estimate. If that step is skipped or fails its checks, HiGHS
solves a restricted primal LP. If the estimated prices cannot certify
this solution, HiGHS solves a restricted dual LP too.
Before accepting a solution the backend checks every original LP row and bound, dual
feasibility, the absolute primal-dual gap and the sum of absolute
complementarity products. All four errors must be at most 1e-7 in the
unscaled LP. On failure it solves the unrestricted LP with HiGHS.
Piecewise rules also get a check against the original objective and
constraints. The native primal and dual feasibility tolerances are 1e-9.
If the full solve reports infeasibility with a positive maximum primal
violation of at most 1e-7, the screened backend discards the basis and
retries the original LP once with presolve off. This can resolve a
rounding error when HiGHS reconstructs a solution after presolve. The
retry uses the same tolerances and must pass the full certificate.

Some large models need more than 160 interior iterations to identify a
useful restriction. At that point the estimator can continue in blocks of
32 iterations, up to 320 in total, while the best error in each block
falls by at least half. The PARDISO path also allows a bounded recovery
period after changing regularization. Only the candidate search changes.
The acceptance checks stay the same. The full decision vector is restored.
When several plans have the same optimal cost, their individual dispatch,
investment decisions and shadow prices can differ.

Reuse the backend for cost and right-hand side changes. Inspect
`backend.last_run.method` after a nonconstant solve to see whether screening
succeeded (`screened`), the full LP ran directly (`direct`), a screen
failed (`fallback`), or an existing LP was reoptimized (`updated`).
`last_run.certificate` describes a successful screen or a certified full
retry. Compare end-to-end
times on your cases, since estimating a solution can cost more than a
direct solve and a fallback pays for both.

The screened and PARDISO extras use PyMetis for sparse ordering where
installed. The Windows extras omit it because the [locked PyMetis release](https://pypi.org/project/pymetis/2025.2.2/#files)
has no Windows wheel. Without PyMetis, SuperLU computes a minimum-degree
order and PARDISO uses its own nested dissection. These permutations affect
only the interior estimate. The returned decisions and prices keep the
original model order.

### Optional parallel CPU factorization

The default factorization uses SciPy's SuperLU. On x86-64 Linux or Windows
with Python 3.12 or newer, install `stevfns[pardiso]` or run
`uv sync --locked --extra pardiso`. This extra downloads Intel MKL and
PyDiso. Pass `st.ScreenedHighsBackend(factorization="pardiso")` to
`network.optimize` to use PARDISO for the interior estimate. Start with
`MKL_NUM_THREADS=4` and `OPENBLAS_NUM_THREADS=1` in the process environment.
Compare several settings on the target machine. The library leaves global
thread settings alone.

PARDISO reuses the sparse analysis across iterations and rescales the
system before each numerical factorization. The estimator checks how much
primal and dual residuals each contribute to the objective gap. When those
contributions are large relative to a small complementarity gap, or the
gap falls below 0.1 while accuracy is still poor, it reduces the diagonal
regularization on large decisions and prices, caps the scaling of small
diagonals and refines the linear solves. Near convergence it ranks
estimates by the largest residual, both gaps and the sum of absolute
residual contributions to cost. This lets it recognize a better plan
when a large flow has reached its rounding limit. The final certificate
always uses the original unscaled LP. The estimator allows up to 64
steps without improvement when refinement starts far from its target.
When the barrier products already sum to less than 1e-7 but the error
score is still between 5e-8 and 1e-4, it can allow twelve steps instead
of six for the row residuals to settle. The overall limit is unchanged.
In the last restricted primal trial,
HiGHS can reconsider which inequalities bind. The resulting estimate
can supply candidate prices. They must pass all four checks above and
have dual infeasibility at most 1e-9. HiGHS still solves for the decisions.
When prices pass immediately, the first compatible parameter update
prepares the old dual basis and then solves the updated full LP. Include
that work when measuring a series of scenarios. Check
`backend.last_run.certified_estimate_prices` to see whether the estimate
supplied the prices on the most recent solve.

If the PARDISO estimate stalls short of its target, the estimator can
take one extra Newton step to improve feasibility. It recomputes the
balance errors in original units and keeps the estimated prices fixed.
The candidate must reduce the worst violation without increasing the
sum of absolute row residuals weighted by price.

Sometimes improving feasibility alone leaves too much cost in small
nonzero decisions. Near the certificate threshold the estimator can also
predict decisions and prices together, then correct the balance residual
using the same factors. HiGHS tries the feasibility proposal first. Each
attempt must pass the full original LP checks with its own prices.
The original estimate remains available if both proposals fail.
`backend.last_run.refined_estimate` is true when a correction from either
proposal passes. `refined_prices` identifies the joint proposal.

For a close estimate, HiGHS can minimize the sum of absolute changes to
the proposed decisions. The first correction uses violated rows and the
selected decisions that can affect them. All other decisions retain their
estimated values. If a change disturbs another balance or limit, the next
trial includes that row and its eligible decisions. If a local correction
fails or reaches 12 rounds, the solver can retry on all rows with a wider
set of decisions. This last correction uses a tighter primal tolerance
of 5e-10 to leave room for rounding. Each proposed point gets up to 1,000
simplex iterations for local corrections. The wider retry can use any
remaining iterations plus one iteration per 200 standard-form variables,
with a minimum of 1,000 and a maximum of 10,000 reserved iterations.
All attempts share the overall screening budget.

A small change alone says nothing about economic optimality.
The adjusted decisions and estimated prices must pass the same checks
on the original objective, constraints and bounds, including the 1e-9
dual threshold. When this succeeds, `backend.last_run.corrected_estimate`
is true. The fields `correction_rows` and `primal_columns` count the rows
and decisions in the last successful correction. The initial interior
estimate and final checks still use the complete problem.

If a joint prediction was available and every attempted correction
failed, PARDISO can make one more estimate. Small decisions coupled to
large coefficients can be sensitive to the units used during estimation.
The retry multiplies every standard-form right-hand side by 16, including
finite bound ranges. This scales the decisions and the objective together.
Prices keep their units. The backend divides the proposed decisions by 16
before correction and checks the original LP at unchanged tolerances.
If that fails, restricted economic trials still use the first estimate.

`backend.last_run.rescale_attempted` records this extra attempt.
`estimate_s` includes both estimates. The iteration number and system
size describe the first estimate. A successful first correction skips
the second estimate entirely.

### Unused capacity with zero cost

If installing capacity costs nothing and there is no upper limit, an
interior estimate can leave a large amount of unused capacity in a plan
that already has the optimal cost. After a successful correction the
backend can solve a small second LP. It seeks to reduce absolute values
along directions that could otherwise grow indefinitely at zero cost.
Every decision with a nonzero objective coefficient stays fixed, even
when the coefficient is very small. The solver keeps all original limits
and balances and never moves a decision past zero.

The second LP can use up to 1,000 of the remaining simplex iterations.
Its prices and basis are discarded. The revised plan must pass the full
certificate using the original costs and the previously certified prices.
If it fails, the earlier certified plan stands. The field
`backend.last_run.trimmed_columns` counts changes larger than 1e-7.
This tie-break can remove excess stock. It does not make a dispatch or
investment plan unique.
