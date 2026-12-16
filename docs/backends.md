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
