# STEVFNs

**Running a GMPA case?** [Follow the walkthrough](GMPA.md) for setup,
CSV exports and a check against the original model. The
[CPU benchmarks and charts](docs/gmpa/benchmarks.md) cover the four-country
sample through 12,000 steps, more countries and additional technologies.

Build and optimize **Space Time Energy Vector Flow Networks** in Python.
Describe a process once, choose when it runs, and connect it to resources.
STEVFNs creates the time-indexed decisions and balances, minimizes expected
cost, and returns labelled pandas tables.

This is an independent implementation of the STEVFNs 3.0 formulation. Its
network workflow is inspired by [PyPSA](https://pypsa.org/). The package is
at version 0.1.0 and its API can still change.

## Install

Use Python 3.11 or newer. From this checkout, install into your environment
with `python -m pip install .`. To run the locked examples with
[uv](https://docs.astral.sh/uv/), use

```sh
uv sync --locked
uv run python examples/apple_press.py
```

## First network

A shipment leaves every hour and arrives two hours later. Customers require
three units at 10 and six at 11. Each unit shipped costs two.

```python
import stevfns as st

n = st.Network(snapshots=st.schedule(start=8, period=1, count=2))
quantity = st.State("quantity", upper=10)
n.add_process(
    "Ship",
    outputs={"Stock": st.Arrow(quantity, delay=2)},
    cost=2 * quantity,
)

orders = {10: 3, 11: 6}
n.add_process(
    "Deliver",
    inputs={"Stock": st.Parameter(lambda t, s: orders[t])},
    times=orders,
)

result = n.optimize()
print(round(result.objective, 2))  # 18.0
print(result.states.round(3))
print(result.balances.round(3))
```

| Departure | Shipment | Stock time | Delivery | Cost |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 3 | 10 | 3 | 6 |
| 9 | 6 | 11 | 6 | 12 |

The shipment period is one hour. The arrow delay is two hours. Each
`Stock` balance connects the earlier shipment to the later delivery.
Changing the delay changes those connections. It leaves the departure
schedule intact.

## Build a model

- Use `n.add_process(name, inputs=..., outputs=..., cost=...)` for a new box.
  Use `n.add(name, template, connections=...)` to place a reusable `st.Process`.
  A box inherits the network snapshots unless you pass `times=`.
- Input and output names create circles automatically. Reuse a name to
  connect another process. For separate locations, use distinct names with
  the same `kind`. `n.merge_resources(keep, other)` joins compatible circles.
- Each `st.State` defines one component of a process state vector. Bounds
  apply at every occurrence. Use `kind="integer"` or `kind="binary"` for
  discrete decisions. Use `shared=True` for a decision made before the
  scenario is known.
- Balances conserve by default. Use `n.set_balance("Stock", "curtail")` to
  permit surplus, or pass `times=[11]` to change just the last balance.
- Inspect `n.expand()` for nodes and arrows, `n.to_dot()` for Graphviz text,
  and `n.compile()` for columns, costs and constraints before solving.

## Choose a backend

| Backend | Use it for |
| --- | --- |
| `n.optimize()` | CVXPY with Clarabel for continuous convex models, or SciPy/HiGHS for mixed-integer linear models |
| `n.optimize(backend=st.SciPyBackend())` | Sparse LPs and MILPs sent directly to HiGHS |
| `n.optimize(backend=st.HighsBackend())` | Continuous LPs with repeated updates. Install `stevfns[highs]` and reuse the same backend instance |
| `n.optimize(backend=st.ScreenedHighsBackend())` | Experimental CPU acceleration for large sparse continuous LPs. Install `stevfns[screened]`. Check `backend.last_run` to see which method ran |
| `n.optimize(backend=st.CVXPYBackend("CLARABEL", max_iter=300))` | Selecting an installed CVXPY solver and passing solver options |

Convex costs can include squares, absolute values and maxima. A resource
with curtailment can accept a convex withdrawal and a concave supply.
Exact conservation requires a balance that CVXPY recognizes as affine.
The library rejects unsupported expressions. It does not approximate
nonconvex equalities or relax integrality. Mixed-integer nonlinear models
require a compatible solver installed separately.

For large continuous problems, try the [screened backend](docs/backends.md#screened-highs).
It can also turn convex piecewise linear costs and limits into an equivalent LP.
For parallel CPU factorization on x86-64 Linux or Windows with Python 3.12+,
install `stevfns[pardiso]` and use `st.ScreenedHighsBackend(factorization="pardiso")`.
The [order fulfilment example](examples/order_fulfillment.py) combines a tiered
rate with an absolute deviation penalty and a one-day shipping delay.

```sh
uv run --locked --extra screened python examples/order_fulfillment.py
```

## Read the solution

`result.objective` is total expected cost. The following pandas objects
keep the process or resource name, time and scenario attached to each value.

| Attribute | Contents |
| --- | --- |
| `states` | Values indexed by scenario, process, time and state name |
| `flows` | Realized arrows with both endpoint times, direction and port |
| `balances` | Inflow, outflow, net inflow, curtailment and duals when available |
| `costs` | Raw and probability-weighted cost at each occurrence |
| `process_costs` | Expected cost by process across all occurrences |

`result.max_violation` reports the largest absolute primal violation.
An infeasible, unbounded or unsuccessful solve raises `st.OptimizationError`.
Inspect its `status` for the reason. An unsupported formulation raises
`st.UnsupportedModelError`.

## Examples and development

| Runnable example | What to look for |
| --- | --- |
| [Apple press](examples/apple_press.py) | Merge circles, delay harvests, curtail pulp and recover the $32 press cost |
| [Convex dispatch](examples/convex_dispatch.py) | Split generation between two units to minimize quadratic fuel use |
| [Capacity expansion](examples/capacity_expansion.py) | Build once and dispatch separately under two demand scenarios |

See the [model guide](docs/model.md) for the equations and modelling
conventions, the [backend guide](docs/backends.md) for the adapter contract,
the [release notes](docs/release-notes.md) for changes, and the
[contributing guide](CONTRIBUTING.md) for development commands.

## Optional GPU experiments

The [GPU benchmark guide](https://github.com/Eqedos/stevfns/tree/main/experiments/gpu)
includes a Radeon 860M reference, reproducible CPU and GPU comparisons, and
instructions for an RX 9070 XT. The experiments use a separate uv group.
The library and its regular test suite run without GPU dependencies.

## GMPA case studies

The [GMPA runner](experiments/gmpa/README.md) reads compatible case folders
from a separate checkout. It supports the one-, two- and four-country
samples, checks decisions against the source assets and can export results
as CSV. The optional screened backend uses the CPU. Keep the sample
data, solver logs and generated reports outside version control.

Released under the [MIT License](LICENSE).
