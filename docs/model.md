# From a network to an optimization problem

A process is a **rule and a schedule**. A process node is one occurrence of
that rule. Likewise, a resource circle spans time, while a resource node is
one circle at one specific time.

## Graph and time

A network is a directed bipartite graph after time expansion. A process box
$P$ at time $t$ has key $(P,t)$. A resource circle $R$ has a type and an
automatically assigned location ID. Its node at time $s$ has key $(R,s)$.
Process and resource names are in separate namespaces. A box may consume
and produce the same resource. Two arrows with the same ordered endpoints
would be ambiguous, so the network rejects them.

For `schedule(start, period, count)` the process times are

$$
T_P = \{t_0 + m\tau_P \mid 0 \le m < N_P,\ m \in \mathbb{Z}\}.
$$

You can also supply an explicit sequence of distinct ticks or timezone-naive
datetimes. Use one time type throughout the network. For dated models,
convert timestamps to UTC before removing timezone information. Use
`datetime.timedelta` for nonzero delays and periods on a datetime grid.

Each arrow carries its signed destination time minus source time,
$\Delta t_a$. The corresponding resource time is

$$
s = \begin{cases}
t - \Delta t_a & R \rightarrow P, \\
t + \Delta t_a & P \rightarrow R.
\end{cases}
$$

A negative delay is permitted. Resource times need not be process snapshots.
A scheduled process can create an earlier input or a later output. Such
endpoints still get balance rows, even outside the default schedule.
Supply initial stock explicitly and decide how to handle the final stock.
There is no implicit storage or wraparound.

For example, holding one unit of apples for an hour with 2% spoilage
delivers 0.98 units to the next hour. This complete model must store ten
units to supply the order.

```python
import stevfns as st

n = st.Network()
x = st.State("held", upper=12)
n.add_process("Harvest", outputs={"Apples": 10})
n.add_process(
    "Store",
    inputs={"Apples": x},
    outputs={"Apples": st.Arrow(0.98 * x, delay=1)},
    cost=0.1 * x,
)
n.add_process("Order", inputs={"Apples": 9.8}, times=[1])
result = n.optimize()
assert round(result.objective, 6) == 1
```

Use `n.to_dot()` to export the canvas. `n.to_dot(expanded=True)` separates
occurrences and shows both endpoint times. Save the returned string as UTF-8
in `model.dot`. With Graphviz installed, run `dot -Tsvg model.dot -o model.svg`.

## Decisions and units

Within a process, each distinct state name appearing in a cost, arrow or
local limit contributes a component to the state vector. Reusing a name
with different bounds or domains within the same process raises an error.
Using the same state object in two processes creates independent decisions.
Resource balances connect them.

A state defaults to the interval $[0,+\infty)$. Set `lower=-math.inf` to
allow negative values. Binary states intersect the specified bounds with
$[0,1]$. A positive lower bound must hold at **every** scheduled occurrence.
For an optional unit, add a binary state $y$ and enforce
$L y \le x \le U y$ with `limits=[L*y - x, x - U*y]`. Every entry in
`limits` is a residual constrained to be at most zero.

Write costs and flows as scalar expressions using `+`, `-`, `*`, division by
a nonzero number, `**2`, `abs`, `st.maximum` and `st.sqrt`. Data can be a
constant or a `Parameter` callback taking the process time and scenario
name. The callback should return a finite real number and be deterministic.
The compiler resolves a parameter once per occurrence per scenario.

Repeated calls to `compile()` or `optimize()` on one network reuse its
expanded columns, row positions and static rules. Each call reads the
current parameter values, so you can update the source data between
solves. Editing the network invalidates the layout automatically. Earlier
models and results retain their original inputs. The network keeps its
layout in memory until you edit or release it.

Quantities are per occurrence. For a two-hour dispatch with power measured
in MW, multiply by two hours to obtain MWh before balancing against MWh
or applying an energy price. Use consistent units for all arrows at each
circle and a common currency for costs. Arrow rules are algebraic. Bounds
and limits must ensure nonnegative physical quantities when required.

## Objective and balances

Let $\omega$ be a scenario with probability $\pi_\omega$. A deterministic
network uses a single scenario named `base` with probability one. Each
occurrence has a bounded state vector and each arrow has a flow

$$
\underline{x}_P \le x_{\omega,P,t} \le \overline{x}_P,
\qquad
q_{\omega,P,a,t} = f_{\omega,P,a,t}(x_{\omega,P,t}).
$$

After substituting the flows, the optimizer chooses process states to minimize

$$
\sum_\omega \pi_\omega \sum_{P} \sum_{t\in T_P}
c_{\omega,P,t}(x_{\omega,P,t}).
$$

For every scenario, circle and resource time, gather just the arrows meeting
that node. Public net inflow is

$$
B_{\omega,R,s} =
\sum_{e\ \text{entering}\ (R,s)} q_{\omega,e}
-
\sum_{e\ \text{leaving}\ (R,s)} q_{\omega,e}.
$$

Conservation enforces $B=0$. Curtailment permits $B\ge0$. The surplus is
discarded at that node. A positive surplus cannot meet a later order unless
an explicit process carries it forward. Internally the residual is $-B$,
so all inequalities have the form $g(x)\le0$. Balance duals correspond to
this sign convention and include scenario probability through the objective.
For example, when comparing continuous recourse prices across scenarios,
divide by the scenario probability to express them per unit of conditional
demand. Mixed-integer solves have no such duals in the result tables.

## Uncertainty and coupling

Set `scenarios={"low": 0.75, "high": 0.25}` on the network. Probabilities
must be positive and sum to one. Each scenario has its own constraints.
`shared=True` allocates a single column for the same decision across all
scenarios, while `shared=False` allows the decision to depend on the scenario.
This is a two-stage information structure. There is no automatic scenario
tree or partial revelation of uncertainty.

Sharing across scenarios leaves separate decisions at different times.
For a single investment serving multiple hours, schedule the investment once.
Attach multiple output ports with different delays to the same capacity
circle, then draw on that capacity in each operating hour. With curtailment
allowed, unused capacity costs nothing beyond the investment. The
[capacity example](../examples/capacity_expansion.py) uses this construction.

All scenarios and times are solved jointly. With zero arrow delays, time
slices are independent under these rules. A delayed flow can connect a
shipment at one time and a consumer at another through a common balance.
The CPU backends currently solve the assembled model as a whole.
