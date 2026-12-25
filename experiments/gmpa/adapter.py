"""Translate the GMPA sample asset expressions into native STEVFNs processes.

The external checkout supplies the unmodified asset definitions and input
readers. It never builds a CVXPY Problem or calls a solver in this path.
"""

from __future__ import annotations

import math
import sys
from collections import defaultdict
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from importlib import import_module
from pathlib import Path
from types import ModuleType
from typing import Any

import cvxpy as cp
import numpy as np
import pandas as pd
from samples import TABLES, case_folder, read_structure, scenario_folder

import stevfns as st
from stevfns.expressions import _number


def _sum(terms):
    """Bound expression depth even when a cost spans hundreds of hours."""
    if not isinstance(terms, list):
        terms = list(terms)
    if not terms:
        return 0.0
    while len(terms) > 1:
        n = len(terms) - len(terms) % 2
        terms = [terms[i] + terms[i + 1] for i in range(0, n, 2)] + terms[n:]
    return terms[0]


def _maximum(left, right):
    if isinstance(left, st.Expr) or isinstance(right, st.Expr):
        return st.maximum(left, right)
    return max(_number(left), _number(right))


@dataclass
class Decision:
    source: cp.Variable
    process: str
    states: list[st.State]


class Expressions:
    """Map real scalar and vector decisions to states of their own asset."""

    def __init__(self, process: str, decisions: dict[int, Decision]):
        self.process = process
        self.decisions = decisions
        self.cache = {}
        self.envelopes = []
        self.peaks = 0
        self.components = 0
        self.names = {"peak"}  # Reserved for the dispatch envelope.

    def variable(self, var):
        attrs = var.attributes
        if var.ndim > 1 or any(
            value is not None and value is not False
            for name, value in attrs.items()
            if name not in {"nonneg", "nonpos", "bounds"}
        ):
            raise st.UnsupportedModelError("Expected a real continuous scalar or vector")
        if var.id in self.decisions:
            raise st.UnsupportedModelError("Cross-asset variables require explicit links")
        name = var.name()
        while name in self.names:
            name = f"{name}#{var.id}"
        self.names.add(name)
        # An unmarked CVXPY variable is free. Preserve explicit bounds,
        # including fixed components, instead of using the state default.
        lower = 0.0 if attrs["nonneg"] else -math.inf
        upper = 0.0 if attrs["nonpos"] else math.inf
        if attrs.get("bounds") is None:
            states = [st.State(f"{name}[{i}]", lower, upper) for i in range(var.size)]
        else:
            lo, hi = attrs["bounds"]
            low = np.maximum(lower, np.broadcast_to(lo, (var.size,)))
            high = np.minimum(upper, np.broadcast_to(hi, (var.size,)))
            states = [
                st.State(f"{name}[{i}]", float(low[i]), float(high[i])) for i in range(var.size)
            ]
        self.decisions[var.id] = Decision(var, self.process, states)
        self.components += len(states)
        return np.array(states, dtype=object) if var.ndim else states[0]

    def convert(self, expr):
        key = id(expr)
        if key in self.cache:
            return self.cache[key]
        if not isinstance(expr, cp.Expression):
            return float(expr)
        # Most hourly flows just read one element of a cached vector.
        # Keep the source vector instead of a cache entry per subscript.
        if type(expr).__name__ == "index" and len(expr.key) == 1:
            part = self.convert(expr.args[0])[expr.key]
            return part if expr.ndim else part.item()
        value = self._convert(expr)
        self.cache[key] = value
        return value

    def _convert(self, expr):
        if type(expr).__name__ == "multiply":
            return self.convert(expr.args[0]) * self.convert(expr.args[1])
        if isinstance(expr, cp.Variable):
            return self.variable(expr)
        if isinstance(expr, cp.Parameter | cp.Constant):
            value = expr.value
            if value is None or not np.isfinite(value).all():
                raise ValueError(f"Missing or nonfinite value for {expr.name()}")
            return np.asarray(value, dtype=float) if expr.ndim else float(value)
        args = [self.convert(a) for a in expr.args]
        x = args[0]
        match type(expr).__name__:
            case "Promote":
                return np.broadcast_to(x, expr.shape)
            case "reshape" if expr.args[0].ndim <= 1 and expr.ndim <= 1:
                # CVXPY inserts a reshape when stacking scalar choices.
                return np.asarray(x).reshape(expr.shape) if expr.ndim else np.asarray(x).item()
            case "Hstack" if expr.ndim == 1:
                return np.concatenate(args)
            case "AddExpression":
                return _sum(args)
            case "NegExpression":
                return -x
            case "abs":
                return abs(x)
            case "maximum":
                # Keep the expression intact so the backend can check its
                # direction after accounting for the sign of each endpoint.
                maximum = np.frompyfunc(_maximum, 2, 1)
                for other in args[1:]:
                    x = maximum(x, other)
                return x
            case "DivExpression" if expr.args[1].is_constant():
                if np.any(np.asarray(args[1]) == 0):
                    raise ValueError("GMPA division by zero")
                return x / args[1]
            case "MulExpression" if expr.args[0].ndim == expr.args[1].ndim == 1:
                if not any(arg.is_constant() for arg in expr.args):
                    raise st.UnsupportedModelError("Expected constant dot product weights")
                return _sum(x * args[1])
            case "MulExpression" if expr.args[0].ndim == 2 and expr.args[1].ndim == 1:
                if x.dtype == object:
                    raise st.UnsupportedModelError("Expected a constant coefficient matrix")
                return np.array(
                    [_sum(row[i] * args[1][i] for i in np.flatnonzero(row)) for row in x],
                    dtype=object,
                )
            case "Sum" if expr.axis is None and expr.ndim == 0:
                return _sum(x) if isinstance(x, np.ndarray) else x
            case _:
                raise st.UnsupportedModelError(f"Unsupported GMPA expression {type(expr)}")

    def _peak(self, peak):
        if peak.axis is not None or peak.ndim or peak.args[0].ndim != 1:
            raise st.UnsupportedModelError("Expected a scalar peak over a vector")
        bound = st.State(f"peak[{self.peaks}]", lower=-math.inf)
        self.peaks += 1
        self.envelopes.append((self.convert(peak.args[0]), bound))
        return bound

    @property
    def limits(self) -> list[st.Expr]:
        """Materialize scalar peak constraints only for the process compiler."""
        return [v - bound for values, bound in self.envelopes for v in values]

    def _square_charge(self, term, rate):
        """Recognize only a sum of squares of an untransformed real decision."""
        if type(term).__name__ != "Sum" or term.axis is not None:
            return None
        square = term.args[0]
        if (
            type(square).__name__ not in {"power", "PowerApprox"}
            or not isinstance(square.p, cp.Constant)
            or square.p.value != 2
            or not isinstance(square.args[0], cp.Variable)
        ):
            return None
        # Compare before conversion to float. A nonzero extended-precision
        # parameter can otherwise underflow to zero and hide a quadratic cost.
        if rate.value is None or not np.isfinite(rate.value):
            raise ValueError(f"Missing or nonfinite value for {rate.name()}")
        if rate.value != 0:
            raise st.UnsupportedModelError("A nonzero quadratic charge requires a QP solver")
        # Retain its full domain even if the variable has no other use.
        self.convert(square.args[0])
        return 0.0

    def cost(self, expr):
        """Translate additive peak charges and explicitly disabled square costs."""
        if isinstance(expr, cp.max):
            return self._peak(expr)
        if type(expr).__name__ == "AddExpression":
            return _sum(self.cost(term) for term in expr.args)
        if type(expr).__name__ == "multiply" and not expr.ndim:
            left, right = expr.args
            for term, rate in ((left, right), (right, left)):
                if not isinstance(rate, cp.Constant | cp.Parameter) or rate.ndim:
                    continue
                if isinstance(term, cp.max):
                    weight = self.convert(rate)
                    if weight < 0:
                        raise st.UnsupportedModelError("Expected a nonnegative peak charge")
                    if not math.isfinite(weight) or (weight == 0 and rate.value != 0):
                        raise st.UnsupportedModelError("The peak charge is outside float range")
                    return weight * self._peak(term)
                charge = self._square_charge(term, rate)
                if charge is not None:
                    return charge
        return self.convert(expr)

    def flow(self, expr, *, surplus):
        # All peak constraints in these assets are supplies of the form
        # capacity - max(dispatch) to a curtailing node. A local epigraph
        # is equivalent only in the correct direction. Reject other uses.
        if (
            surplus
            and type(expr).__name__ == "AddExpression"
            and len(expr.args) == 2
            and type(expr.args[1]).__name__ == "NegExpression"
            and isinstance(expr.args[1].args[0], cp.max)
        ):
            bound = self._peak(expr.args[1].args[0])
            return self.convert(expr.args[0]) - bound
        return self.convert(expr)


@dataclass(slots=True)
class Endpoint:
    resource: str
    time: int
    output: bool
    expr: Any
    dynamic: bool = False

    def read(self, time: st.Time, scenario: str) -> float:
        return float(self.expr.value)


@dataclass
class Asset:
    name: str
    cost: Any
    endpoints: list[Endpoint] = field(default_factory=list)


@dataclass
class Case:
    assets: list[Asset]
    balances: dict[tuple[str, int], bool]
    select: Callable[[str], None]

    def _endpoints(self, asset: Asset, rules: Expressions, *, fresh: bool) -> dict:
        """Group flows by endpoint and direction, reading budgets once for fresh LPs."""
        endpoints = defaultdict(list)
        for e in asset.endpoints:
            surplus = e.output and self.balances[e.resource, e.time]
            if e.dynamic:
                if not e.expr.is_constant() or e.expr.ndim:
                    raise st.UnsupportedModelError("Expected a scalar budget")
                flow = e.read(0, "base") if fresh else st.Parameter(e.read)
            else:
                flow = rules.flow(e.expr, surplus=surplus)
            endpoints[e.resource, e.time, e.output].append(flow)
        return endpoints

    def network(self) -> tuple[st.Network, list[Decision]]:
        """Place each asset once and use arrow offsets for the full trajectory."""
        network = st.Network()
        overrides = defaultdict(list)
        for (name, time), curtail in self.balances.items():
            if name not in network.resources:
                network.add_resource(name, balance="curtail")
            if not curtail:
                overrides[name].append(time)
        for name, times in overrides.items():
            network.set_balance(name, "conserve", times=times)

        decisions = {}
        for asset in self.assets:
            rules = Expressions(asset.name, decisions)
            cost = rules.cost(asset.cost)
            endpoints = self._endpoints(asset, rules, fresh=False)
            inputs, outputs, connections = {}, {}, {}
            for i, ((resource, time, output), flows) in enumerate(endpoints.items()):
                port = str(i)
                connections[port] = resource
                ports = outputs if output else inputs
                ports[port] = st.Arrow(_sum(flows), delay=time if output else -time)
            ports = {"inputs": inputs, "outputs": outputs, "limits": rules.limits}
            process = st.Process(asset.name, cost=cost, **ports)
            if len(process.states) < rules.components + rules.peaks:
                # An index or a zero matrix column can leave a vector component
                # unused. Keep its domain and export slot without changing cost.
                unused = (
                    state
                    for decision in decisions.values()
                    if decision.process == asset.name
                    for state in decision.states
                    if state.name not in process.states
                )
                process = st.Process(asset.name, cost=cost + 0 * _sum(unused), **ports)
            network.add(asset.name, process, connections=connections)
        return network, list(decisions.values())

    def audit(self, result: st.Result, decisions: list[Decision]) -> tuple[float, float]:
        """Replay the local solution against all original, unlifted asset rules."""

        def values(d: Decision) -> np.ndarray:
            cols = [result.model.columns["base", d.process, 0, s.name] for s in d.states]
            return np.array([result.solution.values[c] for c in cols])

        return self.replay(((d.source, values(d)) for d in decisions), result.objective)

    def replay(
        self, decisions: Iterable[tuple[cp.Variable, np.ndarray]], objective: float
    ) -> tuple[float, float]:
        """Evaluate original assets on their exact source-shaped decisions."""
        worst = 0.0
        for source, raw in decisions:
            values = raw.reshape(source.shape)
            # Check the source domain independently, then replay the actual
            # decisions, preserving any discrepancy in the flows and costs.
            worst = max(worst, float(np.max(abs(source.project(values) - values))))
            source.save_value(values)
        residuals = defaultdict(list)
        for asset in self.assets:
            for e in asset.endpoints:
                value = float(e.expr.value if isinstance(e.expr, cp.Expression) else e.expr)
                if not math.isfinite(value):
                    raise ValueError("Nonfinite source flow")
                residuals[e.resource, e.time].append(-value if e.output else value)
        if residuals.keys() != self.balances.keys():
            raise ValueError("Original balance endpoints changed")
        for key, terms in residuals.items():
            residual = math.fsum(terms)
            worst = max(worst, residual if self.balances[key] else abs(residual))
        cost = math.fsum(
            float(a.cost.value if isinstance(a.cost, cp.Expression) else a.cost)
            for a in self.assets
        )
        gap = abs(cost - objective)
        if not (worst < 1e-6 and gap < 1e-6):
            raise ValueError(f"Source violation {worst}, objective difference {gap}")
        return worst, gap


def source_network(repository: Path) -> ModuleType:
    """Import one trusted checkout's network implementation in this process."""
    root = repository.resolve()
    sys.path.insert(0, str(root))
    try:
        source = import_module("src.network")
    finally:
        sys.path.pop(0)
    if Path(source.__file__).resolve().parent != root / "src/network":
        raise RuntimeError("Run separate GMPA checkouts in separate processes")
    return source


def load_case(
    repository: Path,
    case: str,
    scenario: str,
    *,
    timesteps: int | None = None,
    reusable: bool = True,
) -> Case:
    """Keep the source loader for budget changes only when requested."""
    root = repository.resolve()
    folder = case_folder(root, case)
    params = scenario_folder(folder, scenario)
    source = source_network(root)

    class Node:
        def __init__(self):
            self.curtailment = True
            self.input_edges = {}
            self.output_edges = {}

        def attach_input_edge(self, edge):
            self.input_edges[edge] = registry.active

        def attach_output_edge(self, edge):
            self.output_edges[edge] = registry.active

    resources = {}
    times = {}

    class Registry(source.Network_STEVFNs):
        def extract_node(self, location, kind, time):
            # Many hours refer to the same resource. Store each name once.
            name = f"{kind}@{location}"
            hour = int(time)
            key = (resources.setdefault(name, name), times.setdefault(hour, hour))
            if key not in self.nodes:
                self.nodes[key] = Node()
            return self.nodes[key]

    df = read_structure(folder, timesteps)
    registry = Registry()
    registry.nodes = {}
    registry.system_structure_df = df.iloc[:, :4]
    for i in range(len(df)):
        registry.generate_asset(df.iloc[i])
    assets = []
    for i, asset in enumerate(registry.assets):
        registry.active = i
        asset.build()
        assets.append(Asset(f"{i}:{asset.asset_name}", asset.cost))
    registry.system_structure_properties["simulated_timesteps"] = max(times) - min(times) + 1
    registry.scenario_name = scenario
    # Match the source input order but propagate any missing asset parameters.
    fingerprint = [(params / file).read_bytes() for file in TABLES]
    location, selection, system = (pd.read_csv(params / file) for file in TABLES)
    if not selection.iloc[:, :4].equals(registry.system_structure_df) or not np.array_equal(
        selection["Asset_Number"], np.arange(len(df))
    ):
        raise ValueError("Asset and network rows do not match")
    registry.update(location, selection.iloc[:0], system)
    for i, selected in enumerate(selection["Asset_Type"]):
        registry.assets[i].update(selected)
    budgets = set(df.index[df["Asset_Class"] == "CO2_Budget"])

    def select(name):
        # Within the samples the scenario name affects only the budget
        # reader. Never reuse a network over changed technology inputs.
        new = scenario_folder(folder, name)
        if not budgets or [(new / file).read_bytes() for file in TABLES] != fingerprint:
            raise ValueError("Scenario inputs differ. Build a fresh network.")
        registry.scenario_name = name
        for i in budgets:
            registry.assets[i].update(selection["Asset_Type"].iloc[i])

    balances = {}
    for (resource, time), node in registry.nodes.items():
        balances[resource, time] = node.curtailment
        for edge, owner in node.output_edges.items():
            assets[owner].endpoints.append(Endpoint(resource, time, False, edge.flow))
        for edge, owner in node.input_edges.items():
            assets[owner].endpoints.append(
                Endpoint(resource, time, True, edge.extract_flow(), owner in budgets)
            )
        if not reusable:
            # Every endpoint now has its original CVXPY expression. Break
            # node-edge cycles even when cyclic garbage collection is deferred.
            node.output_edges.clear()
            node.input_edges.clear()
    if not reusable:
        registry.nodes.clear()
        registry.assets.clear()

        def single_scenario(name: str) -> None:
            raise ValueError("Reload this single-scenario case to change its budget")

        return Case(assets, balances, single_scenario)
    return Case(assets, balances, select)
