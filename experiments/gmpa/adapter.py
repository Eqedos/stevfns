"""Translate the GMPA sample asset expressions into native STEVFNs processes.

The external checkout supplies the unmodified asset definitions and input
readers. It never builds a CVXPY Problem or calls a solver in this path.
"""

from __future__ import annotations

import math
import sys
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from importlib import import_module
from pathlib import Path
from types import ModuleType
from typing import Any

import cvxpy as cp
import numpy as np
import pandas as pd
from samples import BASE_TIMESTEPS, CASES, read_structure

import stevfns as st


def _sum(terms):
    """Bound expression depth even when a cost spans hundreds of hours."""
    terms = list(terms)
    if not terms:
        return 0.0
    while len(terms) > 1:
        n = len(terms) - len(terms) % 2
        terms = [terms[i] + terms[i + 1] for i in range(0, n, 2)] + terms[n:]
    return terms[0]


@dataclass
class Decision:
    source: cp.Variable
    process: str
    states: list[st.State]


class Expressions:
    """Map each vector component to a state of its own asset occurrence."""

    def __init__(self, process: str, decisions: dict[int, Decision]):
        self.process = process
        self.decisions = decisions
        self.cache = {}
        self.limits = []
        self.peaks = 0
        self.names = set()

    def variable(self, var):
        if (
            var.ndim != 1
            or not var.attributes["nonneg"]
            or any(
                value is not None and value is not False
                for name, value in var.attributes.items()
                if name != "nonneg"
            )
        ):
            raise st.UnsupportedModelError("Expected a nonnegative continuous vector")
        if var.id in self.decisions:
            raise st.UnsupportedModelError("Cross-asset variables require explicit links")
        name = var.name()
        if name in self.names:
            name = f"{name}#{var.id}"
        self.names.add(name)
        states = [st.State(f"{name}[{i}]") for i in range(var.size)]
        self.decisions[var.id] = Decision(var, self.process, states)
        return np.array(states, dtype=object)

    def convert(self, expr):
        if not isinstance(expr, cp.Expression):
            return float(expr)
        key = id(expr)
        if key not in self.cache:
            self.cache[key] = self._convert(expr)
        return self.cache[key]

    def _convert(self, expr):
        if isinstance(expr, cp.Variable):
            return self.variable(expr)
        if isinstance(expr, cp.Parameter | cp.Constant):
            value = expr.value
            if value is None or not np.isfinite(value).all():
                raise ValueError(f"Missing or nonfinite value for {expr.name()}")
            return np.asarray(value, dtype=float) if expr.ndim else float(value)
        args = [self.convert(a) for a in expr.args]
        x = args[0]
        # Only the operations present in the sample assets are supported.
        match type(expr).__name__:
            case "index" if len(expr.key) == 1:
                part = x[expr.key]
                return part if expr.ndim else part.item()
            case "Promote":
                return np.broadcast_to(x, expr.shape)
            case "Hstack" if expr.ndim == 1:
                return np.concatenate(args)
            case "AddExpression":
                return _sum(args)
            case "NegExpression":
                return -x
            case "multiply":
                return x * args[1]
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
            peak = expr.args[1].args[0]
            if peak.axis is not None or peak.ndim or peak.args[0].ndim != 1:
                raise st.UnsupportedModelError("Expected a scalar peak over a vector")
            bound = st.State(f"peak[{self.peaks}]", lower=-math.inf)
            self.peaks += 1
            self.limits.extend(value - bound for value in self.convert(peak.args[0]))
            return self.convert(expr.args[0]) - bound
        return self.convert(expr)


@dataclass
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
            cost = rules.convert(asset.cost)
            endpoints = defaultdict(list)
            for e in asset.endpoints:
                surplus = e.output and self.balances[e.resource, e.time]
                if e.dynamic:
                    if not e.expr.is_constant() or e.expr.ndim:
                        raise st.UnsupportedModelError("Expected a scalar budget")
                    flow = st.Parameter(e.read)
                else:
                    flow = rules.flow(e.expr, surplus=surplus)
                endpoints[e.resource, e.time, e.output].append(flow)
            inputs, outputs, connections = {}, {}, {}
            for i, ((resource, time, output), flows) in enumerate(endpoints.items()):
                port = str(i)
                connections[port] = resource
                ports = outputs if output else inputs
                ports[port] = st.Arrow(_sum(flows), delay=time if output else -time)
            network.add(
                asset.name,
                st.Process(
                    asset.name, inputs=inputs, outputs=outputs, cost=cost, limits=rules.limits
                ),
                connections=connections,
            )
        return network, list(decisions.values())

    def audit(self, result: st.Result, decisions: list[Decision]) -> tuple[float, float]:
        """Replay the local solution against all original, unlifted asset rules."""
        for d in decisions:
            cols = [result.model.columns["base", d.process, 0, s.name] for s in d.states]
            d.source.save_value(np.array([result.solution.values[c] for c in cols]))
        residuals = defaultdict(list)
        for asset in self.assets:
            for e in asset.endpoints:
                value = float(e.expr.value if isinstance(e.expr, cp.Expression) else e.expr)
                if not math.isfinite(value):
                    raise ValueError("Nonfinite source flow")
                residuals[e.resource, e.time].append(-value if e.output else value)
        if residuals.keys() != self.balances.keys():
            raise ValueError("Original balance endpoints changed")
        worst = 0.0
        for key, terms in residuals.items():
            residual = math.fsum(terms)
            worst = max(worst, residual if self.balances[key] else abs(residual))
        cost = math.fsum(float(asset.cost.value) for asset in self.assets)
        gap = abs(cost - result.objective)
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
    repository: Path, case: str, scenario: str, *, timesteps: int = BASE_TIMESTEPS
) -> Case:
    """Use a trusted checkout's own CSV loaders and technology definitions."""
    if case not in CASES:
        raise ValueError(f"Unknown GMPA sample {case}")
    root = repository.resolve()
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

    class Registry(source.Network_STEVFNs):
        def extract_node(self, location, kind, time):
            key = (f"{kind}@{location}", int(time))
            if key not in self.nodes:
                self.nodes[key] = Node()
            return self.nodes[key]

    folder = root / "data/case_study" / case

    def parameters(name):
        if name not in ("1.5C", "2C", "2.5C", "3C"):
            raise ValueError(f"Unknown emissions scenario {name}")
        if case == "sample_autarky" and name in ("1.5C", "3C") and not (folder / name).exists():
            return folder / "2C"
        return folder / name

    params = parameters(scenario)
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
    times = [t for _, t in registry.nodes]
    registry.system_structure_properties["simulated_timesteps"] = max(times) - min(times) + 1
    registry.scenario_name = scenario
    # Match the source input order but propagate any missing asset parameters.
    names = ("Location_Parameters.csv", "Asset_Parameters.csv", "System_Parameters.csv")
    fingerprint = [(params / file).read_bytes() for file in names]
    location, selection, system = (pd.read_csv(params / file) for file in names)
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
        new = parameters(name)
        if not budgets or [(new / file).read_bytes() for file in names] != fingerprint:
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
    return Case(assets, balances, select)
