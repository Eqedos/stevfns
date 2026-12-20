"""Compile an expanded network into indexed, solver-neutral scalar rules."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal, TypeAlias, assert_never

from .expressions import Call, Constant, Expr, Parameter, State, Time, _number
from .network import Edge, Network

Key: TypeAlias = tuple[str, str, Time]  # scenario, process or resource, time
StateKey: TypeAlias = tuple[str, str, Time, str]
RowKind: TypeAlias = Literal["conserve", "curtail", "limit"]


@dataclass(frozen=True)
class Ref(Expr):
    """A zero-based column reference in a compiled expression."""

    index: int


@dataclass(frozen=True)
class Variable:
    """A column with bounds and domain. None denotes a shared decision."""

    scenario: str | None
    process: str
    time: Time
    state: State


@dataclass(frozen=True)
class Flow:
    """An observable computed from the variables of its process node."""

    scenario: str
    edge: Edge
    rule: Expr


@dataclass(frozen=True)
class Row:
    """Sum terms to obtain a residual, equal to zero or <= 0.

    A resource residual is withdrawals minus supplies. Limit rows are local
    to a process occurrence. They use the same <= 0 convention.
    """

    key: Key
    kind: RowKind
    terms: tuple[Expr, ...]

    def residual(self, values: Sequence[float]) -> float:
        """Evaluate the unscaled row at the given decision vector."""
        return math.fsum(evaluate(term, values) for term in self.terms)


@dataclass(frozen=True)
class Model:
    """Deterministic equivalent. All data callbacks have been evaluated."""

    probabilities: Mapping[str, float]
    variables: tuple[Variable, ...]
    columns: Mapping[StateKey, int]
    costs: Mapping[Key, Expr]
    flows: tuple[Flow, ...]
    rows: tuple[Row, ...]

    def objective(self, values: Sequence[float]) -> float:
        """Sum occurrence costs with scenario weights."""
        return math.fsum(
            self.probabilities[key[0]] * evaluate(rule, values)
            for key, rule in self.costs.items()
        )


def evaluate(rule: Expr, values: Sequence[float]) -> float:
    """Evaluate a compiled rule without materializing intermediate argument tuples."""
    if isinstance(rule, Constant):
        return rule.value
    if isinstance(rule, Ref):
        return values[rule.index]
    if not isinstance(rule, Call):
        raise TypeError("Expected a compiled expression")
    args = rule.args
    left = evaluate(args[0], values)
    match rule.op:
        case "add":
            return left + evaluate(args[1], values)
        case "mul":
            return left * evaluate(args[1], values)
        case "square":
            return left**2
        case "abs":
            return abs(left)
        case "sqrt":
            return math.sqrt(left)
        case "max":
            return max(left, evaluate(args[1], values))
        case _:
            assert_never(rule.op)


def _bind(
    rule: Expr,
    key: Key,
    columns: Mapping[StateKey, int],
    refs: Sequence[Ref],
    cache: dict[Parameter, Constant],
) -> Expr:
    if isinstance(rule, State):
        return refs[columns[(*key, rule.name)]]
    if isinstance(rule, Parameter):
        if rule not in cache:
            scenario, _, time = key
            try:
                cache[rule] = Constant(_number(rule.value(time, scenario)))
            except (LookupError, ValueError, TypeError) as exc:
                raise ValueError(f"Invalid parameter at {key}: {exc}") from exc
        return cache[rule]
    if isinstance(rule, Call):
        left = _bind(rule.args[0], key, columns, refs, cache)
        if len(rule.args) == 1:
            call = Call(rule.op, (left,))
            if not isinstance(left, Constant):
                return call
        else:
            right = _bind(rule.args[1], key, columns, refs, cache)
            call = Call(rule.op, (left, right))
            if not isinstance(left, Constant) or not isinstance(right, Constant):
                if rule.op == "mul" and left == right:
                    return Call("square", (left,))
                return call
        return Constant(_number(evaluate(call, ())))
    if isinstance(rule, Constant):
        return rule
    raise TypeError(f"Unsupported expression {rule!r}")


_NEGATIVE = Constant(-1.0)


def _signed(edge: Edge, rule: Expr) -> Expr:
    return rule if edge.port.direction == "input" else Call("mul", (rule, _NEGATIVE))


@dataclass(frozen=True, slots=True)
class _Binding:
    """Position of a parameterized cost, limit or flow in an expanded network."""

    key: Key
    rule: Expr
    row: int | None = None  # None for costs
    term: int = 0
    flow: int | None = None


@dataclass(frozen=True)
class _Plan:
    """Immutable topology and static rules. Never retain evaluated callback data."""

    probabilities: Mapping[str, float]
    variables: tuple[Variable, ...]
    columns: Mapping[StateKey, int]
    refs: tuple[Ref, ...]
    costs: Mapping[Key, Expr]
    rows: tuple[Row, ...]
    flows: tuple[Flow, ...]
    bindings: tuple[_Binding, ...]
    shared_data: frozenset[str]

    def bind(self) -> Model:
        if not self.bindings:
            return Model(
                self.probabilities,
                self.variables,
                self.columns,
                self.costs,
                self.flows,
                self.rows,
            )
        costs = None
        rows = list(self.rows)
        flows = list(self.flows)
        terms: dict[int, list[Expr]] = {}
        data: dict[Key, dict[Parameter, Constant]] = {}
        for binding in self.bindings:
            key = binding.key
            # Only retain a callback cache across rules when a process has
            # multiple dynamic rules. Other occurrences can release it now.
            cache = data.setdefault(key, {}) if key[1] in self.shared_data else {}
            rule = _bind(binding.rule, key, self.columns, self.refs, cache)
            if binding.row is None:
                if costs is None:
                    costs = dict(self.costs)
                costs[key] = rule
                continue
            if binding.flow is not None:
                edge = flows[binding.flow].edge
                flows[binding.flow] = Flow(key[0], edge, rule)
                rule = _signed(edge, rule)
            index = binding.row
            if index not in terms:
                terms[index] = list(rows[index].terms)
            terms[index][binding.term] = rule
        for index, values in terms.items():
            row = rows[index]
            rows[index] = Row(row.key, row.kind, tuple(values))
        return Model(
            self.probabilities,
            self.variables,
            self.columns,
            self.costs if costs is None else MappingProxyType(costs),
            tuple(flows),
            tuple(rows),
        )


def _prepare(network: Network) -> _Plan:
    """Expand columns and rows once, leaving parameterized rules for each compile."""
    graph = network.expand()
    if not graph.process_nodes:
        raise ValueError("Add at least one process before compiling a network")
    # Process already found these rules during state inference. The graph
    # retains them, so we can use identity without hashing an expression tree.
    dynamic: set[int] = set()
    shared_data: set[str] = set()
    for name, placement in network.processes.items():
        process = placement.process
        dynamic.update(map(id, process._dynamic))
        if len(process._dynamic) > 1:
            shared_data.add(name)
    variables: list[Variable] = []
    refs: list[Ref] = []
    columns: dict[StateKey, int] = {}
    costs: dict[Key, Expr] = {}
    rows: list[Row] = []
    flows: list[Flow] = []
    bindings: list[_Binding] = []
    shared: dict[tuple[str, Time, str], int] = {}
    positions = {node: i for i, node in enumerate(graph.resource_nodes)}
    for scenario in network.scenarios:
        for node, process in graph.process_nodes.items():
            name, time = node
            key = (scenario, name, time)
            for state in process.states.values():
                local = (*node, state.name)
                if state.shared and local in shared:
                    columns[(scenario, *local)] = shared[local]
                    continue
                index = len(variables)
                refs.append(Ref(index))
                if state.shared:
                    shared[local] = index
                columns[(scenario, *local)] = index
                variables.append(
                    Variable(None if state.shared else scenario, name, time, state)
                )
            if id(process.cost) in dynamic:
                bindings.append(_Binding(key, process.cost))
                costs[key] = process.cost
            else:
                costs[key] = _bind(process.cost, key, columns, refs, {})
            for limit in process.limits:
                if id(limit) in dynamic:
                    bindings.append(_Binding(key, limit, len(rows)))
                else:
                    limit = _bind(limit, key, columns, refs, {})
                rows.append(Row(key, "limit", (limit,)))

        terms: list[list[Expr]] = [[] for _ in positions]
        for edge in graph.edges:
            key = (scenario, *edge.process)
            rule = edge.port.arrow.flow
            i = positions[edge.resource]
            if id(rule) in dynamic:
                bindings.append(_Binding(key, rule, len(rows) + i, len(terms[i]), len(flows)))
            else:
                rule = _bind(rule, key, columns, refs, {})
            flows.append(Flow(scenario, edge, rule))
            terms[i].append(_signed(edge, rule))
        for (resource, circle), values in zip(graph.resource_nodes.items(), terms, strict=True):
            key = (scenario, *resource)
            rows.append(Row(key, circle.balance_at(resource[1]), tuple(values)))

    return _Plan(
        network.scenarios,
        tuple(variables),
        MappingProxyType(columns),
        tuple(refs),
        MappingProxyType(costs),
        tuple(rows),
        tuple(flows),
        tuple(bindings),
        frozenset(shared_data),
    )


def compile_model(network: Network) -> Model:
    """Compile a fresh snapshot, reusing the topology while the network is unchanged."""
    if network._plan is None:
        network._plan = _prepare(network)
    return network._plan.bind()
