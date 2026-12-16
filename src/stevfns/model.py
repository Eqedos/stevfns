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
    rule: Expr, key: Key, columns: Mapping[StateKey, int], cache: dict[Parameter, Constant]
) -> Expr:
    if isinstance(rule, State):
        return Ref(columns[(*key, rule.name)])
    if isinstance(rule, Parameter):
        if rule not in cache:
            scenario, _, time = key
            try:
                cache[rule] = Constant(_number(rule.value(time, scenario)))
            except (LookupError, ValueError, TypeError) as exc:
                raise ValueError(f"Invalid parameter at {key}: {exc}") from exc
        return cache[rule]
    if isinstance(rule, Call):
        left = _bind(rule.args[0], key, columns, cache)
        if len(rule.args) == 1:
            call = Call(rule.op, (left,))
            if not isinstance(left, Constant):
                return call
        else:
            right = _bind(rule.args[1], key, columns, cache)
            call = Call(rule.op, (left, right))
            if not isinstance(left, Constant) or not isinstance(right, Constant):
                if rule.op == "mul" and left == right:
                    return Call("square", (left,))
                return call
        return Constant(_number(evaluate(call, ())))
    if isinstance(rule, Constant):
        return rule
    raise TypeError(f"Unsupported expression {rule!r}")


def compile_model(network: Network) -> Model:
    """Build one balance per scenario and resource node, substituting flows."""
    graph = network.expand()
    if not graph.process_nodes:
        raise ValueError("Add at least one process before compiling a network")
    variables: list[Variable] = []
    columns: dict[StateKey, int] = {}
    costs: dict[Key, Expr] = {}
    rows: list[Row] = []
    flows: list[Flow] = []
    shared: dict[tuple[str, Time, str], int] = {}
    negative = Constant(-1.0)
    for scenario in network.scenarios:
        data: dict[tuple[str, Time], dict[Parameter, Constant]] = {}
        for node, process in graph.process_nodes.items():
            name, time = node
            key = (scenario, name, time)
            for state in process.states.values():
                local = (*node, state.name)
                if state.shared and local in shared:
                    columns[(scenario, *local)] = shared[local]
                    continue
                index = len(variables)
                if state.shared:
                    shared[local] = index
                columns[(scenario, *local)] = index
                variables.append(
                    Variable(None if state.shared else scenario, name, time, state)
                )
            data[node] = {}
            costs[key] = _bind(process.cost, key, columns, data[node])
            for limit in process.limits:
                rows.append(Row(key, "limit", (_bind(limit, key, columns, data[node]),)))

        terms: dict[Key, list[Expr]] = {}
        for edge in graph.edges:
            rule = _bind(
                edge.port.arrow.flow, (scenario, *edge.process), columns, data[edge.process]
            )
            flows.append(Flow(scenario, edge, rule))
            signed = rule if edge.port.direction == "input" else Call("mul", (rule, negative))
            terms.setdefault((scenario, *edge.resource), []).append(signed)
        for resource, circle in graph.resource_nodes.items():
            key = (scenario, *resource)
            rows.append(Row(key, circle.balance_at(resource[1]), tuple(terms[key])))

    return Model(
        network.scenarios,
        tuple(variables),
        MappingProxyType(columns),
        MappingProxyType(costs),
        tuple(flows),
        tuple(rows),
    )
