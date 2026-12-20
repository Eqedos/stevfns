"""Reusable process templates and resource circles."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from types import MappingProxyType
from typing import Literal, TypeAlias

from .expressions import Expr, Parameter, Scalar, State, Time, _label, expression

Delay: TypeAlias = int | timedelta
Balance: TypeAlias = Literal["conserve", "curtail"]
Direction: TypeAlias = Literal["input", "output"]


def _time(value: Time) -> Time:
    if isinstance(value, datetime):
        if value.utcoffset() is not None:
            raise ValueError("Use timezone-naive timestamps, e.g. convert to UTC first")
    elif isinstance(value, bool) or not isinstance(value, int):
        raise TypeError("Times must be integer ticks or datetime objects")
    return value


def _shift(time: Time, delta: Delay) -> Time:
    if not delta:
        return time
    if isinstance(time, datetime) and isinstance(delta, timedelta):
        return time + delta
    if isinstance(time, int) and isinstance(delta, int):
        return time + delta
    raise TypeError("Use integer offsets with ticks and timedelta offsets with datetimes")


def schedule(start: Time, period: Delay, count: int) -> tuple[Time, ...]:
    """Return count occurrences separated by period, including start."""
    _time(start)
    if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
        raise ValueError("count must be a positive integer")
    _check_delay(period)
    positive = period > 0 if isinstance(period, int) else period > timedelta(0)
    if not positive:
        raise ValueError("period must be positive")
    if isinstance(start, int) != isinstance(period, int):
        raise TypeError("Use integer offsets with ticks and timedelta offsets with datetimes")
    return tuple(_shift(start, i * period) for i in range(count))


def _check_delay(delay: Delay) -> None:
    if isinstance(delay, bool) or not isinstance(delay, (int, timedelta)):
        raise TypeError("An arrow delay must be an integer or timedelta")


@dataclass(frozen=True)
class Resource:
    """A canvas circle. Its location number is allocated by the network."""

    name: str
    kind: str
    location: int
    balance: Balance
    overrides: Mapping[Time, Balance] = field(default_factory=dict, hash=False)

    def __post_init__(self) -> None:
        _label(self.name)
        _label(self.kind)
        if any(
            rule not in ("conserve", "curtail")
            for rule in (self.balance, *self.overrides.values())
        ):
            raise ValueError("Expected balance='conserve' or 'curtail'")
        object.__setattr__(self, "overrides", MappingProxyType(dict(self.overrides)))

    def balance_at(self, time: Time) -> Balance:
        """Resolve the policy at a resource endpoint, including boundary times."""
        return self.overrides.get(time, self.balance)


@dataclass(frozen=True, init=False)
class Arrow:
    """Flow rule and signed destination time minus source time."""

    flow: Expr
    delay: Delay

    def __init__(self, flow: Scalar, delay: Delay = 0) -> None:
        _check_delay(delay)
        object.__setattr__(self, "flow", expression(flow))
        object.__setattr__(self, "delay", delay)


Ports: TypeAlias = Mapping[str, Arrow | Scalar]


@dataclass(frozen=True)
class Port:
    """An input or output on a process template."""

    name: str
    direction: Direction
    arrow: Arrow

    def resource_time(self, time: Time) -> Time:
        """Resolve this arrow relative to its process occurrence."""
        delay = self.arrow.delay
        return _shift(time, -delay if self.direction == "input" else delay)


@dataclass(frozen=True, init=False)
class Process:
    """Rules shared across occurrences. Each limit is an expression <= 0."""

    kind: str
    ports: tuple[Port, ...]
    cost: Expr
    limits: tuple[Expr, ...]
    states: Mapping[str, State]
    _dynamic: tuple[Expr, ...] = field(init=False, repr=False, compare=False)

    def __init__(
        self,
        kind: str,
        *,
        inputs: Ports | None = None,
        outputs: Ports | None = None,
        cost: Scalar = 0,
        limits: Iterable[Scalar] = (),
    ) -> None:
        _label(kind)
        ports = (*_ports(inputs, "input"), *_ports(outputs, "output"))
        rules = tuple(expression(limit) for limit in limits)
        cost_rule = expression(cost)
        states: dict[str, State] = {}
        dynamic: list[Expr] = []
        for rule in (cost_rule, *rules, *(p.arrow.flow for p in ports)):
            has_parameter = False
            for leaf in rule.leaves():
                if isinstance(leaf, State):
                    if states.setdefault(leaf.name, leaf) != leaf:
                        raise ValueError(f"Conflicting definitions of state {leaf.name!r}")
                elif isinstance(leaf, Parameter):
                    has_parameter = True
            # Count each use, even when two ports share the same rule. They
            # need one callback cache for the occurrence on each compile.
            if has_parameter:
                dynamic.append(rule)
        object.__setattr__(self, "_dynamic", tuple(dynamic))
        object.__setattr__(self, "kind", kind)
        object.__setattr__(self, "ports", ports)
        object.__setattr__(self, "cost", cost_rule)
        object.__setattr__(self, "limits", rules)
        object.__setattr__(self, "states", MappingProxyType(states))


def _ports(values: Ports | None, direction: Direction) -> Iterable[Port]:
    if values is not None:
        for name, flow in values.items():
            _label(name)
            yield Port(name, direction, flow if isinstance(flow, Arrow) else Arrow(flow))
