"""Scalar process rules, independent of any solver or time grid."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import datetime
from numbers import Real
from typing import Literal, TypeAlias

Time: TypeAlias = int | datetime
Domain: TypeAlias = Literal["continuous", "integer", "binary"]
Operation: TypeAlias = Literal["add", "mul", "square", "abs", "sqrt", "max"]


def _number(value: float) -> float:
    if not isinstance(value, float) and (
        isinstance(value, bool) or not isinstance(value, Real)
    ):
        raise TypeError(f"Expected a real number, got {value!r}")
    if not math.isfinite(value):
        raise ValueError(f"Expected a finite number, got {value!r}")
    return float(value)


def _label(name: str) -> None:
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Names must be nonempty strings")


class Expr:
    """A symbolic scalar. Use Python arithmetic to write cost and flow rules."""

    def __bool__(self) -> bool:
        raise TypeError("A symbolic expression has no truth value")

    def __add__(self, other: Scalar) -> Expr:
        return Call("add", (self, expression(other)))

    __radd__ = __add__

    def __neg__(self) -> Expr:
        return self * -1

    def __sub__(self, other: Scalar) -> Expr:
        return self + (-expression(other))

    def __rsub__(self, other: Scalar) -> Expr:
        return -self + other

    def __mul__(self, other: Scalar) -> Expr:
        return Call("mul", (self, expression(other)))

    __rmul__ = __mul__

    def __truediv__(self, divisor: float) -> Expr:
        return self * (1 / _number(divisor))

    def __pow__(self, power: int) -> Expr:
        if power != 2:
            raise ValueError("Only the square (**2) is supported")
        return Call("square", (self,))

    def __abs__(self) -> Expr:
        return Call("abs", (self,))

    def leaves(self) -> Iterator[Expr]:
        """Iterate over references and constants in this expression."""
        yield self


Scalar: TypeAlias = Expr | float


@dataclass(frozen=True)
class State(Expr):
    """One component of a process state vector, local to each occurrence.

    A shared component has one decision per occurrence across all scenarios.
    Bounds are inclusive. The default domain is nonnegative continuous.
    """

    name: str
    lower: float = 0
    upper: float = math.inf
    kind: Domain = "continuous"
    shared: bool = False

    def __post_init__(self) -> None:
        _label(self.name)
        if self.kind not in ("continuous", "integer", "binary"):
            raise ValueError(f"Unknown state kind {self.kind!r}")
        if not isinstance(self.shared, bool):
            raise TypeError("shared must be a boolean")
        if self.lower != -math.inf:
            _number(self.lower)
        if self.upper != math.inf:
            _number(self.upper)
        if self.kind == "binary":
            object.__setattr__(self, "lower", max(0, self.lower))
            object.__setattr__(self, "upper", min(1, self.upper))
        if self.lower > self.upper:
            raise ValueError(f"Empty bounds for {self.name!r}")
        if (
            self.kind != "continuous"
            and math.isfinite(self.lower)
            and math.isfinite(self.upper)
        ) and math.ceil(self.lower) > math.floor(self.upper):
            raise ValueError(f"No integer in bounds for {self.name!r}")


@dataclass(frozen=True, eq=False)
class Parameter(Expr):
    """Exogenous data read at (process time, scenario), e.g. a demand profile."""

    value: Callable[[Time, str], float]

    def __post_init__(self) -> None:
        if not callable(self.value):
            raise TypeError("Parameter expects a function of time and scenario")


@dataclass(frozen=True)
class Constant(Expr):
    value: float


@dataclass(frozen=True)
class Call(Expr):
    op: Operation
    args: tuple[Expr, ...]

    def leaves(self) -> Iterator[Expr]:
        for arg in self.args:
            yield from arg.leaves()


def expression(value: Scalar) -> Expr:
    """Coerce a scalar to a rule and validate constants at definition time."""
    return value if isinstance(value, Expr) else Constant(_number(value))


def maximum(left: Scalar, right: Scalar) -> Expr:
    """Pointwise maximum, useful for tiered costs."""
    return Call("max", (expression(left), expression(right)))


def sqrt(value: Scalar) -> Expr:
    """Square root on the nonnegative domain."""
    return Call("sqrt", (expression(value),))
