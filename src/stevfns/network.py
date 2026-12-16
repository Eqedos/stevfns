"""Canvas operations and expansion into a directed bipartite graph."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import TYPE_CHECKING, TypeAlias

from .components import Balance, Port, Ports, Process, Resource, _time
from .expressions import Scalar, Time, _label, _number

if TYPE_CHECKING:
    from .model import Model, _Plan
    from .results import Result
    from .solution import Backend

Node: TypeAlias = tuple[str, Time]


@dataclass(frozen=True)
class Placement:
    """One process box, its schedule and its port-to-circle connections."""

    process: Process
    times: tuple[Time, ...]
    connections: Mapping[str, str]


@dataclass(frozen=True)
class Edge:
    """An arrow with both endpoint times resolved."""

    process: Node
    resource: Node
    port: Port


@dataclass(frozen=True)
class Graph:
    """Snapshot of the time-expanded graph, before duplicating scenarios."""

    process_nodes: Mapping[Node, Process]
    resource_nodes: Mapping[Node, Resource]
    edges: tuple[Edge, ...]


def _times(times: Iterable[Time]) -> tuple[Time, ...]:
    result = tuple(_time(t) for t in times)
    if not result or len(set(result)) != len(result):
        raise ValueError("Schedules must be nonempty and contain unique times")
    if any(isinstance(t, int) != isinstance(result[0], int) for t in result):
        raise TypeError("Cannot mix integer ticks and datetimes")
    return result


def _validate_connections(placement: Placement) -> None:
    endpoints = set()
    for port in placement.process.ports:
        target = placement.connections[port.name]
        _label(target)
        endpoint = (target, port.direction, port.arrow.delay or 0)
        if endpoint in endpoints:
            raise ValueError(f"Duplicate arrow to or from {target!r} at the same offset")
        endpoints.add(endpoint)
        port.resource_time(placement.times[0])


class Network:
    """Build a network of processes on a default schedule of snapshots.

    Scenarios map names to positive probabilities summing to one. The default
    deterministic model has a single scenario called 'base'.
    """

    def __init__(
        self,
        snapshots: Iterable[Time] = (0,),
        *,
        scenarios: Mapping[str, float] | None = None,
    ) -> None:
        self._snapshots = _times(snapshots)
        probabilities = {"base": 1.0} if scenarios is None else dict(scenarios)
        for name, probability in probabilities.items():
            _label(name)
            if _number(probability) <= 0:
                raise ValueError("Scenario probabilities must be positive")
        if not math.isclose(math.fsum(probabilities.values()), 1.0, rel_tol=1e-12):
            raise ValueError("Scenario probabilities must sum to one")
        self._scenarios = MappingProxyType(probabilities)
        self._resources: dict[str, Resource] = {}
        self._processes: dict[str, Placement] = {}
        self._next_location = 1
        self._plan: _Plan | None = None

    @property
    def snapshots(self) -> tuple[Time, ...]:
        """Default occurrence times."""
        return self._snapshots

    @property
    def scenarios(self) -> Mapping[str, float]:
        """Probabilities used to weight the objective."""
        return self._scenarios

    @property
    def resources(self) -> Mapping[str, Resource]:
        """Canvas circles indexed by name."""
        return MappingProxyType(self._resources)

    @property
    def processes(self) -> Mapping[str, Placement]:
        """Canvas boxes indexed by name."""
        return MappingProxyType(self._processes)

    def add_resource(
        self, name: str, *, kind: str | None = None, balance: Balance = "conserve"
    ) -> Resource:
        """Allocate a distinct logical location. Reuse its name to share it."""
        if name in self._resources:
            raise ValueError(f"Resource {name!r} already exists")
        resource = Resource(name, name if kind is None else kind, self._next_location, balance)
        self._plan = None
        self._resources[name] = resource
        self._next_location += 1
        return resource

    def set_balance(
        self, name: str, balance: Balance, *, times: Iterable[Time] | None = None
    ) -> None:
        """Set the rule for specific resource times, or reset the whole circle."""
        resource = self._resources[name]
        self._plan = None
        if times is None:
            self._resources[name] = replace(resource, balance=balance, overrides={})
            return
        overrides = dict(resource.overrides)
        for time in _times(times):
            if isinstance(time, int) != isinstance(self.snapshots[0], int):
                raise TypeError("Resource times must use the same time type as snapshots")
            if balance == resource.balance:
                overrides.pop(time, None)
            else:
                overrides[time] = balance
        self._resources[name] = replace(resource, overrides=overrides)

    def add_process(
        self,
        name: str,
        *,
        inputs: Ports | None = None,
        outputs: Ports | None = None,
        cost: Scalar = 0,
        limits: Iterable[Scalar] = (),
        times: Iterable[Time] | None = None,
        kind: str | None = None,
    ) -> Placement:
        """Define and place a process. Port names directly identify circles."""
        process = Process(
            name if kind is None else kind,
            inputs=inputs,
            outputs=outputs,
            cost=cost,
            limits=limits,
        )
        return self.add(name, process, times=times)

    def add(
        self,
        name: str,
        process: Process,
        *,
        connections: Mapping[str, str] | None = None,
        times: Iterable[Time] | None = None,
    ) -> Placement:
        """Place a template and optionally map its local ports to named circles.

        Missing circles are created with the port name as their resource kind.
        Unmapped ports connect to the circle of the same name.
        """
        _label(name)
        if name in self._processes:
            raise ValueError(f"Process {name!r} already exists")
        schedule = self.snapshots if times is None else _times(times)
        if isinstance(schedule[0], int) != isinstance(self.snapshots[0], int):
            raise TypeError("Process times must use the same time type as snapshots")
        targets = {port.name: port.name for port in process.ports}
        if connections is not None:
            if unknown := connections.keys() - targets.keys():
                raise ValueError(f"Unknown process ports: {sorted(unknown)}")
            targets.update(connections)
        placement = Placement(process, schedule, MappingProxyType(targets))
        _validate_connections(placement)
        for port, target in targets.items():
            if target not in self._resources:
                self.add_resource(target, kind=port)
        self._plan = None
        self._processes[name] = placement
        return placement

    def merge_resources(self, keep: str, other: str) -> None:
        """Redirect every port on other to keep, rejecting conflicting merges."""
        if keep == other:
            raise ValueError("Select two different resources")
        left, right = self._resources[keep], self._resources[other]
        if (left.kind, left.balance, left.overrides) != (
            right.kind,
            right.balance,
            right.overrides,
        ):
            raise ValueError("Only resources of the same kind and balance rule can merge")
        updates = {}
        for name, box in self._processes.items():
            if other in box.connections.values():
                targets = {k: keep if v == other else v for k, v in box.connections.items()}
                updates[name] = replace(box, connections=MappingProxyType(targets))
                _validate_connections(updates[name])
        self._plan = None
        self._processes.update(updates)
        del self._resources[other]

    def optimize(self, *, backend: Backend | None = None, tolerance: float = 1e-6) -> Result:
        """Solve and check all bounds, integrality and rows to absolute tolerance."""
        from .results import Result
        from .solution import verify

        if backend is None:
            from .backends.cvxpy import CVXPYBackend

            backend = CVXPYBackend()
        model = self.compile()
        solution = backend.solve(model)
        return Result(model, solution, verify(model, solution, tolerance))

    def to_dot(self, *, expanded: bool = False) -> str:
        """Export the canvas or time-expanded graph as Graphviz DOT text."""
        from .diagram import to_dot

        return to_dot(self, expanded)

    def compile(self) -> Model:
        """Build the scenario-weighted optimization model without solving."""
        from .model import compile_model

        return compile_model(self)

    def expand(self) -> Graph:
        """Create one resource node per distinct (circle, resource time)."""
        processes: dict[Node, Process] = {}
        resources: dict[Node, Resource] = {}
        edges = []
        for name, box in self._processes.items():
            for time in box.times:
                node = (name, time)
                processes[node] = box.process
                for port in box.process.ports:
                    target = box.connections[port.name]
                    resource = (target, port.resource_time(time))
                    resources[resource] = self._resources[target]
                    edges.append(Edge(node, resource, port))
        return Graph(MappingProxyType(processes), MappingProxyType(resources), tuple(edges))
