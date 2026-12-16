"""Labelled result tables, computed on demand from a solved model."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import pandas as pd

from .model import Key, Model, evaluate
from .solution import Solution


@dataclass(frozen=True)
class Result:
    """A successful solve. All tables retain scenario names, including 'base'."""

    model: Model
    solution: Solution
    max_violation: float

    @property
    def objective(self) -> float:
        """Expected total cost, including constants."""
        return self.model.objective(self.solution.values)

    @cached_property
    def states(self) -> pd.DataFrame:
        """State components by occurrence. Shared decisions appear in every scenario."""
        return (
            pd.DataFrame(
                [(*key, self.solution.values[col]) for key, col in self.model.columns.items()],
                columns=["scenario", "process", "time", "state", "value"],
            )
            .set_index(["scenario", "process", "time", "state"])
            .sort_index()
        )

    @cached_property
    def costs(self) -> pd.DataFrame:
        """Raw and probability-weighted node costs."""
        records = []
        for key, rule in self.model.costs.items():
            cost = evaluate(rule, self.solution.values)
            records.append((*key, cost, cost * self.model.probabilities[key[0]]))
        return (
            pd.DataFrame(
                records, columns=["scenario", "process", "time", "cost", "weighted_cost"]
            )
            .set_index(["scenario", "process", "time"])
            .sort_index()
        )

    @cached_property
    def process_costs(self) -> pd.Series[float]:
        """Expected cost per process, summed over occurrences and scenarios."""
        return self.costs["weighted_cost"].groupby(level="process").sum()

    @cached_property
    def flows(self) -> pd.DataFrame:
        """Each row identifies both endpoints of an arrow and its realized flow."""
        records = []
        for flow in self.model.flows:
            edge = flow.edge
            records.append(
                (
                    flow.scenario,
                    *edge.process,
                    edge.port.direction,
                    edge.port.name,
                    *edge.resource,
                    evaluate(flow.rule, self.solution.values),
                )
            )
        return (
            pd.DataFrame(
                records,
                columns=[
                    "scenario",
                    "process",
                    "time",
                    "direction",
                    "port",
                    "resource",
                    "resource_time",
                    "flow",
                ],
            )
            .set_index(["scenario", "process", "time", "direction", "port"])
            .sort_index()
        )

    @cached_property
    def balances(self) -> pd.DataFrame:
        """Supply, withdrawal and net inflow at each resource time.

        Duals use the weighted objective and the outflow-minus-inflow convention.
        Backends without duals report NaN.
        """
        inflow: dict[Key, float] = {}
        outflow: dict[Key, float] = {}
        for flow in self.model.flows:
            key = (flow.scenario, *flow.edge.resource)
            amounts = inflow if flow.edge.port.direction == "output" else outflow
            amounts[key] = amounts.get(key, 0.0) + evaluate(flow.rule, self.solution.values)
        records = []
        duals = self.solution.duals
        for i, row in enumerate(self.model.rows):
            if row.kind == "limit":
                continue
            supply = inflow.get(row.key, 0.0)
            use = outflow.get(row.key, 0.0)
            surplus = max(0.0, supply - use) if row.kind == "curtail" else 0.0
            dual = float("nan") if duals is None else duals[i]
            records.append((*row.key, row.kind, supply, use, supply - use, surplus, dual))
        return (
            pd.DataFrame(
                records,
                columns=[
                    "scenario",
                    "resource",
                    "time",
                    "rule",
                    "inflow",
                    "outflow",
                    "net_inflow",
                    "curtailment",
                    "dual",
                ],
            )
            .set_index(["scenario", "resource", "time"])
            .sort_index()
        )
