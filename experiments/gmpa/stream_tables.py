"""Render a checked global solution with at most one asset graph in memory."""

from __future__ import annotations

import csv
import math
from contextlib import ExitStack
from pathlib import Path

import numpy as np
from adapter import Case
from stream import TableIndex

import stevfns as st
from stevfns.model import evaluate


def export_streamed(
    case: Case,
    index: TableIndex,
    solution: st.Solution,
    objective: float,
    scenario: str,
    path: Path,
) -> None:
    """Evaluate local rules in global column order and keep the original prices."""
    path.mkdir(parents=True)
    supply = np.zeros(len(index.balances))
    use = np.zeros_like(supply)
    costs = []
    with ExitStack() as stack:

        def table(name: str, columns: str):
            file = stack.enter_context((path / f"{name}.csv").open("x", newline=""))
            writer = csv.writer(file, lineterminator="\n")
            writer.writerow(["scenario", *columns.split()])
            return writer.writerow

        state = table("states", "process time state value")
        cost = table("costs", "process time cost weighted_cost")
        flow = table("flows", "process time direction port resource resource_time flow")
        balance = table(
            "balances", "resource time rule inflow outflow net_inflow curtailment dual"
        )

        # Match the label order of Result's tables. The indices always
        # refer to the single LP, including unused entries and peak states.
        for asset in sorted(case.assets, key=lambda a: a.name):
            keys = {(e.resource, e.time) for e in asset.endpoints}
            local = Case([asset], {k: case.balances[k] for k in keys}, case.select)
            network, _ = local.network()
            model = network.compile()
            values = solution.values[index.columns[asset.name]]
            if len(values) != len(model.variables):
                raise ValueError("Export layout differs from solved decisions")
            for (_, name, time, label), col in sorted(model.columns.items()):
                state((scenario, name, time, label, values[col]))
            amount = model.objective(values)
            costs.append(amount)
            cost((scenario, asset.name, 0, amount, amount))
            for item in sorted(
                model.flows, key=lambda f: (f.edge.port.direction, f.edge.port.name)
            ):
                edge = item.edge
                direction = edge.port.direction
                value = evaluate(item.rule, values)
                totals = supply if direction == "output" else use
                totals[index.balances[edge.resource]] += value
                flow(
                    (scenario, *edge.process, direction, edge.port.name, *edge.resource, value)
                )
            del model, network
        if not abs(math.fsum(costs) - objective) < 1e-6:
            raise ValueError("Export costs differ from checked objective")

        # Balances follow all local limits in the LP. Never substitute
        # a price from an auxiliary correction or a single asset.
        prices = solution.duals
        for key, i in sorted(index.balances.items()):
            curtail = case.balances[key]
            net = supply[i] - use[i]
            if not math.isfinite(net) or (abs(net) if not curtail else -net) > 1e-6:
                raise ValueError("Export flows differ from checked balances")
            price = "" if prices is None else prices[len(prices) - len(supply) + i]
            rule = "curtail" if curtail else "conserve"
            surplus = max(0.0, net) if curtail else 0.0
            balance((scenario, *key, rule, supply[i], use[i], net, surplus, price))
