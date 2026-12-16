"""Return a checked STEVFNs result for the ring planning experiment."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import cached_property

import numpy as np
import pandas as pd
import wgpu
from dispatch import ETA, FEE
from end_to_end import host_engine
from gpu import FusedPipeline, LinkedPipeline, TiledPipeline
from linked import ZONES
from numpy.typing import NDArray
from split import split_trial
from validate import build

import stevfns as st
from stevfns.solution import verify


@dataclass(frozen=True, eq=False)
class RingPlan:
    """A checked schedule in per-scenario LP order. The arrays belong to this plan."""

    capacity: int
    objective: float
    fee: float
    solver: str
    demand: NDArray[np.float64]
    prices: NDArray[np.float64]
    dispatch: NDArray[np.float64]
    zones: int = ZONES

    @cached_property
    def hourly(self) -> pd.DataFrame:
        """One row per location and hour, with dispatch and physical balance."""
        zones = self.zones
        scenarios = len(self.dispatch)
        hours = self.demand.shape[1]
        n = zones * hours
        shape = scenarios, zones, hours
        x = self.dispatch
        base = x[:, :n].reshape(shape)
        peak = x[:, n : 2 * n].reshape(shape)
        transfer = x[:, -n:].reshape(shape)
        inventory = np.zeros(shape)
        inventory[:, :, :-1] = x[:, 2 * n : -n].reshape(scenarios, zones, hours - 1)
        carry = np.zeros(shape)
        carry[:, :, 1:] = ETA * inventory[:, :, :-1]
        received = 0.98 * np.roll(transfer, 1, axis=1)
        net = base + peak + carry + received - self.demand.reshape(shape) - inventory - transfer
        cost = self.prices.reshape(shape) * base + 5 * peak + 0.02 * transfer
        return pd.DataFrame(
            {
                "demand": self.demand.ravel(),
                "price": self.prices.ravel(),
                "base": base.ravel(),
                "peak": peak.ravel(),
                "inventory": inventory.ravel(),
                "carry_in": carry.ravel(),
                "transfer": transfer.ravel(),
                "received": received.ravel(),
                "net_inflow": net.ravel(),
                "weighted_cost": cost.ravel() / (scenarios * zones),
            },
            index=pd.MultiIndex.from_product(
                [range(scenarios), range(zones), range(hours)],
                names=["scenario", "zone", "time"],
            ),
        )


def plan_ring(
    demand: NDArray[np.float64],
    prices: NDArray[np.float64],
    fee: float = FEE,
    *,
    device: wgpu.GPUDevice | None = None,
    pipeline: FusedPipeline | TiledPipeline | LinkedPipeline | None = None,
    iterations: int = 1000,
    workers: int = 4,
    zones: int = ZONES,
    adaptive: bool = False,
) -> RingPlan:
    """Solve complete equally weighted rings and return a compact hourly plan.

    Rows are scenario-major, then zone, with one column per hour. Omit
    both device and pipeline for CPU screening. The load range guarantees
    enough backup for any clipped transfer in the schedule repair.
    """
    if not __debug__:
        raise RuntimeError("Run with assertions enabled for the LP fallback")
    if (device is None) != (pipeline is None):
        raise ValueError("Provide both the device and the pipeline, or neither")
    d = np.array(demand, dtype=float, order="C", copy=True)
    p = np.array(prices, dtype=float, order="C", copy=True)
    if (
        zones < 2
        or d.ndim != 2
        or d.shape != p.shape
        or not d.size
        or d.shape[0] % zones
        or d.shape[1] < 2
        or iterations < 1
        or workers < 1
    ):
        raise ValueError("Use matching full rings, two or more hours and positive run counts")
    if not (
        np.all((d >= 1.47) & (d <= 8.5))
        and np.all((p >= 0) & (p <= 5))
        and np.isfinite(fee)
        and fee >= 0
    ):
        raise ValueError(
            "Expected demand in [1.47, 8.5], prices in [0, 5] and a finite nonnegative fee"
        )

    scenarios, hours = len(d) // zones, d.shape[1]
    n = zones * hours
    dispatch = np.empty((scenarios, 4 * n - zones))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        k, value, _ = split_trial(
            device,
            pipeline,
            d,
            p,
            pool,
            host_engine if device is None else None,
            iterations=iterations,
            fee=fee,
            dispatch_out=dispatch,
            presolve=device is None and not adaptive,
            adaptive=adaptive,
            workers=workers,
            zones=zones,
        )

    for array in (d, p, dispatch):
        array.setflags(write=False)
    solver = "ring-cpu" if device is None else "ring-gpu"
    return RingPlan(int(k), float(value), fee, solver, d, p, dispatch, zones)


class RingModel:
    """Reuse a STEVFNs layout while converting successive plans to full results."""

    def __init__(self, scenarios: int, hours: int, zones: int = ZONES) -> None:
        self._zones = zones
        if zones < 2 or scenarios < 1 or hours < 2:
            raise ValueError("Expected at least one scenario, two zones and two hours")
        self._demand = np.empty((scenarios * self._zones, hours))
        self._prices = np.empty_like(self._demand)
        fee = self._fee = np.empty(1)
        self._network = build(
            self._demand, self._prices, st.Parameter(lambda t, s: fee[0]), zones
        )
        self._indices: NDArray[np.intp] | None = None

    def _columns(self, model: st.Model) -> NDArray[np.intp]:
        # Use names once to map LP columns, independent of state allocation order.
        hours = self._demand.shape[1]
        n = self._zones * hours
        indices = np.empty((len(model.probabilities), 4 * n - self._zones), dtype=np.intp)
        for scenario, row in zip(model.probabilities, indices, strict=True):
            for z in range(self._zones):
                for t in range(hours):
                    i = z * hours + t
                    generator = scenario, f"generator{z}", t
                    row[i] = model.columns[*generator, "base"]
                    row[n + i] = model.columns[*generator, "peak"]
                    row[-n + i] = model.columns[scenario, f"line{z}", t, "transfer"]
                    if t + 1 < hours:
                        row[2 * n + i - z] = model.columns[
                            scenario, f"storage{z}", t, "inventory"
                        ]
        return indices

    def result(self, plan: RingPlan) -> st.Result:
        """Refresh all inputs and verify the full integer model for one plan."""
        if (
            plan.zones != self._zones
            or plan.demand.shape != self._demand.shape
            or plan.prices.shape != self._prices.shape
        ):
            raise ValueError("Plan dimensions differ from this ring")
        self._demand[:] = plan.demand
        self._prices[:] = plan.prices
        self._fee[0] = plan.fee
        model = self._network.compile()
        if self._indices is None:
            self._indices = self._columns(model)
        values = np.full(len(model.variables), np.nan)
        values[self._indices] = plan.dispatch
        values[model.columns["0", "invest", 0, "units per zone"]] = plan.capacity
        solution = st.Solution(tuple(map(float, values)), plan.solver)
        violation = verify(model, solution, 1e-6)
        result = st.Result(model, solution, violation)
        if not abs(result.objective - plan.objective) < 1e-6:
            raise st.OptimizationError(
                "invalid_solution", "Dispatch and model objectives differ"
            )
        return result


def solve_ring(
    demand: NDArray[np.float64],
    prices: NDArray[np.float64],
    fee: float = FEE,
    *,
    device: wgpu.GPUDevice | None = None,
    pipeline: FusedPipeline | TiledPipeline | LinkedPipeline | None = None,
    iterations: int = 1000,
    workers: int = 4,
    zones: int = ZONES,
    adaptive: bool = False,
) -> st.Result:
    """Build and verify a one-off STEVFNs result for these profiles."""
    plan = plan_ring(
        demand,
        prices,
        fee,
        device=device,
        pipeline=pipeline,
        iterations=iterations,
        workers=workers,
        zones=zones,
        adaptive=adaptive,
    )
    return RingModel(len(plan.dispatch), plan.demand.shape[1], plan.zones).result(plan)
