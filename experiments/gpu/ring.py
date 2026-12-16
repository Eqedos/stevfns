"""Return a checked STEVFNs result for the eight-zone planning experiment."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import wgpu
from dispatch import FEE
from end_to_end import host_engine
from gpu import FusedPipeline
from linked import ZONES
from numpy.typing import NDArray
from split import split_trial
from validate import build

import stevfns as st
from stevfns.solution import verify


def solve_ring(
    demand: NDArray[np.float64],
    prices: NDArray[np.float64],
    fee: float = FEE,
    *,
    device: wgpu.GPUDevice | None = None,
    pipeline: FusedPipeline | wgpu.GPUComputePipeline | None = None,
    iterations: int = 1000,
    workers: int = 4,
) -> st.Result:
    """Solve complete equally weighted rings and attach labelled flows and balances.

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
        d.ndim != 2
        or d.shape != p.shape
        or not d.size
        or d.shape[0] % ZONES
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

    scenarios, hours = len(d) // ZONES, d.shape[1]
    n = ZONES * hours
    dispatch = np.empty((scenarios, 4 * n - ZONES))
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
        )

    # Map by name and time rather than relying on model allocation order.
    model = build(d, p, fee).compile()
    values = np.full(len(model.variables), np.nan)
    for index, row in enumerate(dispatch):
        scenario = str(index)
        values[model.columns[scenario, "invest", 0, "units per zone"]] = k
        for zone in range(ZONES):
            for t in range(hours):
                i = zone * hours + t
                generator = (scenario, f"generator{zone}", t)
                values[model.columns[*generator, "base"]] = row[i]
                values[model.columns[*generator, "peak"]] = row[n + i]
                values[model.columns[scenario, f"line{zone}", t, "transfer"]] = row[-n + i]
                if t + 1 < hours:
                    col = model.columns[scenario, f"storage{zone}", t, "inventory"]
                    values[col] = row[2 * n + i - zone]

    solver = "ring-cpu" if device is None else "ring-gpu"
    solution = st.Solution(tuple(map(float, values)), solver)
    violation = verify(model, solution, 1e-6)
    result = st.Result(model, solution, violation)
    if not abs(result.objective - value) < 1e-6:
        raise st.OptimizationError("invalid_solution", "Dispatch and model objectives differ")
    return result
