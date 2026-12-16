"""Compare complete checked hybrid solves. The CPU and GPU differ only in PDHG."""

from time import perf_counter

import numba as nb
import numpy as np
from compare import cuts
from dispatch import FEE, SIZES
from gpu import setup
from linked import ZONES, linked_matrices, profiles
from polish import trial
from same_math import cpu


def host_engine(d, p, iterations, first=0, zones=ZONES):
    if zones < 2 or not len(d) or len(d) % zones or d.shape != p.shape:
        raise ValueError("Expected complete rings with matching demand and prices")
    raw = cpu(d.astype(np.float32), p.astype(np.float32), iterations, first, zones)
    all_states = raw.transpose(0, 2, 3, 1).reshape(1, len(SIZES), *d.shape, 5)
    if first:
        # At any capacity up to the minimum load, all cheap units can
        # produce in every hour. Backup at price 5 supplies the remainder.
        # The schedule repair reconstructs those outputs from zero flows.
        all_states[0, :first, :, :, 3] = 5
    return all_states[..., :4], all_states[..., 4]


def run():
    nb.set_num_threads(min(nb.get_num_threads(), 8))
    device, pipeline = setup(168, ZONES)
    for scenarios in (4, 16):
        d, p = profiles(scenarios, 168)
        t = perf_counter()
        k, value, path = cuts(d, p, FEE, assemble=linked_matrices)
        print(
            scenarios,
            "basis reuse CPU cuts",
            perf_counter() - t,
            "optimum",
            k,
            value,
            "path",
            path,
        )
        history = {"GPU": [], "CPU": []}
        for rep in range(8):
            order = ("CPU", "GPU") if rep % 2 else ("GPU", "CPU")
            for name in order:
                engine = host_engine if name == "CPU" else None
                cost, _stats, times = trial(device, pipeline, d, p, engine=engine)
                assert abs(cost - value) < 1e-6
                if rep:
                    history[name].append(times)
        for name, traces in history.items():
            print(
                scenarios,
                name,
                "median seconds screen, polish, total",
                np.median(traces, axis=0),
                "total range",
                np.min(traces, axis=0)[2],
                np.max(traces, axis=0)[2],
            )


if __name__ == "__main__":
    run()
