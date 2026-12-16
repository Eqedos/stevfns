"""Validate the GPU path on unseen profiles and on an ordinary STEVFNs network."""

from time import perf_counter

import numpy as np
from dispatch import ETA, FEE, SIZES
from gpu import setup
from linked import ZONES, linked_costs, profiles
from polish import trial

import stevfns as st


def series(values, zone, zones):
    return st.Parameter(lambda t, s: values[int(s) * zones + zone, t])


def build(d, p, fee, zones=ZONES):
    if zones < 2 or not len(d) or len(d) % zones or d.shape != p.shape:
        raise ValueError("Expected complete rings with matching demand and prices")
    scenarios = d.shape[0] // zones
    hours = d.shape[1]
    n = st.Network(range(hours), scenarios={str(i): 1 / scenarios for i in range(scenarios)})
    k = st.State("units per zone", upper=5, kind="integer", shared=True)
    ports = {}
    targets = {}
    for z in range(zones):
        power = f"grid{z}"
        capacity = f"capacity{z}"
        n.add_resource(capacity, balance="curtail")
        for t in range(hours):
            name = f"{z}/{t}"
            ports[name] = st.Arrow(k, delay=t)
            targets[name] = capacity
        a, b = st.State("base", upper=5), st.State("peak", upper=10)
        n.add_process(
            f"generator{z}",
            inputs={capacity: a},
            outputs={power: a + b},
            cost=(series(p, z, zones) * a + 5 * b) / zones,
        )
        n.add_process(f"demand{z}", inputs={power: series(d, z, zones)})
        flow = st.State("transfer", upper=1.5)
        n.add_process(
            f"line{z}",
            inputs={power: flow},
            outputs={f"grid{(z + 1) % zones}": 0.98 * flow},
            cost=0.02 * flow / zones,
        )
        stock = st.State("inventory", upper=15)
        n.add_process(
            f"storage{z}",
            inputs={power: stock},
            outputs={power: st.Arrow(ETA * stock, 1)},
            times=range(hours - 1),
        )
    n.add(
        "invest",
        st.Process("build", outputs=ports, cost=hours * fee * k),
        connections=targets,
        times=[0],
    )
    return n


def run():
    hours = 168
    d, p = profiles(4, hours)
    model = build(d, p, FEE)
    t = perf_counter()
    sol = model.optimize(backend=st.SciPyBackend(mip_rel_gap=1e-9))
    library = sol.objective
    print("Library MILP", library, sol.max_violation, "seconds", perf_counter() - t)
    start = perf_counter()
    device, pipeline = setup(hours, ZONES)
    print("GPU setup", perf_counter() - start)
    cold = trial(device, pipeline, d, p)
    print("Cold hybrid", cold)
    assert abs(cold[0] - library) < 1e-6
    durations = []
    for _ in range(7):
        value, info, times = trial(device, pipeline, d, p)
        assert abs(value - library) < 1e-6
        durations.append(times)
    print("Warm medians", np.median(durations, axis=0), "details", info)
    for seed in range(24, 30):
        d, p = profiles(4, hours, seed)
        values = linked_costs(d, p, SIZES)
        tie = (values[3] - values[4]) / hours
        for fee in (FEE, 3.7, 4.1, tie):
            val, info, times = trial(device, pipeline, d, p, fee=fee)
            truth = min(values + fee * hours * SIZES)
            assert abs(val - truth) < 1e-6
            if fee == tie:
                assert len(info) >= 2
            print(
                "check",
                seed,
                round(fee, 5),
                abs(truth - val),
                "free",
                [v[1] for v in info],
                "attempts",
                [v[2] for v in info],
                "s",
                round(times[-1], 4),
            )


if __name__ == "__main__":
    run()
