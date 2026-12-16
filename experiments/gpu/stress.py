"""Check both devices and the parallel finish, including fees that create ties."""

from concurrent.futures import ThreadPoolExecutor

import numba as nb
import numpy as np
from dispatch import SIZES
from end_to_end import host_engine
from gpu import setup, steps, supports_fusion
from linked import ZONES, linked_costs, profiles
from ring import solve_ring
from split import split_trial


def check_fusion():
    """Compare every lane before the LP finish could hide a shader error."""
    plans = np.array([5, 1, 3])
    for zones, hours, count in (
        (2, 2, 1),
        (3, 37, 31),
        (5, 73, 43),
        (8, 17, 31),
        (8, 168, 1000),
        (8, 256, 100),
        (8, 257, 43),
        (8, 720, 999),
        (10, 168, 1000),
        (10, 171, 61),
        (11, 170, 35),
        (13, 253, 100),
        (32, 64, 71),
        (32, 139, 63),
    ):
        d, p = profiles(2, hours, zones=zones)
        device, pipeline = setup(hours, zones)
        expected = steps(device, pipeline, d, p, (count,), linked=True)
        partial = steps(device, pipeline, d, p, (count,), linked=True, plans=plans)
        for subset, full in zip(partial, expected, strict=True):
            np.testing.assert_array_equal(subset, full[:, plans])
        device.destroy()
        fits = supports_fusion(hours, zones)
        options = [{"fused_iterations": count}] if fits else []
        if not fits or hours >= 168:
            options.append({"tiled_iterations": count})
        for settings in options:
            device, pipeline = setup(hours, zones, **settings)
            actual = steps(device, pipeline, d, p, (count,), linked=True)
            partial = steps(device, pipeline, d, p, (count,), linked=True, plans=plans)
            for subset, full in zip(partial, actual, strict=True):
                np.testing.assert_array_equal(subset, full[:, plans])
            device.destroy()
            for observed, reference in zip(actual, expected, strict=True):
                np.testing.assert_allclose(
                    observed, reference, atol=1e-4, rtol=1e-5, equal_nan=False
                )
        print(zones, "zones", hours, "hours", count, "iterations matched step kernel")


def run():
    if not __debug__:
        raise SystemExit("Run without -O so assertions are active")
    check_fusion()
    nb.set_num_threads(min(nb.get_num_threads(), 8))
    device, pipeline = setup(168, ZONES, fused_iterations=1000)
    summary = {"CPU": [], "GPU": []}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for seed in range(24, 36):
            d, p = profiles(4, 168, seed)
            values = linked_costs(d, p, SIZES)
            tie = (values[3] - values[4]) / 168
            if seed == 24:
                result = solve_ring(d, p, device=device, pipeline=pipeline)
                exact = values + 3.9 * 168 * SIZES
                assert abs(result.objective - min(exact)) < 1e-6
                assert result.max_violation < 1e-6
                print("Labelled GPU result", result.objective, result.max_violation)
            for fee in (3.9, 3.7, 4.1, tie):
                exact = values + fee * 168 * SIZES
                report = []
                for name in ("CPU", "GPU") if seed % 2 else ("GPU", "CPU"):
                    engine = host_engine if name == "CPU" else None
                    k, cost, times = split_trial(device, pipeline, d, p, pool, engine, fee=fee)
                    error = max(abs(cost - min(exact)), abs(cost - exact[k]))
                    assert error < 1e-6
                    report.append((name, int(k), round(times[-1], 4)))
                    summary[name].append((error, times[-1]))
                print(seed, round(fee, 5), report)
    for name, runs in summary.items():
        gap, times = np.array(runs).T
        print(
            name,
            len(times),
            "max absolute error",
            max(gap),
            "seconds quantiles",
            np.quantile(times, [0.1, 0.5, 0.9]),
        )


if __name__ == "__main__":
    run()
