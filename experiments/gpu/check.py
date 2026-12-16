"""Smoke checks for the optional benchmarks. No graphics adapter required."""

from types import SimpleNamespace

import numpy as np
from adapters import select
from compare import cuts, fixed_costs
from dispatch import SIZES, data
from fast_bounds import fast_bounds
from forest import finish, topology
from gpu import supports_fusion
from linked import ZONES, bounds, linked_costs, linked_matrices, profiles
from screen import screen
from split import split_trial
from storage import inventory_dp


def check_adapters():
    def adapter(device, kind, backend):
        return SimpleNamespace(
            info={"device": device, "adapter_type": kind, "backend_type": backend}
        )

    integrated = adapter("AMD Radeon 860M", "IntegratedGPU", "Vulkan")
    discrete = adapter("AMD Radeon RX 9070 XT", "DiscreteGPU", "D3D12")
    vulkan = adapter("AMD Radeon RX 9070 XT", "DiscreteGPU", "Vulkan")
    software = adapter("9070 XT emulated", "CPU", "Vulkan")
    devices = [software, integrated, discrete, vulkan]
    assert select(devices) is vulkan
    assert select(devices, "9070xt", "D3D12") is discrete
    assert select(devices, "860m") is integrated
    try:
        select([software, integrated], "9070 XT")
    except RuntimeError:
        pass
    else:
        raise AssertionError("Unexpected fallback from requested GPU")


def check_models():
    assert supports_fusion(256, ZONES)
    assert not supports_fusion(257, ZONES)
    assert not supports_fusion(256, ZONES + 1)
    assert not supports_fusion(168, 1)
    assert not supports_fusion(168, 4)
    d, p = data(48, 2)
    exact = fixed_costs(d, p, SIZES)
    assert np.allclose(exact, inventory_dp(d, p, SIZES), rtol=0, atol=1e-6)
    for lo, hi in screen(d, p, (10, 100)).values():
        assert np.all(lo <= exact + 1e-6)
        assert np.all(hi >= exact - 1e-6)
    d, p = profiles(2, 24)
    table = linked_costs(d, p, SIZES) + 3.9 * 24 * SIZES
    k, value, _ = cuts(d, p, 3.9, assemble=linked_matrices)
    assert abs(table[k] - table.min()) < 1e-6
    assert abs(value - table.min()) < 1e-6


def check_bounds():
    rng = np.random.default_rng(81)
    for hours in (2, 17, 168):
        d, p = profiles(3, hours)
        raw = rng.uniform(-1, 7, (len(SIZES), *d.shape, 5)).astype(np.float32)
        state, links = raw[..., :4], raw[..., 4]
        expected = bounds(d, p, state, links, return_schedule=True)
        actual = fast_bounds(d, p, state, links)
        for a, b in zip((*actual[:2], *actual[2]), (*expected[:2], *expected[2]), strict=True):
            np.testing.assert_allclose(a, b, atol=1e-10, rtol=0)
    state[0, 0, 0, 3] = np.nan
    with np.testing.assert_raises(ValueError):
        fast_bounds(d, p, state, links)


def check_forest():
    d, p = profiles(1, 24)
    exact = linked_costs(d, p, SIZES)
    problem = linked_matrices(d, p)
    graph = topology(problem["A_eq"])
    hint = np.zeros_like(problem["c"], dtype=np.float32)
    for k in (0, 2, 3):
        problem["bounds"][: d.size, 1] = k
        value = finish(problem, graph, hint)
        assert value is not None
        assert abs(value - exact[k]) < 1e-6
    assert finish(problem, graph, hint, limit=0) is None

    # A completely uninformative screen retains every plan. The last
    # plan exhausts the pivot budget and needs the verified LP fallback.
    problem["bounds"][: d.size, 1] = 5
    assert finish(problem, graph, hint) is None

    def zeros(demand, price, iterations):
        shape = (1, len(SIZES), *demand.shape)
        return np.zeros((*shape, 4), np.float32), np.zeros(shape, np.float32)

    for fee in (0.0, 3.9, (exact[3] - exact[4]) / 24):
        k, value, _ = split_trial(None, None, d, p, engine=zeros, fee=fee)
        costs = exact + fee * 24 * SIZES
        assert abs(value - costs.min()) < 1e-6
        assert abs(value - costs[k]) < 1e-6


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O so assertions are active")
    check_adapters()
    check_models()
    check_bounds()
    check_forest()
    print("Adapter selection, storage, bounds and linked dispatch checks passed.")
