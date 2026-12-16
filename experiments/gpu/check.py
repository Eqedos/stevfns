"""Smoke checks for the optional benchmarks. No graphics adapter required."""

from types import SimpleNamespace

import numpy as np
from adapters import select
from compare import cuts, fixed_costs
from dispatch import SIZES, data
from gpu import supports_fusion
from linked import ZONES, linked_costs, linked_matrices, profiles
from screen import screen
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


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O so assertions are active")
    check_adapters()
    check_models()
    print("Adapter selection, storage, bounds and linked dispatch checks passed.")
