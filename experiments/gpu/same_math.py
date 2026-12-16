"""Compare like-for-like FP32 PDHG screens on native multicore CPU and Vulkan."""

from time import perf_counter

import numba as nb
import numpy as np
from dispatch import FEE, SIZES
from gpu import setup, steps
from linked import ZONES, bounds, linked_costs, profiles


@nb.njit(parallel=True, cache=True)
def cpu(d, p, iterations, first=0, zones=ZONES):
    """One task per plan and scenario. Time-contiguous structure-of-arrays."""
    m, times = d.shape
    scenarios = m // zones
    count = 6 * scenarios
    out = np.zeros((count, 5, zones, times), np.float32)
    eta = np.float32(0.992)
    efficiency = np.float32(0.98)
    sigma = np.float32(0.99 / (2 + 1.98**2 + 1.992**2))
    two = np.float32(2)
    zero = np.float32(0)
    for task in nb.prange(first * scenarios, count):
        k = np.float32(task // scenarios)
        index = (task % scenarios) * zones
        # Each task updates its own entire trajectory with no cross-thread barriers.
        a = out[task, 0]
        b = out[task, 1]
        h = out[task, 2]
        y = out[task, 3]
        f = out[task, 4]
        slack = np.empty((zones, times), np.float32)
        incoming = np.empty((zones, times), np.float32)
        carry = np.empty((zones, times), np.float32)
        for _ in range(iterations):
            for z in range(zones):
                dst = (z + 1) % zones
                for t in range(times):
                    lam = y[z, t]
                    aa = min(max(a[z, t] + (lam - p[index + z, t]), zero), k)
                    bb = min(max(b[z, t] + (lam - np.float32(5)), zero), np.float32(10))
                    hh = zero
                    if t + 1 < times:
                        hh = min(max(h[z, t] + (eta * y[z, t + 1] - lam), zero), np.float32(15))
                    ff = min(
                        max(f[z, t] + (efficiency * y[dst, t] - lam - np.float32(0.02)), zero),
                        np.float32(1.5),
                    )
                    slack[z, t] = d[index + z, t] - two * (aa + bb) + a[z, t] + b[z, t]
                    carry[z, t] = two * hh - h[z, t]
                    incoming[z, t] = two * ff - f[z, t]
                    a[z, t] = aa
                    b[z, t] = bb
                    h[z, t] = hh
                    f[z, t] = ff
            for z in range(zones):
                src = (z + zones - 1) % zones
                for t in range(times):
                    r = slack[z, t] + carry[z, t]
                    if t > 0:
                        r -= eta * carry[z, t - 1]
                    r += incoming[z, t] - efficiency * incoming[src, t]
                    y[z, t] += sigma * r
    return out


def cpu_screen(d, p, iterations):
    x = cpu(d.astype(np.float32), p.astype(np.float32), iterations)
    block = x.transpose(0, 2, 3, 1).reshape(len(SIZES), *d.shape, 5)
    return bounds(d, p, block, block[..., 4])


def gpu_screen(d, p, iterations, device, pipeline):
    out, links = steps(device, pipeline, d, p, (iterations,), linked=True)
    return bounds(d, p, out[0], links[0])


if __name__ == "__main__":
    nb.set_num_threads(min(8, nb.get_num_threads()))
    print("CPU worker count", nb.get_num_threads())
    device, pipeline = setup(168, ZONES)
    for scenarios in (4, 16):
        d, p = profiles(scenarios, 168)
        iterations = 1000
        cpu_screen(d, p, iterations)
        gpu_screen(d, p, iterations, device, pipeline)
        runs = []
        for _ in range(7):
            start = perf_counter()
            host = cpu_screen(d, p, iterations)
            split = perf_counter()
            gpu = gpu_screen(d, p, iterations, device, pipeline)
            end = perf_counter()
            assert np.allclose(host, gpu, atol=0.02, rtol=1e-5)
            runs.append([split - start, end - split])
        print("Scenarios", scenarios, "median CPU and GPU times", np.median(runs, axis=0))
        ref = linked_costs(d, p, SIZES) if scenarios == 4 else None
        for label, (lo, hi) in [("cpu", host), ("gpu", gpu)]:
            if ref is not None:
                assert np.all(lo <= ref + 1e-6)
                assert np.all(hi >= ref - 1e-6)
            build = FEE * p.shape[1] * SIZES
            keep = SIZES[lo + build <= min(hi + build) + 1e-6]
            print(
                label, "survivors", keep, "best LB", min(lo + build), "best UB", min(hi + build)
            )
