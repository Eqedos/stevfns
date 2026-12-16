"""Time complete GPU screening passes and check bounds against HiGHS."""

import os
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import wgpu
from adapters import select
from compare import fixed_costs
from dispatch import FEE, SIZES, data
from screen import price_bounds, repair, screen

CHECKS = (10, 30, 100, 200, 300)
TILE_WIDTH = 256
TILE_STEPS = 20
MAX_FUSED_ZONES = 32


# WebGPU's default limits allow 256 invocations and 16 KiB of shared memory.
# Prices and carry each need one vec4 per group of up to four zones.
def tile_width(zones):
    if not 2 <= zones <= MAX_FUSED_ZONES:
        raise ValueError(f"Fused and tiled kernels support 2 to {MAX_FUSED_ZONES} zones")
    return min(TILE_WIDTH, 16384 // (32 * ((zones + 3) // 4)))


def supports_fusion(hours, zones):
    return 2 <= zones <= MAX_FUSED_ZONES and 1 <= hours <= tile_width(zones)


def pack_profiles(demand, price, plans):
    """Six u32 plan slots, then (demand, price) pairs in row-major order."""
    packed = np.empty((3 + demand.size, 2), np.float32)
    ids = packed[:3].view(np.uint32).ravel()
    ids.fill(0)
    ids[: len(plans)] = plans
    data = packed[3:].reshape(*demand.shape, 2)
    data[..., 0] = demand
    data[..., 1] = price
    return packed


@dataclass(frozen=True)
class LinkedPipeline:
    """Remember the ring dimensions compiled into the one-step shader."""

    pipeline: wgpu.GPUComputePipeline
    hours: int
    zones: int


class _RingBatches:
    def run(self, device, demand, price, plans=SIZES):
        rows, hours = demand.shape
        if not rows or hours != self.hours or rows % self.zones or demand.shape != price.shape:
            raise ValueError("Expected matching profiles with complete rings of zones")
        # Keep submissions small on a display adapter. Each scenario includes
        # all requested plans, all zones and every hour in the horizon.
        limit = device.limits["max-storage-buffer-binding-size"]
        size = hours * self.zones * len(plans) * 20
        if size > limit:
            raise ValueError("A complete scenario exceeds the device's storage buffer limit")
        count = max(1, min(limit, 16 * 1024**2) // size)
        batch = (
            min(count, device.limits.get("max-compute-workgroups-per-dimension", 65535))
            * self.zones
        )
        if rows <= batch:
            out = self._batch(device, demand, price, plans)
        else:
            out = np.empty((1, len(plans), rows, hours, 5), np.float32)
            for start in range(0, rows, batch):
                sl = slice(start, start + batch)
                out[:, :, sl] = self._batch(device, demand[sl], price[sl], plans)
        return out[..., :4], out[..., 4]


@dataclass(frozen=True)
class FusedPipeline(_RingBatches):
    pipeline: wgpu.GPUComputePipeline
    hours: int
    zones: int
    iterations: int

    def _batch(self, device, demand, price, plans):
        rows, hours = demand.shape
        packed = pack_profiles(demand, price, plans)
        usage = wgpu.BufferUsage
        profiles = device.create_buffer_with_data(data=packed, usage=usage.STORAGE)
        # Five tightly packed scalars per lane, read back in one synchronization.
        result = device.create_buffer(
            size=demand.size * len(plans) * 20, usage=usage.STORAGE | usage.COPY_SRC
        )
        try:
            group = device.create_bind_group(
                layout=self.pipeline.get_bind_group_layout(0),
                entries=[
                    {"binding": 0, "resource": {"buffer": profiles}},
                    {"binding": 1, "resource": {"buffer": result}},
                ],
            )
            encoder = device.create_command_encoder()
            compute = encoder.begin_compute_pass()
            compute.set_pipeline(self.pipeline)
            compute.set_bind_group(0, group)
            compute.dispatch_workgroups(rows // self.zones, len(plans))
            compute.end()
            device.queue.submit([encoder.finish()])
            raw = device.queue.read_buffer(result)
        finally:
            profiles.destroy()
            result.destroy()
        return np.frombuffer(raw, dtype=np.float32).reshape(1, len(plans), rows, hours, 5)


def tile_schedule(hours, iterations, zones=8):
    """Return (steps per dispatch, dispatches, time tiles) for each pass."""
    if hours < 2 or iterations < 1:
        raise ValueError("Expected at least two hours and a positive iteration count")
    width = tile_width(zones)
    full, tail = divmod(iterations, TILE_STEPS)
    parts = []
    for halo, count in ((TILE_STEPS, full), (tail, 1)):
        if count and halo:
            stride = width - 2 * halo
            parts.append((halo, count, (hours + stride - 1) // stride))
    return parts


@dataclass(frozen=True)
class TiledPipeline(_RingBatches):
    """Run overlapping time tiles. Batch only independent scenarios."""

    passes: tuple[tuple[wgpu.GPUComputePipeline, int, int], ...]
    hours: int
    zones: int
    iterations: int

    def _batch(self, device, demand, price, plans):
        rows, hours = demand.shape
        packed = pack_profiles(demand, price, plans)
        usage = wgpu.BufferUsage
        with ExitStack() as cleanup:
            profiles = device.create_buffer_with_data(data=packed, usage=usage.STORAGE)
            cleanup.callback(profiles.destroy)
            states = []
            for _ in range(2):
                buf = device.create_buffer(
                    size=demand.size * len(plans) * 20,
                    usage=usage.STORAGE | usage.COPY_SRC | usage.COPY_DST,
                )
                cleanup.callback(buf.destroy)
                states.append(buf)
            encoder = device.create_command_encoder()
            encoder.clear_buffer(states[0])
            current = 0
            for pipeline, count, tiles in self.passes:
                groups = [
                    device.create_bind_group(
                        layout=pipeline.get_bind_group_layout(0),
                        entries=[
                            {"binding": 0, "resource": {"buffer": profiles}},
                            {"binding": 1, "resource": {"buffer": states[1 - i]}},
                            {"binding": 2, "resource": {"buffer": states[i]}},
                        ],
                    )
                    for i in range(2)
                ]
                compute = encoder.begin_compute_pass()
                compute.set_pipeline(pipeline)
                for _ in range(count):
                    compute.set_bind_group(0, groups[current])
                    compute.dispatch_workgroups(tiles, len(plans), rows // self.zones)
                    current = 1 - current
                compute.end()
            device.queue.submit([encoder.finish()])
            raw = device.queue.read_buffer(states[current])
        return np.frombuffer(raw, dtype=np.float32).reshape(1, len(plans), rows, hours, 5)


def setup(hours, zones=1, adapter=None, *, fused_iterations=None, tiled_iterations=None):
    if hours < 1 or zones < 1:
        raise ValueError("Use positive hours and zones")
    if tiled_iterations is not None and (
        fused_iterations is not None
        or not 2 <= zones <= MAX_FUSED_ZONES
        or hours < 2
        or tiled_iterations < 1
    ):
        raise ValueError("Unsupported tiled dimensions or iteration count")
    if fused_iterations is not None and (
        not supports_fusion(hours, zones) or fused_iterations < 1
    ):
        raise ValueError("Unsupported fused dimensions or iteration count")
    if adapter is None:
        adapter = select(
            wgpu.gpu.enumerate_adapters_sync(),
            os.environ.get("STEVFNS_GPU", ""),
            os.environ.get("STEVFNS_BACKEND", ""),
        )
    print(adapter.info["device"], adapter.info["backend_type"])
    device = adapter.request_device_sync()
    shader = "linked.wgsl" if zones > 1 else "step.wgsl"
    if fused_iterations is not None or tiled_iterations is not None:
        shader = "fused.wgsl"
    text = Path(__file__).with_name(shader).read_text(encoding="utf-8")
    text = text.replace("ZONES_PLACEHOLDER", f"{zones}u")
    text = text.replace("HOURS_PLACEHOLDER", f"{hours}u")

    def compile_shader(count, halo=0):
        code = text.replace("ITERATIONS_PLACEHOLDER", f"{count}u")
        code = code.replace("WIDTH_PLACEHOLDER", f"{tile_width(zones) if halo else hours}u")
        code = code.replace("HALO_PLACEHOLDER", f"{halo}u")
        module = device.create_shader_module(code=code)
        entry = "tiled" if halo else "main"
        return device.create_compute_pipeline(
            layout="auto", compute={"module": module, "entry_point": entry}
        )

    if tiled_iterations is not None:
        passes = tuple(
            (compile_shader(halo, halo), count, tiles)
            for halo, count, tiles in tile_schedule(hours, tiled_iterations, zones)
        )
        return device, TiledPipeline(passes, hours, zones, tiled_iterations)
    pipeline = compile_shader(fused_iterations)
    if fused_iterations is not None:
        pipeline = FusedPipeline(pipeline, hours, zones, fused_iterations)
    elif zones > 1:
        pipeline = LinkedPipeline(pipeline, hours, zones)
    return device, pipeline


def steps(device, pipeline, demand, price, checkpoints, linked=False, plans=SIZES):
    """Start from zero. Allocate, transfer, dispatch and read back checkpoints."""
    if plans is not SIZES:
        plans = np.asarray(plans)
        if (
            not linked
            or plans.ndim != 1
            or not 1 <= len(plans) <= len(SIZES)
            or plans.dtype.kind not in "iu"
            or plans.min() < 0
            or plans.max() >= len(SIZES)
        ):
            raise ValueError("Expected one to six valid linked plan indices")
    if isinstance(pipeline, (FusedPipeline, TiledPipeline)):
        if not linked or tuple(checkpoints) != (pipeline.iterations,):
            raise ValueError("A fused run needs its single compiled linked checkpoint")
        return pipeline.run(device, demand, price, plans)
    if isinstance(pipeline, LinkedPipeline):
        if (
            not linked
            or demand.shape != price.shape
            or demand.shape[1] != pipeline.hours
            or len(demand) % pipeline.zones
        ):
            raise ValueError("Expected matching profiles with complete rings of zones")
        pipeline = pipeline.pipeline
    usage = wgpu.BufferUsage
    if linked:
        packed = pack_profiles(demand, price, plans)
    else:
        packed = np.stack((demand, np.broadcast_to(price, demand.shape)), axis=-1).astype(
            np.float32
        )
    profiles = device.create_buffer_with_data(data=packed, usage=usage.STORAGE)
    lanes = demand.size * len(plans)
    size = lanes * 16
    states = [
        device.create_buffer(size=size, usage=usage.STORAGE | usage.COPY_SRC | usage.COPY_DST)
        for _ in range(2)
    ]
    results = device.create_buffer(
        size=size * len(checkpoints), usage=usage.COPY_DST | usage.COPY_SRC
    )
    if linked:
        links = [
            device.create_buffer(
                size=lanes * 4, usage=usage.STORAGE | usage.COPY_SRC | usage.COPY_DST
            )
            for _ in range(2)
        ]
        link_results = device.create_buffer(
            size=lanes * 4 * len(checkpoints), usage=usage.COPY_DST | usage.COPY_SRC
        )
    groups = []
    for i in range(2):
        buffers = [profiles, states[i], states[1 - i]]
        if linked:
            buffers.extend([links[i], links[1 - i]])
        entries = [{"binding": j, "resource": {"buffer": buf}} for j, buf in enumerate(buffers)]
        groups.append(
            device.create_bind_group(layout=pipeline.get_bind_group_layout(0), entries=entries)
        )
    encoder = device.create_command_encoder()
    encoder.clear_buffer(states[0])
    if linked:
        encoder.clear_buffer(links[0])
    last = 0
    for j, stop in enumerate(checkpoints):
        compute = encoder.begin_compute_pass()
        compute.set_pipeline(pipeline)
        for i in range(last, stop):
            compute.set_bind_group(0, groups[i % 2])
            compute.dispatch_workgroups((lanes + 127) // 128)
        compute.end()
        encoder.copy_buffer_to_buffer(states[stop % 2], 0, results, size * j, size)
        if linked:
            encoder.copy_buffer_to_buffer(
                links[stop % 2], 0, link_results, lanes * 4 * j, lanes * 4
            )
        last = stop
    device.queue.submit([encoder.finish()])
    raw = device.queue.read_buffer(results)
    out = np.frombuffer(raw, dtype=np.float32).reshape(
        len(checkpoints), len(plans), *demand.shape, 4
    )
    flows = None
    if linked:
        flows = np.frombuffer(device.queue.read_buffer(link_results), dtype=np.float32).reshape(
            len(checkpoints), len(plans), *demand.shape
        )
        for buf in [*links, link_results]:
            buf.destroy()
    for buf in [profiles, *states, results]:
        buf.destroy()
    return out, flows


def run(device, pipeline, demand, price, checkpoints=CHECKS):
    t0 = perf_counter()
    out, _ = steps(device, pipeline, demand, price, checkpoints)
    t1 = perf_counter()
    lower = np.full(len(SIZES), -np.inf)
    upper = np.full(len(SIZES), np.inf)
    records = {}
    for checkpoint, block in zip(checkpoints, out, strict=True):
        # Original FP64 data and CPU reductions. Never trust FP32 residuals for pruning.
        lam = block[..., 3].astype(float)
        h = block[..., :-1, 2].astype(float)
        lower = np.maximum(lower, price_bounds(demand, price, lam).mean(axis=1))
        upper = np.minimum(upper, repair(demand, price, h).mean(axis=1))
        records[checkpoint] = (lower, upper)
    return records, np.array([t1 - t0, perf_counter() - t1, perf_counter() - t0])


def compare(repeat=5):
    d, p = data(720, 12)
    t = perf_counter()
    device, pipeline = setup(d.shape[1])
    print("Setup s", perf_counter() - t)
    _records, cold = run(device, pipeline, d, p)
    print("First call s", cold)
    exact = fixed_costs(d, p, SIZES)
    for checkpoints in (CHECKS, (300,)):
        gpu_times = []
        cpu_times = []
        solve_times = []
        for _ in range(repeat):
            t = perf_counter()
            cpu = screen(d, p, checkpoints)
            cpu_times.append(perf_counter() - t)
            stats, times = run(device, pipeline, d, p, checkpoints)
            gpu_times.append(times)
            for i, (lo, hi) in stats.items():
                assert np.all(lo <= exact + 1e-6)
                assert np.all(hi >= exact - 1e-6)
                assert np.allclose(cpu[i], stats[i], rtol=1e-5, atol=0.02)
            t = perf_counter()
            build = FEE * len(p) * SIZES
            survivors = SIZES[lo + build <= min(hi + build) + 1e-6]
            polish = fixed_costs(d, p, survivors) + build[survivors]
            solve_times.append(perf_counter() - t)
            assert list(survivors) == [3]
            assert abs(polish.min() - (exact + build).min()) < 1e-6
            tie = (exact[3] - exact[4]) * SIZES
            assert {3, 4}.issubset(SIZES[lo + tie <= min(hi + tie) + 1e-6])
        for i, (lo, hi) in stats.items():
            print(
                i,
                "min LB",
                min(lo + build),
                "min UB",
                min(hi + build),
                "survivors",
                SIZES[lo + build <= min(hi + build) + 1e-6],
            )
        print("GPU submit + transfer / CPU bounds / total (s)", np.median(gpu_times, axis=0))
        print(
            "CPU NumPy screen s", np.median(cpu_times), "exact polish s", np.median(solve_times)
        )
        print("Hybrid median s", np.median(np.array(gpu_times)[:, 2] + solve_times))


if __name__ == "__main__":
    compare()
