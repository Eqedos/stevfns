"""Time complete GPU screening passes and check bounds against HiGHS."""

import os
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


# WebGPU's default limits allow 256 invocations and 16 KiB of shared memory.
# The shader packs eight zones in two vec4s. Prices and carry use 64 bytes/hour.
def supports_fusion(hours, zones):
    return zones == 8 and 1 <= hours <= 256


@dataclass(frozen=True)
class FusedPipeline:
    pipeline: wgpu.GPUComputePipeline
    hours: int
    zones: int
    iterations: int

    def run(self, device, demand, price):
        rows, hours = demand.shape
        if hours != self.hours or rows % self.zones or demand.shape != price.shape:
            raise ValueError("Expected matching profiles with complete rings of zones")
        packed = np.stack((demand, price), axis=-1, dtype=np.float32)
        usage = wgpu.BufferUsage
        profiles = device.create_buffer_with_data(data=packed, usage=usage.STORAGE)
        # Five tightly packed scalars per lane, read back in one synchronization.
        result = device.create_buffer(
            size=demand.size * len(SIZES) * 20, usage=usage.STORAGE | usage.COPY_SRC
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
            compute.dispatch_workgroups(rows // self.zones, len(SIZES))
            compute.end()
            device.queue.submit([encoder.finish()])
            raw = device.queue.read_buffer(result)
        finally:
            profiles.destroy()
            result.destroy()
        out = np.frombuffer(raw, dtype=np.float32).reshape(1, len(SIZES), rows, hours, 5)
        return out[..., :4], out[..., 4]


def setup(hours, zones=1, adapter=None, *, fused_iterations=None):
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
    if fused_iterations is not None:
        shader = "fused.wgsl"
    text = Path(__file__).with_name(shader).read_text(encoding="utf-8")
    text = text.replace("ZONES_PLACEHOLDER", f"{zones}u")
    if fused_iterations is not None:
        text = text.replace("ITERATIONS_PLACEHOLDER", f"{fused_iterations}u")
    module = device.create_shader_module(code=text.replace("HOURS_PLACEHOLDER", f"{hours}u"))
    pipeline = device.create_compute_pipeline(
        layout="auto", compute={"module": module, "entry_point": "main"}
    )
    if fused_iterations is not None:
        pipeline = FusedPipeline(pipeline, hours, zones, fused_iterations)
    return device, pipeline


def steps(device, pipeline, demand, price, checkpoints, linked=False):
    """Start from zero. Allocate, transfer, dispatch and read back checkpoints."""
    if isinstance(pipeline, FusedPipeline):
        if not linked or tuple(checkpoints) != (pipeline.iterations,):
            raise ValueError("A fused run needs its single compiled linked checkpoint")
        return pipeline.run(device, demand, price)
    usage = wgpu.BufferUsage
    packed = np.stack((demand, np.broadcast_to(price, demand.shape)), axis=-1).astype(
        np.float32
    )
    profiles = device.create_buffer_with_data(data=packed, usage=usage.STORAGE)
    lanes = demand.size * len(SIZES)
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
        len(checkpoints), len(SIZES), *demand.shape, 4
    )
    flows = None
    if linked:
        flows = np.frombuffer(device.queue.read_buffer(link_results), dtype=np.float32).reshape(
            len(checkpoints), len(SIZES), *demand.shape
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
