"""Compare matched CPU and GPU planning runs and save a portable JSON report."""

import argparse
import os
import platform
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from functools import partial
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numba as nb
import numpy as np
import wgpu
from adapters import BACKENDS, select
from compare import cuts
from dispatch import FEE
from end_to_end import host_engine
from gpu import MAX_FUSED_ZONES, setup, supports_fusion, tile_schedule
from linked import ZONES, linked_matrices, profiles
from report import revision, save_report
from split import split_trial


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list-adapters", action="store_true")
    parser.add_argument(
        "--cpu-only", action="store_true", help="Skip GPU enumeration, setup and execution"
    )
    methods = parser.add_mutually_exclusive_group()
    methods.add_argument(
        "--adaptive",
        action="store_true",
        help="Use inventory bounds. Refine surviving plans with the GPU when enabled.",
    )
    methods.add_argument("--presolve", action="store_true", help="Apply CPU capacity bounds")
    parser.add_argument(
        "--device",
        help="Require a GPU name substring, ignoring spaces and case.",
    )
    parser.add_argument("--backend", choices=BACKENDS)
    parser.add_argument("--scenarios", type=int, nargs="+", default=[4, 16])
    parser.add_argument(
        "--kernel",
        choices=("fused", "tiled", "step"),
        help="Default to full horizons when they fit in shared memory",
    )
    parser.add_argument("--finish", choices=("forest", "highs"), default="forest")
    parser.add_argument(
        "--zones", type=int, default=ZONES, help="Locations in each transfer ring"
    )
    parser.add_argument("--hours", type=int, default=168)
    parser.add_argument("--iterations", type=int, default=1000)
    parser.add_argument("--repeat", type=int, default=7)
    parser.add_argument("--threads", type=int, default=8, help="CPU PDHG workers")
    parser.add_argument("--workers", type=int, default=4, help="Parallel dispatch LP workers")
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument("--fee", type=float, default=FEE, help="Investment cost per unit-hour")
    parser.add_argument("--output", type=Path, help="New JSON file (never overwrites)")
    args = parser.parse_args()
    if min(*args.scenarios, args.repeat, args.threads, args.workers, args.iterations) < 1:
        parser.error("Scenarios, repetitions, threads, workers and iterations must be positive")
    if args.zones < 2:
        parser.error("Use at least two zones per ring")
    if args.seed < 0 or args.hours < 2:
        parser.error("Use a nonnegative seed and at least two hours")
    if not np.isfinite(args.fee) or args.fee < 0:
        parser.error("Use a finite nonnegative investment cost")
    if len(set(args.scenarios)) != len(args.scenarios):
        parser.error("Pass distinct scenario counts")
    if args.cpu_only:
        if args.list_adapters or args.device is not None or args.backend or args.kernel:
            parser.error("Do not combine --cpu-only with GPU selection or enumeration")
        return args
    if args.presolve:
        parser.error("Use --cpu-only for presolve. Device comparisons run identical work.")
    if args.device is None:
        args.device = os.environ.get("STEVFNS_GPU", "")
    if args.backend is None:
        args.backend = os.environ.get("STEVFNS_BACKEND", "")
    fits = supports_fusion(args.hours, args.zones)
    if args.kernel == "fused" and not fits:
        parser.error("These hours and zones exceed the fused workgroup limits")
    if args.kernel == "tiled" and args.zones > MAX_FUSED_ZONES:
        parser.error(f"The tiled kernel supports up to {MAX_FUSED_ZONES} zones")
    if args.kernel is None and args.zones > MAX_FUSED_ZONES:
        args.kernel = "step"
    if args.kernel is None:
        args.kernel = "fused" if fits else "tiled"
    return args


def summarize(samples):
    values = np.asarray(samples)
    return {
        "median_s": dict(
            zip(("screen", "finish", "total"), np.median(values, axis=0).tolist(), strict=True)
        ),
        "total_range_s": [float(values[:, 2].min()), float(values[:, 2].max())],
        "samples_s": samples,
    }


def run_case(args, device, pipeline, scenarios):
    # Compare to an independent FP64 master with warm-started LP cuts.
    d, p = profiles(scenarios, args.hours, args.seed, args.zones)
    t = perf_counter()
    winner, target, path = cuts(
        d, p, args.fee, assemble=partial(linked_matrices, zones=args.zones)
    )
    reference_s = perf_counter() - t
    first = {}
    paths = ("CPU",) if args.cpu_only else ("CPU", "GPU")
    samples = {name: [] for name in paths}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for rep in range(args.repeat + 1):
            for name in paths if rep % 2 else reversed(paths):
                result = split_trial(
                    device,
                    pipeline,
                    d,
                    p,
                    pool,
                    host_engine if name == "CPU" else None,
                    iterations=args.iterations,
                    fee=args.fee,
                    presolve=args.presolve,
                    adaptive=args.adaptive,
                    workers=args.workers,
                    zones=args.zones,
                    use_forest=args.finish == "forest",
                )
                k, value, times = result
                if int(k) != winner or not np.isfinite(value) or abs(value - target) > 1e-6:
                    raise RuntimeError(
                        f"{name} selected ({k}, {value}) vs reference ({winner}, {target})"
                    )
                if rep:
                    samples[name].append(times)
                else:
                    first[name] = times
    print(f"{scenarios} scenarios, capacity {winner}, objective {target:.8f}")
    result = {
        "scenarios": scenarios,
        "reference": {
            "choice": winner,
            "objective": float(target),
            "evaluated_sizes": path,
            "seconds": reference_s,
        },
        "first_call_s": first,
    }
    for name in paths:
        stats = summarize(samples[name])
        result[name.lower()] = stats
        print(name, "median ms", {k: round(v * 1000, 2) for k, v in stats["median_s"].items()})
    if not args.cpu_only:
        speedups = {
            stage: result["cpu"]["median_s"][stage] / result["gpu"]["median_s"][stage]
            for stage in ("screen", "total")
        }
        result["speedups"] = speedups
        print(
            f"CPU time / GPU time: screen {speedups['screen']:.2f}x, "
            f"total {speedups['total']:.2f}x"
        )
    return result


def main():
    args = arguments()
    adapters = [] if args.cpu_only else wgpu.gpu.enumerate_adapters_sync()
    if args.list_adapters:
        for a in adapters:
            print(a.info["device"], a.info["adapter_type"], a.info["backend_type"])
        if not adapters:
            print("No adapters found. Check the installed GPU driver.")
        return
    if not __debug__:
        raise SystemExit("Assertions are required. Remove -O or PYTHONOPTIMIZE.")
    nb.set_num_threads(min(args.threads, nb.get_num_threads()))
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    output = args.output or Path("benchmark-results") / f"run-{timestamp}.json"
    if output.exists():
        raise SystemExit(f"Output exists: {output}. Choose a new path.")
    device = pipeline = gpu = setup_seconds = None
    if not args.cpu_only:
        try:
            adapter = select(adapters, args.device, args.backend)
        except (RuntimeError, ValueError) as exc:
            raise SystemExit(str(exc)) from exc
        start = perf_counter()
        device, pipeline = setup(
            args.hours,
            args.zones,
            adapter,
            fused_iterations=args.iterations if args.kernel == "fused" else None,
            tiled_iterations=args.iterations if args.kernel == "tiled" else None,
        )
        setup_seconds = perf_counter() - start
        gpu = {
            k: adapter.info.get(k)
            for k in ("device", "adapter_type", "backend_type", "description", "vendor")
        }
        print(f"Device and pipeline setup {setup_seconds:.3f} s.")
    report = {
        "utc": timestamp,
        "revision": revision(),
        "python": platform.python_version(),
        "os": platform.system(),
        "architecture": platform.machine(),
        "cpu": platform.processor(),
        "gpu": gpu,
        "packages": {
            k: version(k) for k in ("stevfns", "numpy", "scipy", "highspy", "numba", "wgpu")
        },
        "settings": {
            "hours": args.hours,
            "seed": args.seed,
            "fee": args.fee,
            "presolve": args.presolve,
            "adaptive": args.adaptive,
            "repeats": args.repeat,
            "cpu_threads": nb.get_num_threads(),
            "finish_workers": args.workers,
            "iterations": args.iterations,
            "zones": args.zones,
        },
        "kernel": args.kernel,
        "finish": args.finish,
        "setup_s": setup_seconds,
        "sample_columns": ["screen", "finish", "total"],
        "cases": [],
    }
    if args.adaptive:
        print("Adaptive inventory screening. CPU uses inventory hints, GPU refines survivors.")
    print("First call excluded per case.")
    if args.kernel == "tiled":
        report["tile_schedule"] = tile_schedule(args.hours, args.iterations, args.zones)
    for count in args.scenarios:
        print(f"Checking {count} scenarios against the HiGHS reference...", flush=True)
        report["cases"].append(run_case(args, device, pipeline, count))
    save_report(output, report)
    print("Verified and saved", output)


if __name__ == "__main__":
    main()
