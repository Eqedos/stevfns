"""Compare matched CPU and GPU planning runs and save a portable JSON report."""

import argparse
import json
import os
import platform
import subprocess
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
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
from gpu import setup, supports_fusion
from linked import ZONES, linked_matrices, profiles
from split import split_trial


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list-adapters", action="store_true")
    parser.add_argument(
        "--device",
        default=os.environ.get("STEVFNS_GPU", ""),
        help="Require a GPU name substring, ignoring spaces and case.",
    )
    parser.add_argument("--backend", choices=BACKENDS, default=os.getenv("STEVFNS_BACKEND"))
    parser.add_argument("--scenarios", type=int, nargs="+", default=[4, 16])
    parser.add_argument(
        "--kernel", choices=("fused", "step"), help="Default: fuse when the week fits"
    )
    parser.add_argument("--finish", choices=("forest", "highs"), default="forest")
    parser.add_argument("--hours", type=int, default=168)
    parser.add_argument("--iterations", type=int, default=1000)
    parser.add_argument("--repeat", type=int, default=7)
    parser.add_argument("--threads", type=int, default=8, help="CPU PDHG workers")
    parser.add_argument("--workers", type=int, default=4, help="Parallel dispatch LP workers")
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument("--output", type=Path, help="New JSON file (never overwrites)")
    args = parser.parse_args()
    if min(*args.scenarios, args.repeat, args.threads, args.workers, args.iterations) < 1:
        parser.error("Scenarios, repetitions, threads, workers and iterations must be positive")
    if args.seed < 0 or args.hours < 2:
        parser.error("Use a nonnegative seed and at least two hours")
    if len(set(args.scenarios)) != len(args.scenarios):
        parser.error("Pass distinct scenario counts")
    fits = supports_fusion(args.hours, ZONES)
    if args.kernel == "fused" and not fits:
        parser.error("The fused kernel supports up to 256 hours with eight zones")
    if args.kernel is None:
        args.kernel = "fused" if fits else "step"
    return args


def revision():
    """Do not collect machine names, paths, credentials or remote URLs."""
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).parent,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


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
    d, p = profiles(scenarios, args.hours, args.seed)
    t = perf_counter()
    winner, target, path = cuts(d, p, FEE, assemble=linked_matrices)
    reference_s = perf_counter() - t
    first = {}
    samples = {"CPU": [], "GPU": []}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for rep in range(args.repeat + 1):
            for name in ("CPU", "GPU") if rep % 2 else ("GPU", "CPU"):
                result = split_trial(
                    device,
                    pipeline,
                    d,
                    p,
                    pool,
                    host_engine if name == "CPU" else None,
                    iterations=args.iterations,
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
    cpu, gpu = (summarize(samples[k]) for k in ("CPU", "GPU"))
    speedups = {
        stage: cpu["median_s"][stage] / gpu["median_s"][stage] for stage in ("screen", "total")
    }
    print(f"{scenarios} scenarios, capacity {winner}, objective {target:.8f}")
    for name, stats in (("CPU", cpu), ("GPU", gpu)):
        print(name, "median ms", {k: round(v * 1000, 2) for k, v in stats["median_s"].items()})
    print(
        f"CPU time / GPU time: screen {speedups['screen']:.2f}x, total {speedups['total']:.2f}x"
    )
    return {
        "scenarios": scenarios,
        "reference": {
            "choice": winner,
            "objective": float(target),
            "evaluated_sizes": path,
            "seconds": reference_s,
        },
        "first_call_s": first,
        "cpu": cpu,
        "gpu": gpu,
        "speedups": speedups,
    }


def main():
    args = arguments()
    adapters = wgpu.gpu.enumerate_adapters_sync()
    if args.list_adapters:
        for a in adapters:
            print(a.info["device"], a.info["adapter_type"], a.info["backend_type"])
        if not adapters:
            print("No adapters found. Check the installed GPU driver.")
        return
    if not __debug__:
        raise SystemExit("Assertions are required. Remove -O or PYTHONOPTIMIZE.")
    try:
        adapter = select(adapters, args.device, args.backend or "")
    except (RuntimeError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc
    nb.set_num_threads(min(args.threads, nb.get_num_threads()))
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    output = args.output or Path("benchmark-results") / f"run-{timestamp}.json"
    if output.exists():
        raise SystemExit(f"Output exists: {output}. Choose a new path.")
    start = perf_counter()
    fused_iterations = args.iterations if args.kernel == "fused" else None
    device, pipeline = setup(args.hours, ZONES, adapter, fused_iterations=fused_iterations)
    setup_seconds = perf_counter() - start
    info = adapter.info
    report = {
        "utc": timestamp,
        "revision": revision(),
        "python": platform.python_version(),
        "os": platform.system(),
        "architecture": platform.machine(),
        "cpu": platform.processor(),
        "gpu": {
            k: info.get(k)
            for k in ("device", "adapter_type", "backend_type", "description", "vendor")
        },
        "packages": {
            k: version(k) for k in ("stevfns", "numpy", "scipy", "highspy", "numba", "wgpu")
        },
        "settings": {
            "hours": args.hours,
            "seed": args.seed,
            "repeats": args.repeat,
            "cpu_threads": nb.get_num_threads(),
            "finish_workers": args.workers,
            "iterations": args.iterations,
            "zones": ZONES,
        },
        "kernel": args.kernel,
        "finish": args.finish,
        "setup_s": setup_seconds,
        "sample_columns": ["screen", "finish", "total"],
        "cases": [],
    }
    print(f"Device and pipeline setup {setup_seconds:.3f} s. First call excluded per case.")
    for count in args.scenarios:
        print(f"Checking {count} scenarios against the HiGHS reference...", flush=True)
        report["cases"].append(run_case(args, device, pipeline, count))
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
    print("Verified and saved", output)


if __name__ == "__main__":
    main()
