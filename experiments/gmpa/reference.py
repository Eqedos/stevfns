"""Run the unmodified GMPA formulation with the repository CLI's HiGHS options.

This script can run in the separate GMPA checkout's locked environment.
"""

import argparse
import json
import math
import platform
import subprocess
import sys
from contextlib import redirect_stdout
from importlib import import_module
from importlib.metadata import version
from io import StringIO
from pathlib import Path
from time import perf_counter

import cvxpy as cp
import pandas as pd
from samples import BASE_TIMESTEPS, CASES, highs_options, read_structure


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=CASES)
    parser.add_argument("scenarios", nargs="+")
    parser.add_argument("--timesteps", type=int, default=BASE_TIMESTEPS)
    parser.add_argument("--solver-log", type=Path, help="New file for HiGHS iteration logs")
    parser.add_argument(
        "--tight-primal", action="store_true", help="Set HiGHS primal tolerance to 1e-9"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new output path")
    options = highs_options(args.solver_log, args.output, tight_primal=args.tight_primal)
    root = Path.cwd()
    path = root / "data/case_study" / args.case
    if not path.is_dir():
        parser.error("Run this command from the trusted GMPA checkout")
    sys.path.insert(0, str(root))
    source = import_module("src.network")
    report = {
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "case": args.case,
        "timesteps": args.timesteps,
        "solver_logging": args.solver_log is not None,
        "primal_feasibility_tolerance": options.get("primal_feasibility_tolerance"),
        "python": platform.python_version(),
        "packages": {
            key: version(key) for key in ("scipy", "numpy", "pandas", "cvxpy", "highspy")
        },
        "scenarios": [],
    }
    series_start = perf_counter()
    structure = read_structure(path, args.timesteps)
    start = perf_counter()
    report["structure_s"] = start - series_start
    network = source.Network_STEVFNs()
    network.build(structure)
    report["build_s"] = perf_counter() - start
    setup_s = report["structure_s"] + report["build_s"]
    print(f"Built {len(structure)} assets in {report['build_s']:.3f}s", flush=True)
    for index, scenario in enumerate(args.scenarios):
        read_start = perf_counter()
        params = path / scenario
        if args.case == "sample_autarky" and scenario in ("1.5C", "3C") and not params.exists():
            params = path / "2C"
        tables = [
            pd.read_csv(params / f"{name}_Parameters.csv")
            for name in ("Location", "Asset", "System")
        ]
        network.scenario_name = scenario
        start = perf_counter()
        # The source loader prints and skips failed asset updates. Reject
        # them, even if a previous scenario supplied the missing parameter.
        with redirect_stdout(StringIO()) as messages:
            network.update(*tables)
        updated = perf_counter()
        if "failed to update" in messages.getvalue():
            raise ValueError(messages.getvalue())
        problem = network.problem
        problem.solve(solver=cp.HIGHS, presolve="off", **options)
        end = perf_counter()
        if problem.status != cp.OPTIMAL or not math.isfinite(problem.value):
            raise RuntimeError(f"{scenario} did not solve to optimality")
        record = {
            "scenario": scenario,
            "fresh": index == 0,
            "parameter_folder": params.name,
            "objective_BUSD": float(problem.value),
            "status": problem.status,
            "input_s": start - read_start,
            "update_s": updated - start,
            "solve_call_s": end - updated,
            "compilation_s": problem.compilation_time,
            "highs_s": problem.solver_stats.solve_time,
            "total_s": end - read_start + (setup_s if index == 0 else 0.0),
        }
        print(record, flush=True)
        report["scenarios"].append(record)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as f:
        f.write(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
