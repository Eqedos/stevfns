"""Run the unmodified GMPA formulation with the repository CLI's HiGHS options.

This script can run in the separate GMPA checkout's locked environment.
"""

import argparse
import json
import math
import subprocess
import sys
from contextlib import redirect_stdout
from importlib import import_module
from io import StringIO
from pathlib import Path
from time import perf_counter

import cvxpy as cp
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=("sample_autarky", "sample_collab"))
    parser.add_argument("scenarios", nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new output path")
    root = Path.cwd()
    path = root / "data/case_study" / args.case
    if not path.is_dir():
        parser.error("Run this command from the trusted GMPA checkout")
    sys.path.insert(0, str(root))
    source = import_module("src.network")
    report = {
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "case": args.case,
        "scenarios": [],
    }
    structure = pd.read_csv(path / "Network_Structure.csv")
    start = perf_counter()
    network = source.Network_STEVFNs()
    network.build(structure)
    report["build_s"] = perf_counter() - start
    for scenario in args.scenarios:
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
        problem.solve(solver=cp.HIGHS, presolve="off")
        end = perf_counter()
        if problem.status != cp.OPTIMAL or not math.isfinite(problem.value):
            raise RuntimeError(f"{scenario} did not solve to optimality")
        record = {
            "scenario": scenario,
            "parameter_folder": params.name,
            "objective_BUSD": float(problem.value),
            "status": problem.status,
            "update_s": updated - start,
            "solve_call_s": end - updated,
            "compilation_s": problem.compilation_time,
            "highs_s": problem.solver_stats.solve_time,
        }
        print(record, flush=True)
        report["scenarios"].append(record)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as f:
        f.write(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
