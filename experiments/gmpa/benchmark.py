"""Time the GMPA sample models on the local STEVFNs solver."""

from __future__ import annotations

import argparse
import gc
import json
import platform
import subprocess
from importlib.metadata import version
from pathlib import Path
from statistics import median
from time import perf_counter

from adapter import load_case

import stevfns as st


def revision(path):
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=path, text=True).strip()


def measure(args, targets):
    backend = st.HighsBackend() if args.backend == "highs" else st.SciPyBackend()
    records = []
    case = network = decisions = None
    for scenario in args.scenarios:
        start = perf_counter()
        if case is None or args.fresh:
            case = load_case(args.repository, args.case, scenario)
            read = perf_counter()
            network, decisions = case.network()
        else:
            case.select(scenario)
            read = perf_counter()
        placed = perf_counter()
        result = network.optimize(backend=backend)
        objective = result.objective
        end = perf_counter()
        violation, difference = case.audit(result, decisions)
        audited = perf_counter()
        if scenario in targets and not abs(objective - targets[scenario]) < 1e-6:
            raise RuntimeError(f"{scenario} differs from the independent GMPA solve")
        model = result.model
        data = {
            "scenario": scenario,
            "objective": objective,
            "solver": result.solution.solver,
            "reference": targets.get(scenario),
            "max_violation": result.max_violation,
            "source_violation": violation,
            "source_objective_difference": difference,
            "assets": len(case.assets),
            "source_rows": len(case.balances),
            "source_columns": sum(len(item.states) for item in decisions),
            "columns": len(model.variables),
            "rows": len(model.rows),
            "input_s": read - start,
            "translate_s": placed - read,
            "optimize_s": end - placed,
            "total_s": end - start,
            "audit_s": audited - end,
        }
        records.append(data)
        print(
            f"{scenario:4s} {objective:.9f}    {data['total_s']:.4f}s total"
            f"    {data['optimize_s']:.4f}s optimize    {violation:.2g} source violation",
            flush=True,
        )
        del result, model
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repository", type=Path, help="Trusted checkout of stevfns-gmpa")
    parser.add_argument("case", choices=("sample_autarky", "sample_collab"))
    parser.add_argument("scenarios", nargs="+")
    parser.add_argument("--backend", choices=("scipy", "highs"), default="scipy")
    parser.add_argument("--fresh", action="store_true", help="Rebuild for every scenario")
    parser.add_argument("--repeat", type=int, default=3, help="Independent series from scratch")
    parser.add_argument("--reference", type=Path, help="JSON from reference.py")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("Expected at least one run")
    if args.output.exists():
        parser.error("Use a new report file")
    source = revision(args.repository)
    targets = {}
    if args.reference:
        ref = json.loads(args.reference.read_text(encoding="utf-8"))
        if ref["commit"] != source or ref["case"] != args.case:
            parser.error("Reference revision or case does not match")
        targets = {
            s["scenario"]: s["objective_BUSD"]
            for s in ref["scenarios"]
            if s["status"] == "optimal"
        }
        if set(args.scenarios) - targets.keys():
            parser.error("Reference must have an optimum for each requested scenario")

    report = {
        "revision": revision(Path(__file__).parent),
        "source_revision": source,
        "python": platform.python_version(),
        "packages": {key: version(key) for key in ("scipy", "numpy", "pandas", "cvxpy")},
        "case": args.case,
        "backend": args.backend,
        "fresh": args.fresh,
        "runs": [],
    }
    for _ in range(args.repeat):
        gc.collect()
        report["runs"].append(measure(args, targets))
    total = median(sum(v["total_s"] for v in run) for run in report["runs"])
    report["median_total_s"] = total
    print(f"Series median {total:.4f}s including setup, excluding imports and source replay")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as f:
        f.write(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
