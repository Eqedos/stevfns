"""Time the GMPA sample models on the local STEVFNs solver."""

from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import subprocess
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from dataclasses import asdict
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from statistics import median
from time import perf_counter

from adapter import load_case, source_network
from samples import (
    BASE_TIMESTEPS,
    case_folder,
    highs_options,
    input_manifest,
    read_structure,
    span,
)
from stream import TableIndex, assemble_case
from stream_tables import export_streamed

import stevfns as st


@contextmanager
def defer_collection(enabled: bool) -> Iterator[None]:
    """Avoid scanning the growing asset graph in the single-process benchmark."""
    restore = enabled and gc.isenabled()
    if restore:
        gc.disable()
    try:
        yield
    finally:
        if restore:
            gc.enable()


def revision(path: Path) -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=path, text=True).strip()


class TimedHighs(st.HighsBackend):
    """Measure HiGHS time separately from compilation and result checks."""

    def solve(self, model: st.Model) -> st.Solution:
        # The native clock is cumulative when an update keeps the same LP.
        prior = self._session
        elapsed = prior.h.getRunTime() if prior is not None else 0.0
        solution = super().solve(model)
        session = self._session
        self.highs_s = session.h.getRunTime() if session is not None else 0.0
        if session is prior:
            self.highs_s -= elapsed
        return solution


def highs_packages() -> dict[str, str]:
    """Identify the distribution that supplies the native highspy module."""
    packages = {}
    for name in ("highspy", "tz-highspy", "highspy-extras", "tz-highspy-extras"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            continue
    providers = packages.keys() & {"highspy", "tz-highspy"}
    if len(providers) != 1 or any(
        name.removesuffix("-extras") not in providers for name in packages
    ):
        raise RuntimeError("Use an isolated environment with one HiGHS distribution")
    return packages


def reference_targets(
    args: argparse.Namespace, source: str, manifest: dict[str, str] | None = None
) -> dict[str, float]:
    if not args.reference:
        return {}
    ref = json.loads(args.reference.read_text(encoding="utf-8"))
    if ref["commit"] != source or ref["case"] != args.case:
        raise ValueError("Reference revision or case does not match")
    # Earlier reports used only the 600-step sample.
    if ref.get("timesteps", BASE_TIMESTEPS) != args.horizon:
        raise ValueError("Reference timesteps do not match")
    if "case_files" in ref and (
        not manifest or not manifest.items() <= ref["case_files"].items()
    ):
        raise ValueError("Reference case files do not match")
    targets = {
        s["scenario"]: s["objective_BUSD"] for s in ref["scenarios"] if s["status"] == "optimal"
    }
    if set(args.scenarios) - targets.keys():
        raise ValueError("Reference must have an optimum for each requested scenario")
    return targets


def export_tables(result: st.Result, scenario: str, path: Path) -> None:
    """Write checked decisions and original row prices using the GMPA scenario name."""
    path.mkdir(parents=True)
    for table in ("states", "flows", "balances", "costs"):
        frame = getattr(result, table)
        labelled = frame.rename(index={"base": scenario}, level="scenario")
        labelled.to_csv(path / f"{table}.csv", mode="x")


def measure(
    args: argparse.Namespace, targets: dict[str, float], export: Path | None = None
) -> list[dict[str, object]]:
    records = []
    case = network = decisions = None
    for scenario in args.scenarios:
        fresh = case is None or args.fresh
        start = perf_counter()
        if fresh:
            backend: st.Backend
            if args.backend == "screened":
                backend = st.ScreenedHighsBackend(
                    log_file=args.options.get("log_file"), factorization=args.factorization
                )
            elif args.backend == "highs":
                backend = TimedHighs(presolve=args.presolve, solver=args.solver, **args.options)
            else:
                backend = st.SciPyBackend()
            case = load_case(
                args.repository,
                args.case,
                scenario,
                timesteps=args.timesteps,
                reusable=not args.fresh and len(args.scenarios) > 1,
            )
            read = perf_counter()
            if args.stream:
                tables = TableIndex() if export is not None else None
                assembly = assemble_case(case, tables=tables)
            else:
                network, decisions = case.network()
        else:
            case.select(scenario)
            read = perf_counter()
        placed = perf_counter()
        if args.stream:
            x, plan, objective, max_violation = assembly.solve(backend)
            solver = plan.solver
            if tables is None:
                del plan
            end = perf_counter()
            violation, difference = assembly.audit(case, x, objective)
            audited = perf_counter()
            rows, columns = assembly.lp.matrix.shape
            source_columns = sum(len(indices) for _, indices in assembly.decisions)
        else:
            result = network.optimize(backend=backend)
            objective = result.objective
            end = perf_counter()
            violation, difference = case.audit(result, decisions)
            audited = perf_counter()
            solver, max_violation = result.solution.solver, result.max_violation
            rows, columns = len(result.model.rows), len(result.model.variables)
            source_columns = sum(len(item.states) for item in decisions)
        if scenario in targets:
            delta = abs(objective - targets[scenario])
            if not delta < 1e-6:
                raise RuntimeError(
                    f"{scenario} differs from the independent GMPA solve by {delta:.6g} "
                    f"(local {objective:.12g}, reference {targets[scenario]:.12g}, "
                    "required difference < 1e-6). Check the inputs and solver tolerances."
                )
        data = {
            "scenario": scenario,
            "fresh": fresh,
            "objective": objective,
            "solver": solver,
            "reference": targets.get(scenario),
            "max_violation": max_violation,
            "source_violation": violation,
            "source_objective_difference": difference,
            "assets": len(case.assets),
            "source_rows": len(case.balances),
            "source_columns": source_columns,
            "columns": columns,
            "rows": rows,
            "input_s": read - start,
            "translate_s": placed - read,
            "optimize_s": end - placed,
            "highs_s": backend.highs_s if isinstance(backend, TimedHighs) else None,
            "total_s": end - start,
            "audit_s": audited - end,
        }
        if isinstance(backend, st.ScreenedHighsBackend) and backend.last_run is not None:
            data["screening"] = asdict(backend.last_run)
            data["highs_s"] = backend.last_run.highs_s
        if export is not None:
            path = export / str(len(records) + 1)
            started = perf_counter()
            if args.stream:
                export_streamed(case, tables, plan, objective, scenario, path)
                del plan, tables
            else:
                export_tables(result, scenario, path)
            data["export_s"] = perf_counter() - started
            data["tables"] = str(path)
        records.append(data)
        print(
            f"{scenario:4s} {objective:.9f}    {data['total_s']:.4f}s total"
            f"    {data['optimize_s']:.4f}s optimize    {violation:.2g} source violation",
            flush=True,
        )
        if args.stream:
            del assembly, x
        else:
            del result
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repository", type=Path, help="Trusted checkout of stevfns-gmpa")
    parser.add_argument("case", help="Folder under data/case_study")
    parser.add_argument("scenarios", nargs="+")
    parser.add_argument("--timesteps", type=int, help="Resample a 600-step case")
    parser.add_argument("--backend", choices=("scipy", "highs", "screened"), default="scipy")
    parser.add_argument(
        "--factorization",
        choices=("superlu", "pardiso"),
        help="Sparse CPU factorization for --backend screened (default superlu)",
    )
    parser.add_argument("--presolve", choices=("choose", "off", "on"), default="choose")
    parser.add_argument("--solver-log", type=Path, help="New file for HiGHS iteration logs")
    parser.add_argument(
        "--tight-primal", action="store_true", help="Set HiGHS primal tolerance to 1e-9"
    )
    parser.add_argument(
        "--tight-dual", action="store_true", help="Set HiGHS dual tolerance to 1e-9"
    )
    parser.add_argument(
        "--solver", choices=("choose", "simplex", "ipm", "hipo"), default="choose"
    )
    parser.add_argument("--fresh", action="store_true", help="Rebuild for every scenario")
    parser.add_argument(
        "--stream",
        action="store_true",
        help="Assemble affine assets one at a time for fresh screened solves",
    )
    parser.add_argument(
        "--defer-gc", action="store_true", help="Defer cyclic collection until each series ends"
    )
    parser.add_argument("--repeat", type=int, default=3, help="Independent series from scratch")
    parser.add_argument("--reference", type=Path, help="JSON from reference.py")
    parser.add_argument(
        "--export",
        type=Path,
        help="New directory for audited state, flow, balance and cost CSVs",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("Expected at least one run")
    if args.stream and args.backend != "screened":
        parser.error("--stream requires --backend screened")
    if args.stream and len(args.scenarios) > 1 and not args.fresh:
        parser.error("Use --fresh with --stream for multiple scenarios")
    if args.backend != "highs" and (args.presolve != "choose" or args.solver != "choose"):
        parser.error("Specifying a native algorithm or presolve requires --backend highs")
    if args.backend != "screened" and args.factorization is not None:
        parser.error("--factorization requires --backend screened")
    if args.backend == "scipy" and (args.solver_log or args.tight_primal or args.tight_dual):
        parser.error("Native solver options require --backend highs or screened")
    if args.backend == "screened":
        args.tight_primal = args.tight_dual = True
        args.factorization = args.factorization or "superlu"
    if args.output.exists():
        parser.error("Use a new report file")
    if args.export is not None:
        destination = args.export.resolve()
        files = [args.output] + ([args.solver_log] if args.solver_log else [])
        if destination.exists() or any(
            destination == f.resolve()
            or destination in f.resolve().parents
            or f.resolve() in destination.parents
            for f in files
        ):
            parser.error("Use a new export directory separate from the report and solver log")
    source = revision(args.repository)
    try:
        args.options = highs_options(
            args.solver_log,
            args.output,
            tight_primal=args.tight_primal,
            tight_dual=args.tight_dual,
        )
        folder = case_folder(args.repository, args.case)
        manifest = input_manifest(folder, args.scenarios)
        args.horizon = span(read_structure(folder, args.timesteps))
        targets = reference_targets(args, source, manifest)
    except ValueError as exc:
        parser.error(str(exc))

    source_network(args.repository)  # Exclude imports on both sides of the comparison.
    packages = {key: version(key) for key in ("scipy", "numpy", "pandas", "cvxpy")}
    if args.backend in ("highs", "screened"):
        packages.update(highs_packages())
    if args.backend == "screened":
        # PyMetis is optional on platforms with native sparse ordering.
        with suppress(PackageNotFoundError):
            packages["pymetis"] = version("pymetis")
    if args.factorization == "pardiso":
        try:
            packages.update({key: version(key) for key in ("mkl", "pydiso")})
        except PackageNotFoundError:
            parser.error(
                "PARDISO requires --extra pardiso on x86-64 Linux or Windows, Python 3.12+"
            )
    report = {
        "revision": revision(Path(__file__).parent),
        "source_revision": source,
        "python": platform.python_version(),
        "packages": packages,
        "case": args.case,
        "timesteps": args.horizon,
        "case_files": manifest,
        "backend": args.backend,
        "factorization": args.factorization,
        "thread_environment": {
            key: os.environ[key]
            for key in (
                "MKL_NUM_THREADS",
                "OMP_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "MKL_DYNAMIC",
                "KMP_BLOCKTIME",
            )
            if key in os.environ
        },
        "presolve": args.presolve if args.backend == "highs" else None,
        "highs_solver": args.solver if args.backend == "highs" else None,
        "solver_logging": args.solver_log is not None,
        "primal_feasibility_tolerance": args.options.get("primal_feasibility_tolerance"),
        "dual_feasibility_tolerance": args.options.get("dual_feasibility_tolerance"),
        "fresh": args.fresh,
        "stream": args.stream,
        "defer_gc": args.defer_gc,
        "runs": [],
        "series_wall_s": [],
    }
    if args.export is not None:
        args.export.mkdir(parents=True)
    for series in range(1, args.repeat + 1):
        gc.collect()
        start = perf_counter()
        with defer_collection(args.defer_gc):
            export = args.export / str(series) if args.export is not None else None
            report["runs"].append(measure(args, targets, export))
        if args.defer_gc:
            gc.collect()
        report["series_wall_s"].append(perf_counter() - start)
    total = median(sum(v["total_s"] for v in run) for run in report["runs"])
    report["median_total_s"] = total
    print(f"Series median {total:.4f}s including setup, excluding imports and source replay")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as f:
        f.write(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
