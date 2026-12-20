"""Exercise sample translation with small, independent model fixtures."""

import argparse
import gc
import json
import math
from importlib.metadata import PackageNotFoundError
from importlib.util import find_spec
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cvxpy as cp
import numpy as np
import pandas as pd
from adapter import Asset, Case, Endpoint, Expressions
from benchmark import TimedHighs, defer_collection, highs_packages, measure, reference_targets
from samples import (
    TABLES,
    case_folder,
    highs_options,
    input_manifest,
    read_structure,
    scenario_folder,
    span,
)

import stevfns as st


def fixture() -> Case:
    dispatch = cp.Variable(3, nonneg=True, name="power")
    capacity = cp.Variable(1, nonneg=True, name="stock")
    imports = cp.Variable(3, nonneg=True, name="power")
    budget = cp.Parameter(1, nonneg=True, value=np.array([7.0]))
    weights = cp.Parameter((1, 1), value=np.array([[4.0]]))
    cost = cp.sum(weights @ capacity) + cp.sum(cp.multiply(2.0, dispatch))
    peak = cp.max(cp.hstack([dispatch[:2], dispatch[2:]]))
    supply = Asset(
        "power plant",
        cost,
        [
            Endpoint("limit", 0, True, capacity[0] - peak),
            Endpoint("carbon", 0, False, cp.sum(dispatch)),
        ],
    )
    other = Asset("imports", 10 * cp.sum(imports))
    demand = Asset("load", cp.Constant(0), [Endpoint("carbon", 0, True, budget[0], True)])
    balances = {("limit", 0): True, ("carbon", 0): True}
    for t, load in enumerate([1, 3, 4]):
        supply.endpoints.append(Endpoint("EL", t, True, dispatch[t]))
        other.endpoints.append(Endpoint("EL", t, True, imports[t]))
        demand.endpoints.append(Endpoint("EL", t, False, cp.Constant(load)))
        balances["EL", t] = False

    def select(name):
        budget.value = np.array([float(name)])

    return Case([supply, other, demand], balances, select)


def check_sampling(folder: Path) -> None:
    csv = folder / "Network_Structure.csv"
    original = (
        "Asset_Class,Start_Time,End_Time,Period,Transport_Time\n"
        "EL_Demand,0,600,1,0\n"
        "H2_Transport,0,600,96,108\n"
    )
    csv.write_text(original)
    expected = pd.read_csv(csv)
    for steps in (600, 1200, 2400):
        actual = read_structure(folder, steps)
        pd.testing.assert_frame_equal(actual, expected.assign(End_Time=steps))
        assert csv.read_text() == original
    for steps in (0, -600, 599, 601, 900):
        with np.testing.assert_raises(ValueError):
            read_structure(folder, steps)
    for change in ("0,1200", "1,600"):
        csv.write_text(original.replace("0,600", change, 1))
        with np.testing.assert_raises(ValueError):
            read_structure(folder, 2400)
        native = read_structure(folder, None)
        pd.testing.assert_frame_equal(native, pd.read_csv(csv))
        assert span(native) == (1200 if change == "0,1200" else 600)

    path = folder / "reference.json"
    args = argparse.Namespace(
        case="sample_collab_4", reference=path, horizon=600, scenarios=["2C"]
    )
    ref = {
        "case": args.case,
        "commit": "source",
        "scenarios": [{"scenario": "2C", "status": "optimal", "objective_BUSD": 42.0}],
    }
    path.write_text(json.dumps(ref))
    assert reference_targets(args, "source") == {"2C": 42.0}
    args.horizon = 2400
    with np.testing.assert_raises(ValueError):
        reference_targets(args, "source")
    path.write_text(json.dumps({**ref, "timesteps": 2400}))
    assert reference_targets(args, "source") == {"2C": 42.0}
    with np.testing.assert_raises(ValueError):
        reference_targets(args, "different")
    args.case = "sample_collab_2"
    with np.testing.assert_raises(ValueError):
        reference_targets(args, "source")


def check_custom_case(root: Path) -> None:
    case = root / "data/case_study/supply plan"
    params = case / "low demand"
    params.mkdir(parents=True)
    with np.testing.assert_raises(ValueError):
        case_folder(root, case.name)
    (case / "Network_Structure.csv").write_text("Start_Time,End_Time\n0,600\n")
    assert case_folder(root, case.name) == case
    with np.testing.assert_raises(ValueError):
        scenario_folder(case, params.name)
    for name in TABLES:
        (params / name).write_text(name)
    assert scenario_folder(case, params.name) == params
    for unsafe in ("", "..", ".", "../supply plan", str(case), "a/b", "a\\b"):
        with np.testing.assert_raises(ValueError):
            case_folder(root, unsafe)
        with np.testing.assert_raises(ValueError):
            scenario_folder(case, unsafe)

    ref = root / "custom.json"
    args = argparse.Namespace(
        case=case.name, reference=ref, horizon=600, scenarios=[params.name]
    )
    manifest = input_manifest(case, args.scenarios)
    ref.write_text(
        json.dumps(
            {
                "commit": "abc",
                "case": case.name,
                "timesteps": 600,
                "case_files": manifest,
                "scenarios": [
                    {"scenario": params.name, "status": "optimal", "objective_BUSD": 1.0}
                ],
            }
        )
    )
    assert reference_targets(args, "abc", manifest) == {params.name: 1.0}
    (params / TABLES[0]).write_text("different")
    with np.testing.assert_raises(ValueError):
        reference_targets(args, "abc", input_manifest(case, args.scenarios))


def check_logging(folder: Path) -> None:
    path = folder / "logs/highs.log"
    output = folder / "report.json"
    assert highs_options(None, output) == {}
    tight = highs_options(None, output, tight_primal=True)
    assert tight == {"primal_feasibility_tolerance": 1e-9}
    dual = highs_options(None, output, tight_dual=True)
    assert dual == {"dual_feasibility_tolerance": 1e-9}
    with np.testing.assert_raises(ValueError):
        highs_options(output, output)
    options = highs_options(path, output, tight_primal=True, tight_dual=True)
    assert options.items() >= (tight | dual).items()
    if find_spec("highspy"):
        network, _ = fixture().network()
        result = network.optimize(backend=TimedHighs(**options))
        assert math.isclose(result.objective, 36, abs_tol=1e-6)
        assert "Optimal" in path.read_text()
    else:
        path.touch()
    with np.testing.assert_raises(ValueError):
        highs_options(path, output)


def check_series() -> None:
    def load(repository, case, scenario, *, timesteps):
        assert timesteps == 1200
        sample = fixture()
        sample.select(scenario)
        return sample

    backends = ["scipy"]
    if find_spec("highspy"):
        backends.extend(["highs", "screened"])
    for fresh, backend in product((True, False), backends):
        args = argparse.Namespace(
            case="sample_autarky",
            repository=Path(),
            timesteps=1200,
            scenarios=["7", "4"],
            backend=backend,
            factorization="superlu",
            presolve="off",
            solver="choose",
            options={},
            fresh=fresh,
        )
        with patch("benchmark.load_case", side_effect=load) as loader:
            rows = measure(args, {"7": 36.0, "4": 54.0})
        assert loader.call_count == 1 + int(fresh)
        assert [row["fresh"] for row in rows] == [True, fresh]
        if backend != "scipy":
            assert all(0 <= row["highs_s"] <= row["optimize_s"] for row in rows)
        if backend == "screened":
            assert [row["screening"]["method"] for row in rows] == [
                "direct",
                "direct" if fresh else "updated",
            ]


def check_collection() -> None:
    enabled = gc.isenabled()
    with defer_collection(False):
        assert gc.isenabled() == enabled
    with np.testing.assert_raises(RuntimeError), defer_collection(True):
        assert not gc.isenabled()
        with defer_collection(True):
            assert not gc.isenabled()
        assert not gc.isenabled()
        raise RuntimeError("Failed series")
    assert gc.isenabled() == enabled


def check_export(folder: Path) -> None:
    args = argparse.Namespace(
        case="test",
        repository=folder,
        timesteps=600,
        scenarios=["7", "4"],
        backend="scipy",
        options={},
        fresh=False,
    )
    output = folder / "tables"
    with patch("benchmark.load_case", return_value=fixture()):
        rows = measure(args, {"7": 36.0, "4": 54.0}, output)
    for i, row in enumerate(rows, 1):
        path = output / str(i)
        assert row["tables"] == str(path)
        assert row["export_s"] >= 0
        for table in ("states", "flows", "balances", "costs"):
            frame = pd.read_csv(path / f"{table}.csv", dtype={"scenario": str})
            assert set(frame.scenario) == {row["scenario"]}
        costs = pd.read_csv(path / "costs.csv")
        assert math.isclose(costs.weighted_cost.sum(), row["objective"])
        assert pd.read_csv(path / "balances.csv").dual.notna().all()
    with (
        patch("benchmark.load_case", return_value=fixture()),
        np.testing.assert_raises(RuntimeError),
    ):
        measure(args, {"7": 0}, folder / "rejected")
    assert not (folder / "rejected").exists()


def check_distributions() -> None:
    installed = {"tz-highspy": "1", "tz-highspy-extras": "1"}

    def lookup(name: str) -> str:
        if name not in installed:
            raise PackageNotFoundError(name)
        return installed[name]

    with patch("benchmark.version", side_effect=lookup):
        assert highs_packages() == installed
        installed["highspy"] = "1"
        with np.testing.assert_raises(RuntimeError):
            highs_packages()
        del installed["tz-highspy"]
        with np.testing.assert_raises(RuntimeError):
            highs_packages()


def run() -> None:
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    with TemporaryDirectory() as folder:
        check_sampling(Path(folder))
        check_custom_case(Path(folder))
        check_logging(Path(folder))
        check_export(Path(folder))
    check_distributions()
    check_collection()
    check_series()
    backends = [st.SciPyBackend(), st.CVXPYBackend()]
    if find_spec("highspy"):
        backends.extend([TimedHighs(), st.ScreenedHighsBackend(min_columns=0)])
        if find_spec("pydiso"):
            backends.append(st.ScreenedHighsBackend(min_columns=0, factorization="pardiso"))
    for backend in backends:
        case = fixture()
        network, decisions = case.network()
        first = network.optimize(backend=backend)
        if isinstance(backend, st.ScreenedHighsBackend):
            assert backend.last_run.method == "screened"
            assert backend.last_run.certificate.valid
        assert math.isclose(first.objective, 36, abs_tol=1e-6)
        assert max(case.audit(first, decisions)) < 1e-6
        assert first.balances.xs("EL", level="resource").index.tolist() == [
            ("base", t) for t in range(3)
        ]
        case.select("4")
        second = network.optimize(backend=backend)
        assert math.isclose(second.objective, 54, abs_tol=1e-6)
        assert math.isclose(first.objective, 36, abs_tol=1e-6)
        assert max(case.audit(second, decisions)) < 1e-6
        with np.testing.assert_raises(ValueError):
            case.audit(first, decisions)
    # A free peak is valid only as a subtracted supply at a curtailing node.
    x = cp.Variable(2, nonneg=True)
    with np.testing.assert_raises(st.UnsupportedModelError):
        Expressions("x", {}).flow(1 - cp.max(x), surplus=False)
    with np.testing.assert_raises(st.UnsupportedModelError):
        Expressions("x", {}).flow(cp.max(x), surplus=True)
    with np.testing.assert_raises(st.UnsupportedModelError):
        Expressions("x", {}).convert(cp.Variable(2, integer=True))
    with np.testing.assert_raises(ValueError):
        Expressions("x", {}).convert(cp.Parameter(1))
    print("GMPA sampling, references, translation, peak limits and budget updates passed.")


if __name__ == "__main__":
    run()
