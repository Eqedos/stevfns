"""Exercise sample translation with small, independent model fixtures."""

import argparse
import gc
import json
import math
from dataclasses import replace
from importlib.metadata import PackageNotFoundError
from importlib.util import find_spec
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import cvxpy as cp
import numpy as np
import pandas as pd
from adapter import Asset, Case, Endpoint, Expressions, load_case
from benchmark import (
    TimedHighs,
    defer_collection,
    export_tables,
    highs_packages,
    measure,
    reference_targets,
)
from samples import (
    TABLES,
    case_folder,
    highs_options,
    input_manifest,
    read_structure,
    scenario_folder,
    span,
)
from stream import TableIndex, assemble_case
from stream_tables import export_streamed

import stevfns as st
from stevfns.backends._linear import assemble


def compare_assembly(case: Case) -> None:
    """Require exactly the same row and column order on the two affine paths."""
    network, decisions = case.network()
    model = network.compile()
    expected = assemble(model)
    labels = TableIndex()
    streamed = assemble_case(case, tables=labels)
    with np.testing.assert_raises_regex(ValueError, "new table index"):
        assemble_case(case, tables=labels)
    for d, (source, indices) in zip(decisions, streamed.decisions, strict=True):
        assert source is d.source
        np.testing.assert_array_equal(
            indices, [model.columns["base", d.process, 0, state.name] for state in d.states]
        )
    lp = streamed.lp
    assert lp.matrix.shape == expected.matrix.shape
    for field in ("data", "indices", "indptr"):
        np.testing.assert_array_equal(
            getattr(lp.matrix, field), getattr(expected.matrix, field)
        )
    for field in ("rhs", "cost", "bounds", "equalities", "inequalities"):
        np.testing.assert_array_equal(getattr(lp, field), getattr(expected, field))
    assert streamed.constant == model.objective(np.zeros(len(lp.cost)))
    if find_spec("highspy"):
        backend = st.ScreenedHighsBackend(min_columns=0)
        values, solution, objective, error = streamed.solve(backend)
        assert error <= 1e-6
        assert max(streamed.audit(case, values, objective)) < 1e-6
        result = network.optimize(backend=st.HighsBackend())
        assert math.isclose(objective, result.objective, rel_tol=0, abs_tol=1e-6)
        # Use the same checked plan for both renderers. Equal-cost
        # optima need not choose the same dispatch or shadow prices.
        with TemporaryDirectory() as tmp:
            plain, fast = Path(tmp) / "regular", Path(tmp) / "streamed"
            export_tables(st.Result(model, solution, error), "trial", plain)
            export_streamed(case, labels, solution, objective, "trial", fast)
            for table in ("states", "flows", "balances", "costs"):
                pd.testing.assert_frame_equal(
                    pd.read_csv(fast / f"{table}.csv"),
                    pd.read_csv(plain / f"{table}.csv"),
                    check_dtype=False,
                    atol=1e-12,
                    rtol=1e-12,
                )


def check_streamed_cases() -> None:
    case = fixture()
    case.assets[0].cost += 17
    compare_assembly(case)
    case.select("4")
    compare_assembly(case)
    fixed = Case(
        [
            Asset("supply", 1, [Endpoint("fixed", 3, True, 1)]),
            Asset("demand", 0, [Endpoint("fixed", 3, False, 1)]),
        ],
        {("fixed", 3): False},
        lambda _: None,
    )
    compare_assembly(fixed)
    # Unused components precede limits and flows in the scalar compiler.
    # Inputs precede outputs even when assets enumerate their supplies first.
    bids = cp.Variable(4, bounds=[np.array([1, 2, 0, 4]), np.array([3, 2, 8, 5])])
    extra = cp.Variable(nonneg=True)
    amount = cp.Parameter(value=2.0)
    shifted = Case(
        [
            Asset(
                "storage",
                cp.maximum(cp.Constant(3.0), amount) * bids[0],
                [
                    Endpoint("x", 8, True, bids[2]),
                    Endpoint("x", -2, False, extra),
                    Endpoint("x", -2, True, extra),
                    Endpoint("x", -2, True, bids[0]),
                ],
            ),
            Asset("orders", 0, [Endpoint("x", -2, False, 2), Endpoint("x", 8, False, 5)]),
        ],
        {("x", -2): False, ("x", 8): False},
        lambda _: None,
    )
    compare_assembly(shifted)
    amount.value = 6.0
    compare_assembly(shifted)
    # Repeated indices must still refer to the same variable, with the
    # complete domain of the vector even when some entries are unused.
    factors = cp.Parameter(4, value=np.array([1.0, 2.0, 3.0, 4.0]))
    hours = bids[2]
    shifted.assets[0].cost = hours * factors[2] + factors[0] * hours + cp.sum(bids[1:3])
    compare_assembly(shifted)
    factors.value = np.array([6.0, 5.0, 4.0, 3.0])
    compare_assembly(shifted)
    shifted.assets[0].cost = bids[0] * extra
    with np.testing.assert_raises(st.UnsupportedModelError):
        assemble_case(shifted)
    fixed = Case(
        [
            Asset("supply", 3, [Endpoint("x", -7, True, 5.0)]),
            Asset("load", 2, [Endpoint("x", -7, False, 5.0)]),
        ],
        {("x", -7): False},
        lambda _: None,
    )
    compare_assembly(fixed)
    fixed.assets[1].endpoints[0].expr = 6
    with np.testing.assert_raises_regex(st.OptimizationError, "infeasible"):
        assemble_case(fixed)
    x = cp.Variable(nonneg=True)
    shared = Case([Asset("one", x), Asset("two", x)], {}, lambda _: None)
    with np.testing.assert_raises_regex(st.UnsupportedModelError, "Cross-asset"):
        assemble_case(shared)
    with np.testing.assert_raises(st.UnsupportedModelError):
        assemble_case(Case([Asset("binary", cp.Variable(boolean=True))], {}, lambda _: None))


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


def check_decision_domains() -> None:
    """Match signed scalar decisions and different bounds per vector component."""
    bids = cp.Variable(3, bounds=[np.array([-2, 2, 1]), np.array([5, 2, 4])], name="bid")
    trade = cp.Variable(bounds=[-4, -1], name="trade")
    returns = cp.Variable(nonpos=True, name="trade")
    signed = cp.Variable(name="exchange")
    demand = cp.Parameter(value=7.0)
    supply = cp.sum(bids) + trade + returns
    cost = bids @ np.array([1.0, 0.5, 7.0]) + signed / 2
    cost -= np.array([2.0, 1.0]) @ cp.hstack([trade, returns])
    reference = cp.Problem(cp.Minimize(cost), [supply == demand, signed == -3])
    source = Asset(
        "market", cost, [Endpoint("goods", 0, True, supply), Endpoint("net", 1, True, signed)]
    )
    order = Asset(
        "order",
        cp.Constant(0),
        [Endpoint("goods", 0, False, demand, True), Endpoint("net", 1, False, -3)],
    )

    def select(name):
        demand.value = float(name)

    case = Case([source, order], {("goods", 0): False, ("net", 1): False}, select)
    compare_assembly(case)
    backends = [st.SciPyBackend(), st.CVXPYBackend()]
    if find_spec("highspy"):
        backends.extend([TimedHighs(), st.ScreenedHighsBackend(min_columns=0)])
    for backend in backends:
        network, decisions = case.network()
        for quantity in ("7", "9"):
            case.select(quantity)
            objective = reference.solve(solver=cp.SCIPY)
            assert reference.status == cp.OPTIMAL
            expected = [d.source.value.copy() for d in decisions]
            result = network.optimize(backend=backend)
            assert math.isclose(result.objective, objective, rel_tol=0, abs_tol=1e-6)
            assert max(case.audit(result, decisions)) < 1e-6
            for d, value in zip(decisions, expected, strict=True):
                assert d.source.value.shape == d.source.shape
                np.testing.assert_allclose(d.source.value, value, atol=1e-6)

    # The balance still adds up and replaying the cost gives the same result
    # as evaluating the local rules. Only the fixed second bid is violated.
    values = list(result.solution.values)
    for state, delta in (("bid[0]", -0.5), ("bid[1]", 0.5)):
        values[result.model.columns["base", "market", 0, state]] += delta
    bad = replace(result, solution=replace(result.solution, values=tuple(values)))
    with np.testing.assert_raises_regex(ValueError, "Source violation"):
        case.audit(bad, decisions)
    for var in (cp.Variable(boolean=True), cp.Variable(complex=True), cp.Variable((2, 2))):
        with np.testing.assert_raises(st.UnsupportedModelError):
            Expressions("unsupported", {}).convert(var)
    with np.testing.assert_raises(st.UnsupportedModelError):
        Expressions("nonlinear", {}).convert(cp.Variable(2) @ cp.Variable(2))
    with np.testing.assert_raises(ValueError):
        Expressions("undefined", {}).convert(trade / 0)


def check_piecewise_costs() -> None:
    delivery = cp.Variable(3, nonneg=True)
    quantities = np.array([1.0, 3.0, 5.0])
    rates = cp.maximum(2 * delivery, 3 * delivery - 3, 5 * delivery - 12)
    cost = cp.sum(rates + 0.5 * cp.abs(delivery - 2))
    reference = cp.Problem(cp.Minimize(cost), [delivery == quantities])
    objective = reference.solve(solver=cp.SCIPY)
    assert reference.status == cp.OPTIMAL
    goods = [Endpoint("goods", t, True, delivery[t]) for t in range(3)]
    orders = [Endpoint("goods", t, False, q) for t, q in enumerate(quantities)]
    case = Case(
        [Asset("supplier", cost, goods), Asset("orders", cp.Constant(0), orders)],
        {("goods", t): False for t in range(3)},
        lambda name: None,
    )
    network, decisions = case.network()
    backends = [st.CVXPYBackend()]
    if find_spec("highspy"):
        backends.append(st.ScreenedHighsBackend(min_columns=0))
    for backend in backends:
        result = network.optimize(backend=backend)
        assert math.isclose(result.objective, objective, rel_tol=0, abs_tol=1e-6)
        assert max(case.audit(result, decisions)) < 1e-6

    if find_spec("highspy"):
        # Exact equality balances may never substitute a loose epigraph.
        goods[0].expr = cp.abs(delivery[0] - 1)
        network, _ = case.network()
        with np.testing.assert_raises(st.UnsupportedModelError):
            network.optimize(backend=st.ScreenedHighsBackend())


def check_disabled_square_cost() -> None:
    flow = cp.Variable(3, nonneg=True)
    reserve = cp.Variable(2, bounds=[-4, -1])
    rate = cp.Parameter(nonneg=True, value=0.0)
    charge = rate * cp.sum(cp.power(flow, 2))
    cost = 2 * cp.max(flow) + 3 * cp.sum(flow) + charge + cp.sum(cp.square(reserve)) * 0
    demand = [1.0, 3.0, 2.0]
    case = Case(
        [
            Asset("heater", cost, [Endpoint("heat", i, True, flow[i]) for i in range(3)]),
            Asset("load", 0, [Endpoint("heat", i, False, v) for i, v in enumerate(demand)]),
        ],
        {("heat", i): False for i in range(3)},
        lambda name: None,
    )
    network, decisions = case.network()
    assert len(decisions) == 2
    compare_assembly(case)
    for backend in [st.SciPyBackend(), st.CVXPYBackend()]:
        result = network.optimize(backend=backend)
        assert math.isclose(result.objective, 24.0, rel_tol=0, abs_tol=1e-6)
        assert max(case.audit(result, decisions)) < 1e-6
        assert reserve.value.shape == (2,)
        assert np.all((reserve.value >= -4.000001) & (reserve.value <= -0.999999))

    for value in (1e-15, 0.2):
        rate.value = value
        with np.testing.assert_raises_regex(st.UnsupportedModelError, "quadratic"):
            case.network()
    tiny = np.finfo(np.longdouble).tiny
    if float(tiny) == 0:
        # Some platforms keep extra precision in a CVXPY parameter.
        rate.value = tiny
        if rate.value != 0:
            with np.testing.assert_raises_regex(st.UnsupportedModelError, "quadratic"):
                case.network()
            with np.testing.assert_raises_regex(st.UnsupportedModelError, "peak"):
                Expressions("unsupported", {}).cost(rate * cp.max(flow))
    for expr in (
        -1 * cp.sum(cp.square(flow)),
        0 * cp.sum(cp.power(reserve, 0.5)),
        0 * cp.sum(cp.square(cp.log(reserve))),
        0 * cp.sum(cp.square(cp.Variable(2, integer=True))),
    ):
        with np.testing.assert_raises(st.UnsupportedModelError):
            Expressions("unsupported", {}).cost(expr)
    with np.testing.assert_raises(ValueError):
        Expressions("missing", {}).cost(cp.Parameter() * cp.sum(cp.square(flow)))


def check_peak_charges() -> None:
    # The peak of a signed flow can be negative. Preserve its actual value
    # and support both parameter times peak and peak times constant.
    power = cp.Variable(3, name="power")
    charge = cp.Parameter(nonneg=True, value=3.0)
    cost = charge * cp.max(power) + cp.max(-power) * 2 + 0.5 * cp.sum(power)
    demand = np.array([-3.0, -1.0, -5.0])
    reference = cp.Problem(cp.Minimize(cost), [power == demand])
    expected = reference.solve(solver=cp.SCIPY)
    assert reference.status == cp.OPTIMAL
    flows = [Endpoint("EL", t, True, power[t]) for t in range(3)]
    loads = [Endpoint("EL", t, False, q) for t, q in enumerate(demand)]
    case = Case(
        [Asset("converter", cost, flows), Asset("load", 0, loads)],
        {("EL", t): False for t in range(3)},
        lambda name: None,
    )
    compare_assembly(case)
    case.assets[0].cost = cp.max(cp.hstack([2.0, power[0] - 1, power[2]]))
    compare_assembly(case)
    case.assets[0].cost = cost
    network, decisions = case.network()
    assert len(decisions) == 1
    backends = [st.SciPyBackend(), st.CVXPYBackend()]
    if find_spec("highspy"):
        backends.extend([TimedHighs(), st.ScreenedHighsBackend(min_columns=0)])
    for backend in backends:
        result = network.optimize(backend=backend)
        assert math.isclose(result.objective, expected, rel_tol=0, abs_tol=1e-6)
        assert len(result.model.variables) == 5
        assert max(case.audit(result, decisions)) < 1e-6
        np.testing.assert_allclose(power.value, demand, atol=1e-6)

    for expr in (
        -cp.max(power),
        -2 * cp.max(power),
        cp.max(power) * cp.Parameter(value=-1.0),
        cp.max(power) * power[0],
        cp.max(cp.Variable((2, 3)), axis=0),
        cp.max(power, keepdims=True),
        cp.max(cp.Variable((2, 3))),
    ):
        with np.testing.assert_raises(st.UnsupportedModelError):
            Expressions("unsupported", {}).cost(expr)
    with np.testing.assert_raises(ValueError):
        Expressions("missing", {}).cost(cp.Parameter() * cp.max(power))
    single = Expressions("bare", {})
    single.cost(cp.max(power))
    assert len(single.limits) == 3


def check_partially_used_decisions() -> None:
    # The middle component never enters a rule, yet has a nonzero lower bound.
    x = cp.Variable(3, bounds=[np.array([0, 2, -1]), np.array([3, 4, -1])], name="orders")
    case = Case(
        [
            Asset("supply", x[0], [Endpoint("goods", 0, True, x[0] + x[2])]),
            Asset("demand", 0, [Endpoint("goods", 0, False, 1)]),
        ],
        {("goods", 0): False},
        lambda name: None,
    )
    compare_assembly(case)
    network, decisions = case.network()
    result = network.optimize(backend=st.SciPyBackend())
    assert len(result.states) == 3
    assert max(case.audit(result, decisions)) < 1e-6
    assert result.objective == 2
    assert x.value[0] == 2
    assert 2 <= x.value[1] <= 4
    assert x.value[2] == -1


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


def check_single_scenario(root: Path) -> None:
    """Releasing the input graph must retain the original expressions and domains."""
    folder = root / "data/case_study/budget"
    folder.mkdir(parents=True)
    rows = "Asset_Number,Asset_Class,Location_1,Location_2\n0,CO2_Budget,0,0\n1,plant,0,0\n"
    (folder / "Network_Structure.csv").write_text(rows)
    for name in ("2", "3"):
        path = folder / name
        path.mkdir()
        for table in TABLES:
            (path / table).write_text("value\n0\n")
        params = pd.read_csv(folder / "Network_Structure.csv").assign(Asset_Type=0)
        params.to_csv(path / "Asset_Parameters.csv", index=False)

    seen = []

    class Budget:
        asset_name = "CO2_Budget"
        cost = 0.0

        def build(self):
            self.amount = cp.Parameter()
            for hour in (0, 1):
                self.network.extract_node(0, "CO2", hour).attach_input_edge(self)

        def extract_flow(self):
            return self.amount

        def update(self, index):
            self.amount.value = float(self.network.scenario_name)

    class Plant:
        asset_name = "plant"

        def build(self):
            self.flow = cp.Variable(nonneg=True)
            self.cost = -self.flow
            for hour in (0, 1):
                self.network.extract_node(0, "CO2", hour).attach_output_edge(self)

        def update(self, index):
            pass

    class Network:
        def __init__(self):
            self.assets = []
            self.system_structure_properties = {}
            seen.append(self)

        def generate_asset(self, row):
            asset = Budget() if row.Asset_Number == 0 else Plant()
            asset.network = self
            self.assets.append(asset)

        def update(self, location, selection, system):
            assert selection.empty

    source = SimpleNamespace(Network_STEVFNs=Network)
    for reusable in (False, True):
        with patch("adapter.source_network", return_value=source):
            case = load_case(root, "budget", "2", reusable=reusable)
        assert bool(seen[-1].assets) is reusable
        assert bool(seen[-1].nodes) is reusable
        assert seen[-1].system_structure_properties["simulated_timesteps"] == 2
        net, decisions = case.network()
        result = net.optimize(backend=st.SciPyBackend())
        assert math.isclose(result.objective, -2.0)
        assert max(case.audit(result, decisions)) < 1e-6
        if reusable:
            case.select("3")
            result = net.optimize(backend=st.SciPyBackend())
            assert math.isclose(result.objective, -3.0)
            assert max(case.audit(result, decisions)) < 1e-6
        else:
            with np.testing.assert_raises_regex(ValueError, "single-scenario"):
                case.select("3")


def check_series() -> None:
    def load(repository, case, scenario, *, timesteps, reusable):
        assert timesteps == 1200
        assert reusable is (not fresh)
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
            stream=False,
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
            if fresh:
                args.stream = True
                with patch("benchmark.load_case", side_effect=load) as loader:
                    streamed = measure(args, {"7": 36.0, "4": 54.0})
                assert loader.call_count == 2
                for left, right in zip(rows, streamed, strict=True):
                    for field in ("objective", "source_columns", "rows", "columns", "solver"):
                        assert left[field] == right[field]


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
        stream=False,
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
    if find_spec("highspy"):
        args.backend = "screened"
        args.factorization = "superlu"
        args.stream = args.fresh = True

        def load(*params, **kwargs):
            case = fixture()
            case.select(params[2])
            return case

        with patch("benchmark.load_case", side_effect=load):
            rows = measure(args, {"7": 36.0, "4": 54.0}, folder / "fresh")
            for i, row in enumerate(rows, 1):
                assert row["export_s"] >= 0
                path = folder / "fresh" / str(i)
                for name in ("states", "flows", "balances", "costs"):
                    saved = pd.read_csv(path / f"{name}.csv", dtype={"scenario": str})
                    assert set(saved.scenario) == {row["scenario"]}
                assert math.isclose(saved.weighted_cost.sum(), row["objective"])
                assert pd.read_csv(path / "balances.csv").dual.notna().all()
            with np.testing.assert_raises(RuntimeError):
                measure(args, {"7": 0}, folder / "invalid")
            assert not (folder / "invalid").exists()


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
        check_single_scenario(Path(folder))
    check_distributions()
    check_streamed_cases()
    check_decision_domains()
    check_piecewise_costs()
    check_peak_charges()
    check_disabled_square_cost()
    check_partially_used_decisions()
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
