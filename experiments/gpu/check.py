"""Smoke checks for the optional benchmarks. No graphics adapter required."""

import json
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from dataclasses import replace
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import benchmark
import lp_baseline
import numpy as np
from adapters import select
from adaptive import _primal, _propose, candidates
from compare import cuts, fixed_costs
from dispatch import SIZES, check, data
from end_to_end import host_engine
from fast_bounds import fast_bounds
from forest import _certify, finish, topology
from gpu import (
    FusedPipeline,
    TiledPipeline,
    pack_profiles,
    steps,
    supports_fusion,
    tile_schedule,
    tile_width,
)
from layout import boxes, layout
from linked import ZONES, bounds, linked_costs, linked_matrices, profiles
from ring import RingModel, plan_ring, solve_ring
from scipy.optimize import linprog
from screen import screen
from split import split_trial
from storage import inventory_dp
from transfer import postpone
from validate import build
from windows import proposals

import stevfns as st


def check_adapters():
    def adapter(device, kind, backend):
        return SimpleNamespace(
            info={"device": device, "adapter_type": kind, "backend_type": backend}
        )

    integrated = adapter("AMD Radeon 860M", "IntegratedGPU", "Vulkan")
    discrete = adapter("AMD Radeon RX 9070 XT", "DiscreteGPU", "D3D12")
    vulkan = adapter("AMD Radeon RX 9070 XT", "DiscreteGPU", "Vulkan")
    software = adapter("9070 XT emulated", "CPU", "Vulkan")
    devices = [software, integrated, discrete, vulkan]
    assert select(devices) is vulkan
    assert select(devices, "9070xt", "D3D12") is discrete
    assert select(devices, "860m") is integrated
    try:
        select([software, integrated], "9070 XT")
    except RuntimeError:
        pass
    else:
        raise AssertionError("Unexpected fallback from requested GPU")


def check_reporting():
    with TemporaryDirectory() as temp:
        output = Path(temp) / "cpu.json"
        with np.testing.assert_raises(ValueError):
            benchmark.save_report(output, {"value": np.nan})
        assert not output.exists()
        args = [
            "benchmark.py",
            "--cpu-only",
            "--presolve",
            "--scenarios",
            "1",
            "--hours",
            "8",
            "--zones",
            "10",
            "--iterations",
            "10",
            "--fee",
            "4.1",
            "--repeat",
            "1",
            "--output",
            str(output),
        ]
        with (
            patch("sys.argv", args),
            patch.object(benchmark.wgpu.gpu, "enumerate_adapters_sync") as enumerate_gpu,
            redirect_stdout(StringIO()),
        ):
            benchmark.main()
            enumerate_gpu.assert_not_called()
        report = json.loads(output.read_text(encoding="utf-8"))
        assert report["gpu"] is None
        assert report["settings"]["fee"] == 4.1
        assert report["settings"]["zones"] == 10
        assert report["settings"]["presolve"]
        case = report["cases"][0]
        assert case["reference"]["choice"] == 0
        assert "gpu" not in case
        assert "speedups" not in case
        assert len(case["cpu"]["samples_s"]) == 1
        with redirect_stdout(StringIO()):
            baseline = lp_baseline.measure(report, "simplex", 1)
        assert len(baseline[0]["samples_s"]) == 1
        assert baseline[0]["choice"] == case["reference"]["choice"]
        with (
            patch.object(lp_baseline, "version", return_value="conflict"),
            np.testing.assert_raises(RuntimeError),
        ):
            lp_baseline.distribution()
        with np.testing.assert_raises(FileExistsError):
            benchmark.save_report(output, {})
        assert json.loads(output.read_text(encoding="utf-8")) == report


def check_models():
    assert supports_fusion(256, ZONES)
    assert not supports_fusion(257, ZONES)
    assert not supports_fusion(256, ZONES + 1)
    assert not supports_fusion(168, 1)
    assert supports_fusion(168, 4)
    assert supports_fusion(168, 10)
    assert not supports_fusion(171, 10)
    assert not supports_fusion(2, 33)
    d, p = data(48, 2)
    exact = fixed_costs(d, p, SIZES)
    assert np.allclose(exact, inventory_dp(d, p, SIZES), rtol=0, atol=1e-6)
    for lo, hi in screen(d, p, (10, 100)).values():
        assert np.all(lo <= exact + 1e-6)
        assert np.all(hi >= exact - 1e-6)
    d, p = profiles(2, 24)
    table = linked_costs(d, p, SIZES) + 3.9 * 24 * SIZES
    k, value, _ = cuts(d, p, 3.9, assemble=linked_matrices)
    assert abs(table[k] - table.min()) < 1e-6
    assert abs(value - table.min()) < 1e-6
    # Check the sparse LP against a separately assembled STEVFNs model
    # with a shared integer capacity and explicit per-zone resource rows.
    model = build(d, p, 3.9)
    result = model.optimize(backend=st.SciPyBackend(mip_rel_gap=1e-9))
    assert abs(result.objective - value) < 1e-6
    assert result.max_violation < 1e-6
    labelled = solve_ring(d, p)
    assert labelled.solution.solver == "ring-cpu"
    assert abs(labelled.objective - value) < 1e-6
    assert labelled.max_violation < 1e-6
    assert labelled.states.index.equals(result.states.index)
    assert labelled.flows.index.equals(result.flows.index)
    assert labelled.balances.index.equals(result.balances.index)
    assert (labelled.states.xs("invest", level="process")["value"] == k).all()
    with ThreadPoolExecutor(max_workers=2) as pool:
        choice, cost, history = lp_baseline.plan(d, p, pool)
    assert choice == k
    assert abs(value - cost) < 1e-6
    assert len(set(history)) == len(history)
    with np.testing.assert_raises(ValueError):
        linked_matrices(d[:-1], p[:-1])
    with np.testing.assert_raises(ValueError):
        solve_ring(d[:-1], p[:-1])
    with np.testing.assert_raises(ValueError):
        solve_ring(d, p, device=object())
    with np.testing.assert_raises(ValueError):
        solve_ring(d, np.full_like(p, np.nan))


def check_zones():
    # No leakage between scenarios, even when the row count can be
    # partitioned into several different numbers of complete rings.
    for zones in (2, 3, 5, 10, 13, 32, 33):
        hours = 17
        d, p = profiles(2, hours, seed=8, zones=zones)
        values = linked_costs(d, p, SIZES, zones)
        raw, links = host_engine(d, p, 50, zones=zones)
        lo, hi, _ = fast_bounds(d, p, raw[0], links[0], zones)
        assert np.all(lo <= values + 1e-6)
        assert np.all(hi >= values - 1e-6)
        plan = plan_ring(d, p, zones=zones, iterations=50)
        exact = values + 3.9 * hours * SIZES
        assert plan.zones == zones
        assert abs(plan.objective - exact.min()) < 1e-6
        assert abs(plan.objective - exact[plan.capacity]) < 1e-6
        assert plan.hourly["net_inflow"].abs().max() < 1e-6
        if zones == 10:
            labelled = RingModel(2, hours, zones).result(plan)
            assert labelled.max_violation < 1e-6
            milp = build(d, p, 3.9, zones).optimize(backend=st.SciPyBackend(mip_rel_gap=1e-9))
            assert abs(milp.objective - labelled.objective) < 1e-6
            with np.testing.assert_raises(ValueError):
                RingModel(4, hours, 5).result(plan)
            with np.testing.assert_raises(ValueError):
                plan_ring(
                    d, p, zones=10, pipeline=TiledPipeline((), hours, 5, 20), device=object()
                )
            with np.testing.assert_raises(ValueError):
                plan_ring(d, p, zones=1)


def check_tiling():
    for zones, hours in ((2, 2), (8, 216), (8, 217), (10, 171), (13, 720), (32, 8760)):
        for count in (1, 19, 20, 21, 43, 1000):
            schedule = tile_schedule(hours, count, zones)
            assert sum(halo * repeat for halo, repeat, _ in schedule) == count
            for halo, _, tiles in schedule:
                core = tile_width(zones) - 2 * halo
                assert (tiles - 1) * core < hours <= tiles * core

    # Simulate a device that fits one full scenario per buffer. The final
    # lane order must remain plan-major with scenario, zone, hour nested.
    d, p = profiles(3, 17)
    packed = pack_profiles(d, p, [5, 1, 3])
    np.testing.assert_array_equal(packed[:3].ravel().view(np.uint32), [5, 1, 3, 0, 0, 0])
    np.testing.assert_array_equal(packed[3:, 0], d.astype(np.float32).ravel())
    np.testing.assert_array_equal(packed[3:, 1], p.astype(np.float32).ravel())
    pipeline = TiledPipeline((), 17, ZONES, 20)
    for bad in ([], [6], [-1], [1.2], [[1]], range(7)):
        with np.testing.assert_raises(ValueError):
            steps(None, pipeline, d, p, (20,), linked=True, plans=bad)
    size = 17 * ZONES * len(SIZES) * 20
    device = SimpleNamespace(limits={"max-storage-buffer-binding-size": size})

    def batch(device, demand, price, plans):
        np.testing.assert_array_equal(plans, SIZES)
        assert demand.shape == (ZONES, 17)
        return np.broadcast_to(demand[..., None], (1, len(SIZES), ZONES, 17, 5))

    for runner in (pipeline, FusedPipeline(None, 17, ZONES, 20)):
        with patch.object(type(runner), "_batch", side_effect=batch) as calls:
            states, links = runner.run(device, d, p)
            assert calls.call_count == 3
            np.testing.assert_array_equal(states[0, 2, ..., 0], d.astype(np.float32))
            np.testing.assert_array_equal(links[0, 4], d.astype(np.float32))
    device.limits["max-storage-buffer-binding-size"] -= 1
    with np.testing.assert_raises(ValueError):
        pipeline.run(device, d, p)


def check_bounds():
    rng = np.random.default_rng(81)
    for zones, hours in ((8, 2), (10, 17), (7, 168)):
        d, p = profiles(3, hours, zones=zones)
        raw = rng.uniform(-1, 7, (len(SIZES), *d.shape, 5)).astype(np.float32)
        state, links = raw[..., :4], raw[..., 4]
        expected = bounds(d, p, state, links, return_schedule=True, zones=zones)
        actual = fast_bounds(d, p, state, links, zones)
        for a, b in zip((*actual[:2], *actual[2]), (*expected[:2], *expected[2]), strict=True):
            np.testing.assert_allclose(a, b, atol=1e-10, rtol=0)
    state[0, 0, 0, 3] = np.nan
    with np.testing.assert_raises(ValueError):
        fast_bounds(d, p, state, links, zones)


def check_forest():
    d, p = profiles(1, 24)
    exact = linked_costs(d, p, SIZES)
    problem = linked_matrices(d, p)
    graph = topology(problem["A_eq"])
    with np.testing.assert_raises(ValueError):
        topology(problem["A_eq"].tocsc())
    hint = np.zeros_like(problem["c"], dtype=np.float32)
    for k in (0, 2, 3):
        problem["bounds"][: d.size, 1] = k
        value = finish(problem, graph, hint)
        assert value is not None
        assert abs(value - exact[k]) < 1e-6
    assert finish(problem, graph, hint, limit=0) is None
    # Zero-capacity arcs and generators never enter the ratio test. A
    # blocked line must remain at zero even with a very strong flow hint.
    blocked = linked_matrices(d, p)
    blocked["bounds"][: d.size, 1] = 3
    blocked["bounds"][-d.size :, 1] = 0.0
    blocked["bounds"][2 * d.size :: 3, 1] = 0.0

    reference = linprog(**blocked)
    assert reference.success
    line_hint = np.full_like(hint, 0.75)
    solution = np.empty_like(blocked["c"])
    value = finish(blocked, topology(blocked["A_eq"]), line_hint, out=solution)
    assert value is not None
    assert abs(value - reference.fun) < 1e-6
    check(blocked, solution)
    np.testing.assert_array_equal(solution[-d.size :], 0.0)

    # A large build can require several pivots per node. Always reject
    # the partial solve when the caller provides a smaller budget.
    problem["bounds"][: d.size, 1] = 5
    assert finish(problem, graph, hint, limit=2 * d.size) is None
    value = finish(problem, graph, hint)
    if value is not None:
        assert abs(value - exact[5]) < 1e-6
    d_week, p_week = profiles(1, 168)
    with patch("split.polish", side_effect=AssertionError("unexpected LP fallback")):
        full = plan_ring(d_week, p_week, 0, adaptive=True)
    assert full.capacity == 5
    assert abs(full.objective - linked_costs(d_week, p_week, [5])[0]) < 1e-6

    def zeros(demand, price, iterations):
        shape = (1, len(SIZES), *demand.shape)
        return np.zeros((*shape, 4), np.float32), np.zeros(shape, np.float32)

    for fee in (0.0, 3.9, (exact[3] - exact[4]) / 24):
        out = np.full((1, len(hint)), np.nan)
        with patch("split.dispatch", return_value=None) as failed:
            k, value, _ = split_trial(None, None, d, p, engine=zeros, fee=fee, dispatch_out=out)
            assert failed.called
        problem["bounds"][: d.size, 1] = k
        check(problem, out[0])
        assert abs(problem["c"] @ out[0] - exact[k]) < 1e-6
        costs = exact + fee * 24 * SIZES
        assert abs(value - costs.min()) < 1e-6
        assert abs(value - costs[k]) < 1e-6


def check_certificate():
    # One demand row, two generators. Change just one condition at a time.
    csr = np.array([0, 2]), np.array([0, 1]), np.ones(2)
    problem = (csr, np.array([1.0]), np.array([1.0, 5.0]), np.ones(2))
    price = np.array([1.0])
    x = np.array([1.0, 0.0])
    assert _certify(*problem, x, price) == 1.0
    assert _certify(*problem, x, np.array([0.0])) is None  # dual gap
    assert _certify(*problem, np.array([0.0, 1.0]), price) is None  # expensive
    assert _certify(*problem, np.array([0.5, 0.1]), price) is None  # demand
    assert _certify(*problem, x, np.array([np.nan])) is None
    assert _certify(*problem, np.array([np.nan, 0.0]), price) is None
    # Equal unit costs allow zero gap and exact balance outside the box.
    assert _certify(csr, price, np.ones(2), np.ones(2), np.array([2.0, -1.0]), price) is None


def check_transfers():
    # A later line can make room by deferring another transfer. Cross
    # the last-to-first zone boundary and preserve every original row.
    for zones, hours in ((2, 2), (3, 17), (8, 168), (10, 24)):
        d, p = profiles(1, hours, zones=zones)
        lp = linked_matrices(d, p, zones)
        rng = np.random.default_rng(40)
        upper = lp["bounds"][:, 1]
        x = rng.uniform(0, upper)
        n = d.size
        x[2 * n : -n] = 7.0
        x[-hours:] = 1.5
        x[-1] = 0.0
        old = x.copy()
        postpone(x, zones, hours, 2)
        np.testing.assert_array_equal(x[: 2 * n], old[: 2 * n])
        np.testing.assert_allclose(lp["A_eq"] @ x, lp["A_eq"] @ old, atol=1e-12, rtol=0)
        assert np.all(x >= -1e-12)
        assert np.all(x <= upper + 1e-12)
        assert x[-hours] < old[-hours]
        assert x[-1] > old[-1]
        assert lp["c"] @ x < lp["c"] @ old


def check_layout():
    template = layout(10, 24)
    assert layout(10, 24) is template
    assert layout(5, 48).graph is not template.graph
    for a in (
        *template.csr,
        *template.graph[2],
        template.cost,
        template.bounds,
        boxes(10, 24, 4),
    ):
        assert not a.flags.writeable
    assert np.all(boxes(10, 24, 4)[:240, 1] == 4)
    assert np.all(boxes(10, 24, 3)[:240, 1] == 3)
    # Same dimensions and different data. No cost or RHS from an earlier
    # solve may enter the new model, even with the same capacity.
    for seed in (37, 90):
        d, p = profiles(2, 24, seed, zones=10)
        plan = plan_ring(d, p, zones=10, adaptive=True)
        exact = linked_costs(d, p, SIZES, 10) + 3.9 * 24 * SIZES
        assert abs(plan.objective - exact.min()) < 1e-6
        assert layout(10, 24) is template
        assert not template.cost[:240].any()


def check_windows():
    # Unequal final windows. Flat load makes the exact solution transparent.
    hours = 1025
    d = np.full((ZONES, hours), 6.0)
    p = np.ones_like(d)
    problem = linked_matrices(d, p)
    problem["bounds"][: d.size, 1] = 3
    graph = topology(problem["A_eq"])
    states = np.zeros((len(SIZES), *d.shape, 4), dtype=np.float32)
    links = np.zeros(states.shape[:-1], dtype=np.float32)
    states[3, ..., :2] = 3.0
    with ThreadPoolExecutor(max_workers=2) as pool:
        assert not proposals(pool, 1, d, p, states, links, [3])
        x, price = proposals(pool, 2, d, p, states, links, [3])[3, 0]
    out = np.full_like(x, np.nan)
    # Disable the recovery solve to observe whether the proposal itself
    # passes. Both flow and reduced cost must agree across the join.
    with patch("forest._checked_solve", return_value=None) as retry:
        assert finish(problem, graph, x, price=price, out=out) == 18 * hours
        retry.assert_not_called()
        np.testing.assert_array_equal(out, x)
        seam = (hours + 1) // 2
        bad = x.copy()
        bad[2 * d.size + seam - 1] = 1.0
        assert finish(problem, graph, bad, price=price) is None
        wrong = price.copy()
        wrong[seam] = 0
        assert finish(problem, graph, x, price=wrong) is None
        assert retry.call_count == 2
    assert finish(problem, graph, bad, price=wrong) == 18 * hours
    with np.testing.assert_raises(ValueError):
        finish(problem, graph, x, price=price[:-1])
    # A nontrivial dispatch must match a single master with continuous
    # storage across all hours, both in value and in the returned schedule.
    d, p = profiles(1, hours, seed=72)
    k, value, _ = cuts(d, p, 3.9, assemble=linked_matrices)
    plan = plan_ring(d, p, workers=2)
    assert plan.capacity == k
    assert abs(plan.objective - value) < 1e-6
    assert plan.hourly["net_inflow"].abs().max() < 1e-6


def check_split():
    # Vary the number of zones' time steps and retain ties. Use distinct
    # prices for each worker and check both exact finishes independently.
    with ThreadPoolExecutor(max_workers=3) as pool:
        for hours in (2, 19):
            d, p = profiles(3, hours, seed=52)
            values = linked_costs(d, p, SIZES)
            raw, links = host_engine(d, p, 100)
            packed = np.concatenate((raw, links[..., None]), axis=-1).copy(order="C")

            def replay(*_, data=packed):
                return data[..., :4], data[..., 4]

            for fee in (3.9, (values[3] - values[4]) / hours):
                exact = values + fee * hours * SIZES
                for forest in (False, True):
                    out = np.full((3, ZONES * (4 * hours - 1)), np.nan)
                    k, value, _ = split_trial(
                        None,
                        None,
                        d,
                        p,
                        pool,
                        replay,
                        fee=fee,
                        use_forest=forest,
                        dispatch_out=out,
                    )
                    operating = []
                    for s, x in enumerate(out):
                        region = slice(s * ZONES, (s + 1) * ZONES)
                        problem = linked_matrices(d[region], p[region])
                        problem["bounds"][: ZONES * hours, 1] = k
                        check(problem, x)
                        operating.append(problem["c"] @ x)
                    assert abs(np.mean(operating) - values[k]) < 1e-6
                    assert abs(value - exact[k]) < 1e-6
                    assert abs(value - exact.min()) < 1e-6


def check_hourly():
    model = RingModel(2, 24)
    previous = []
    for seed, fee in ((23, 3.9), (24, 3.7), (25, 4.1)):
        d, p = profiles(2, 24, seed)
        plan = plan_ring(d, p, fee)
        d.fill(0)
        p.fill(0)
        result = model.result(plan)
        previous.append((result, plan.objective))
        table = plan.hourly
        assert len(table) == 2 * ZONES * 24
        assert table["net_inflow"].abs().max() < 1e-6
        assert table["carry_in"].xs(0, level="time").eq(0).all()
        assert table["inventory"].xs(23, level="time").eq(0).all()
        total = table["weighted_cost"].sum() + plan.capacity * 24 * fee
        assert abs(total - result.objective) < 1e-6
        for state in ("base", "peak", "transfer", "inventory"):
            actual = table[state]
            if state == "inventory":
                actual = actual[actual.index.get_level_values("time") != 23]
            expected = result.states.xs(state, level="state")["value"]
            np.testing.assert_allclose(actual, expected, atol=1e-10, rtol=0)
        for field, operation in (("received", "line"), ("carry_in", "storage")):
            flows = result.flows.xs("output", level="direction")
            flows = flows[flows.index.get_level_values("process").str.startswith(operation)]
            expected = flows.reset_index().sort_values(
                ["scenario", "resource", "resource_time"]
            )
            actual = table[field]
            if field == "carry_in":
                actual = actual[actual.index.get_level_values("time") != 0]
            np.testing.assert_allclose(actual, expected["flow"], atol=1e-10, rtol=0)
    for result, objective in previous:
        assert abs(result.objective - objective) < 1e-6
    with np.testing.assert_raises(st.OptimizationError):
        model.result(replace(plan, objective=plan.objective + 1))
    with np.testing.assert_raises(ValueError):
        RingModel(1, 24).result(plan)


def check_presolve():
    d, p = profiles(2, 24, seed=37)
    exact = linked_costs(d, p, SIZES)
    # The no-build bound is exact when the fee exceeds possible savings.
    with patch("split.fast_bounds", side_effect=AssertionError("screen ran")):
        plan = plan_ring(d, p, 4.5)
    assert plan.capacity == 0
    assert abs(plan.objective - exact[0]) < 1e-6
    np.testing.assert_array_equal(plan.hourly["peak"], d.ravel())
    for fee in (0.0, 3.7, 3.9, 5.0 - p.mean()):
        costs = exact + fee * 24 * SIZES
        plan = plan_ring(d, p, fee)
        assert abs(plan.objective - costs.min()) < 1e-6
        assert abs(plan.objective - costs[plan.capacity]) < 1e-6
        assert plan.hourly["net_inflow"].abs().max() < 1e-6
        if fee == 0.0:
            assert plan.capacity == SIZES[-1]
    # A high minimum load makes several generation levels analytic.
    d.fill(6.0)
    plan = plan_ring(d, p, fee=1.0)
    assert plan.capacity == 5
    assert abs(plan.objective - (5 * 24 + (p * 5 + 5).sum() / len(d))) < 1e-6


def check_adaptive():
    # Include profiles with very different costs, demand extremes, long
    # surplus periods, and errors if one scenario wraps into another.
    rng = np.random.default_rng(93)
    for zones, hours in ((2, 2), (3, 13), (8, 37), (10, 24)):
        shape = 2 * zones, hours
        d = rng.uniform(1.47, 8.5, shape)
        p = rng.uniform(0, 5, shape)
        d[0] = 1.47
        d[-1] = 8.5
        p[0] = 0.0
        p[-1] = 5.0
        hints, cuts, costs = _propose(d, p, zones, SIZES)
        for scenario in range(2):
            sl = slice(scenario * zones, (scenario + 1) * zones)
            exact = linked_costs(d[sl], p[sl], SIZES, zones)
            assert np.all(cuts[:, scenario] <= exact + 1e-6)
            assert np.all(costs[:, scenario] >= exact - 1e-6)
            problem = linked_matrices(d[sl], p[sl], zones)
            for k, x in enumerate(hints[:, sl]):
                primal = np.concatenate(
                    (
                        x[..., 0].ravel(),
                        x[..., 1].ravel(),
                        x[:, :-1, 2].ravel(),
                        x[..., 4].ravel(),
                    )
                )
                problem["bounds"][: zones * hours, 1] = k
                check(problem, primal)
                assert abs(problem["c"] @ primal - costs[k, scenario]) < 1e-6
        bad = hints[3, :zones].copy()
        bad[0, -1, 2] = 1
        assert np.isnan(_primal(d[:zones], p[:zones], 3, bad))
        exact = linked_costs(d, p, SIZES, zones)
        for fee in (0.0, 2.1, 4.9, (exact[3] - exact[4]) / hours):
            truth = exact + fee * hours * SIZES
            keep, _ = candidates(d, p, fee, zones)
            if fee > 0:
                tied = set(SIZES[truth <= truth.min() + 1e-7])
                assert tied.issubset(keep)
            plan = plan_ring(d, p, fee, zones=zones, adaptive=True)
            assert abs(plan.objective - truth.min()) < 1e-6
            assert abs(plan.objective - truth[plan.capacity]) < 1e-6
            assert plan.hourly["net_inflow"].abs().max() < 1e-6
    # Check that a subset of plans maps to the right hints even when
    # the LP refinement has to recover a solution from a useless iterate.
    d, p = profiles(2, 24, zones=10)
    keep, _ = candidates(d, p, 3.9, 10)
    assert len(keep) < len(SIZES)
    pipeline = FusedPipeline(None, 24, 10, 1)
    shape = (1, len(keep), *d.shape)
    empty = np.zeros((*shape, 4), np.float32), np.zeros(shape, np.float32)
    with patch("split.steps", return_value=empty) as device_run:
        k, value, _ = split_trial(
            object(), pipeline, d, p, iterations=1, zones=10, adaptive=True, use_forest=False
        )
        np.testing.assert_array_equal(device_run.call_args.kwargs["plans"], keep)
    truth = linked_costs(d, p, SIZES, zones=10) + 3.9 * 24 * SIZES
    assert abs(value - truth[k]) < 1e-6
    assert abs(value - truth.min()) < 1e-6


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O so assertions are active")
    check_adapters()
    check_models()
    check_zones()
    check_tiling()
    check_bounds()
    check_forest()
    check_certificate()
    check_transfers()
    check_layout()
    check_windows()
    check_split()
    check_hourly()
    check_presolve()
    check_adaptive()
    check_reporting()
    print("Adapter selection, storage, bounds and linked dispatch checks passed.")
