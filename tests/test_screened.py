"""The screen can guess wrong. Returned optima must have original-LP certificates."""

import math
from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pytest

import stevfns as st
from stevfns.backends._interior import Estimate
from stevfns.backends._linear import assemble
from stevfns.backends.screened import _certificate

pytest.importorskip("highspy")


def dispatch(load, capacity=3):
    network = st.Network()
    output = st.State("output")
    peak = st.State("peak", lower=-math.inf)
    network.add_process(
        "plant",
        cost=peak + 2 * output + 17,
        outputs={"power": output},
        limits=[output - peak, peak - capacity],
    )
    network.add_process("backup", cost=10 * output, outputs={"power": output})
    network.add_process("load", inputs={"power": st.Parameter(lambda t, s: load[0])})
    return network


def test_screen_and_update_preserve_rows_bounds_prices_and_constants():
    demand = [5]
    network = dispatch(demand)
    backend = st.ScreenedHighsBackend(min_columns=0)
    direct = network.optimize(backend=st.HighsBackend())
    first = network.optimize(backend=backend)
    assert backend.last_run.method == "screened"
    assert backend.last_run.certificate.valid
    assert backend.last_run.native_solves == 2
    assert first.objective == direct.objective == pytest.approx(46)
    assert first.solution.values == pytest.approx(direct.solution.values)
    assert first.solution.duals == pytest.approx(direct.solution.duals)
    assert backend._session.h.getBasis().valid
    demand[0] = 2
    with patch("stevfns.backends.screened.estimate", side_effect=AssertionError):
        second = network.optimize(backend=backend)
    assert backend.last_run.method == "updated"
    assert backend.last_run.native_solves == 1
    assert second.objective == pytest.approx(23)
    assert first.objective == pytest.approx(46)
    assert second.solution.duals[-1] == pytest.approx(3)
    network.add_process("bonus", outputs={"power": 1})
    assert network.optimize(backend=backend).objective == pytest.approx(20)
    assert backend.last_run.method == "screened"


def test_original_certificate_includes_nonbasic_columns_and_free_stationarity():
    network = dispatch([5])
    result = network.optimize(backend=st.HighsBackend())
    lp = assemble(result.model)
    x = np.array(result.solution.values)
    w = np.array(result.solution.duals)
    assert _certificate(lp, x, w).valid
    assert not _certificate(lp, x * 0.9, w).valid
    assert not _certificate(lp, x, -w).valid
    assert not _certificate(lp, x, np.full_like(w, np.nan)).valid
    # The price of the free peak must be exact in both directions, even if
    # an offsetting change in the objective cancels the signed gap.
    free = np.flatnonzero(np.isneginf(lp.bounds[:, 0]))[0]
    for delta in (-1, 1):
        c = lp.cost.copy()
        c[free] += delta
        other = next(i for i, v in enumerate(x) if i != free and v > 0)
        c[other] -= delta * x[free] / x[other]
        bad = _certificate(replace(lp, cost=c), x, w)
        assert bad.gap < 1e-8
        assert bad.dual >= 1
        assert bad.complementarity >= 1
        assert not bad.valid


def test_rejected_guess_cannot_report_a_suboptimal_restricted_solution():
    x = st.State("power")
    net = st.Network()
    net.add_process("cheap", cost=x, outputs={"power": x})
    net.add_process("expensive", cost=9 * x, outputs={"power": x})
    net.add_process("load", inputs={"power": 4})
    backend = st.ScreenedHighsBackend(min_columns=0)
    omit_cheap = Estimate(np.array([0.0, 1.0]), np.array([0.0]), 2, 1)
    with patch("stevfns.backends.screened.estimate", return_value=omit_cheap):
        result = net.optimize(backend=backend)
    assert result.objective == pytest.approx(4)
    assert backend.last_run.method == "fallback"
    assert backend.last_run.native_solves > 1
    assert result.solution.solver == "highs"


def test_infeasible_restriction_can_be_widened_without_losing_the_optimum():
    net = st.Network()
    x = st.State("power")
    net.add_process("source", cost=x, outputs={"power": x})
    net.add_process("load", inputs={"power": 4})
    hint = Estimate(np.array([5e-6]), np.array([0.0]), 1, 1)
    backend = st.ScreenedHighsBackend(min_columns=0)
    with patch("stevfns.backends.screened.estimate", return_value=hint):
        result = net.optimize(backend=backend)
    assert result.objective == pytest.approx(4)
    assert backend.last_run.method == "screened"


def test_breakdown_and_infeasibility_cannot_reuse_failed_basis():
    demand = [5]
    network = dispatch(demand)
    backend = st.ScreenedHighsBackend(min_columns=0)
    with patch("stevfns.backends.screened.estimate", side_effect=FloatingPointError):
        assert network.optimize(backend=backend).objective == pytest.approx(46)
    assert backend.last_run.method == "fallback"
    demand[0] = -1
    with pytest.raises(st.OptimizationError, match="infeasible"):
        network.optimize(backend=backend)
    assert backend._session is None
    demand[0] = 2
    assert network.optimize(backend=backend).objective == pytest.approx(23)
    assert backend.last_run.method == "screened"


def test_small_or_rowless_models_go_directly_to_highs_and_discrete_is_rejected():
    with pytest.raises(ValueError, match="min_columns"):
        st.ScreenedHighsBackend(min_columns=-1)
    default = st.ScreenedHighsBackend()
    assert dispatch([1]).optimize(backend=default).objective == pytest.approx(20)
    assert default.last_run.method == "direct"
    x = st.State("units", lower=1, upper=4)
    net = st.Network()
    net.add_process("sale", cost=-2 * x)
    backend = st.ScreenedHighsBackend(min_columns=0)
    assert net.optimize(backend=backend).objective == pytest.approx(-8)
    assert backend.last_run.method == "direct"
    net.add_process("discrete", cost=st.State("count", kind="integer"))
    with pytest.raises(st.UnsupportedModelError, match="continuous"):
        net.optimize(backend=backend)


def test_signed_bounds_recover_values_prices_and_update_basis():
    data = {"price": 2.0, "load": 9.25}
    lot = st.State("lot", lower=-2, upper=5)
    returns = st.State("returns", lower=-math.inf, upper=-1)
    contract = st.State("contract", lower=1.25, upper=1.25)
    spot = st.State("spot", lower=-3)
    shipped = st.State("shipped", lower=-math.inf)
    net = st.Network()
    net.add_process(
        "market",
        cost=st.Parameter(lambda t, s: data["price"]) * lot - returns + contract + 6 * spot,
        outputs={"goods": lot + returns + contract + spot},
    )
    net.add_process(
        "delivery",
        cost=shipped,
        inputs={"goods": shipped},
        outputs={"order": st.Arrow(shipped, 2)},
    )
    net.add_process(
        "customer", inputs={"order": st.Parameter(lambda t, s: data["load"])}, times=[2]
    )
    backend = st.ScreenedHighsBackend(min_columns=0)
    first = net.optimize(backend=backend)
    assert backend.last_run.method == "screened"
    assert backend.last_run.certificate.valid
    assert backend._session.h.getBasis().valid
    assert first.solution.values == pytest.approx([5, -1, 1.25, 4, 9.25])
    assert first.solution.duals == pytest.approx([6, 7])
    for solver in [st.HighsBackend(), st.SciPyBackend(), st.CVXPYBackend()]:
        other = net.optimize(backend=solver)
        assert first.objective == pytest.approx(other.objective, abs=1e-6)
        assert first.solution.values == pytest.approx(other.solution.values, abs=1e-6)
    lp = assemble(first.model)
    x, w = np.array(first.solution.values), np.array(first.solution.duals)
    for i in [0, 1, 2]:
        wrong = x.copy()
        wrong[i] += 0.25
        wrong[3] -= 0.25
        assert _certificate(lp, wrong, w).primal >= 0.25
    wrong_price = lp.cost.copy()
    wrong_price[1] = 7
    assert _certificate(replace(lp, cost=wrong_price), x, w).dual >= 1
    wrong_price = lp.cost.copy()
    wrong_price[0] = 8
    assert _certificate(replace(lp, cost=wrong_price), x, w).complementarity >= 14
    data.update(price=8, load=6.25)
    second = net.optimize(backend=backend)
    assert backend.last_run.method == "updated"
    assert second.solution.values == pytest.approx([-2, -1, 1.25, 8, 6.25])
    assert second.objective == pytest.approx(net.optimize(backend=st.HighsBackend()).objective)
    assert first.solution.values == pytest.approx(x)


def test_bounded_shared_decision_with_unequal_scenario_weights():
    net = st.Network(scenarios={"slow": 0.75, "busy": 0.25})
    machines = st.State("capacity", lower=1, upper=6, shared=True)
    net.add_process("factory", outputs={"items": machines}, cost=machines + 4)
    net.set_balance("items", "curtail")
    net.add_process(
        "order", inputs={"items": st.Parameter(lambda t, s: 5 if s == "busy" else 2)}
    )
    solver = st.ScreenedHighsBackend(min_columns=0)
    result = net.optimize(backend=solver)
    assert solver.last_run.method == "screened"
    assert result.solution.values == pytest.approx([5])
    assert result.solution.duals == pytest.approx([0, 1])
    assert result.objective == pytest.approx(9)


def test_fixed_only_is_solved_directly_and_bounded_infeasibility_is_preserved():
    net = st.Network()
    net.add_process("stock", outputs={"units": st.State("q", lower=1, upper=1)})
    net.add_process("demand", inputs={"units": 1})
    backend = st.ScreenedHighsBackend(min_columns=0)
    assert net.optimize(backend=backend).objective == pytest.approx(0)
    assert backend.last_run.method == "direct"
    net.add_process("more", inputs={"units": st.State("need", lower=1, upper=3)})
    with pytest.raises(st.OptimizationError, match="infeasible"):
        net.optimize(backend=backend)
    assert backend._session is None


def test_disconnected_small_problems_do_not_trigger_an_expensive_estimate():
    net = st.Network(snapshots=range(12))
    x = st.State("x", upper=5)
    net.add_process("supplier", outputs={"order": x}, cost=x)
    net.add_process("customer", inputs={"order": 3})
    backend = st.ScreenedHighsBackend(min_columns=10)
    with patch("stevfns.backends.screened.estimate", side_effect=AssertionError):
        assert net.optimize(backend=backend).objective == pytest.approx(36)
    assert backend.last_run.method == "direct"
    # Inventory carryover connects all twelve orders into one component.
    net.add_process(
        "carry",
        inputs={"order": x},
        outputs={"order": st.Arrow(x, delay=1)},
        cost=x,
        times=range(11),
    )
    assert net.optimize(backend=backend).objective == pytest.approx(36)
    assert backend.last_run.method == "screened"
