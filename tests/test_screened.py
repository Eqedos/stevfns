"""The screen can guess wrong. Returned optima must have original-LP certificates."""

import math
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

import stevfns as st
from stevfns.backends._interior import Estimate
from stevfns.backends._linear import LinearProgram, assemble
from stevfns.backends.highs import _LinearSession
from stevfns.backends.screened import _certificate, _Trials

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


def test_near_feasible_retry_keeps_tolerances_and_reoptimizes_on_reuse(monkeypatch):
    demand = [5]
    network = dispatch(demand)
    backend = st.ScreenedHighsBackend()
    original = _LinearSession.solve
    modes = []

    def borderline(session):
        h = session.h
        modes.append(h.getOptionValue("presolve")[1])
        assert h.getOptionValue("primal_feasibility_tolerance")[1] == 1e-9
        if len(modes) == 1:
            monkeypatch.setattr(
                h, "getInfo", lambda: SimpleNamespace(max_primal_infeasibility=2e-9)
            )
            raise st.OptimizationError("infeasible")
        return original(session)

    monkeypatch.setattr(_LinearSession, "solve", borderline)
    first = network.optimize(backend=backend)
    assert backend.last_run.method == "direct"
    assert backend.last_run.native_solves == 2
    assert backend.last_run.certificate.valid
    demand[0] = 7
    second = network.optimize(backend=backend)
    assert backend.last_run.method == "updated"
    assert backend.last_run.native_solves == 1
    assert backend.last_run.certificate is None
    assert modes == ["choose", "off", "choose"]
    assert second.objective == pytest.approx(first.objective + 20)


def test_near_feasible_retry_requires_an_independent_certificate(monkeypatch):
    backend = st.ScreenedHighsBackend()
    original = _LinearSession.solve

    def bad_prices(session):
        if session.h.getOptionValue("presolve")[1] != "off":
            monkeypatch.setattr(
                session.h, "getInfo", lambda: SimpleNamespace(max_primal_infeasibility=1e-8)
            )
            raise st.OptimizationError("infeasible")
        result = original(session)
        return replace(result, duals=tuple(0.0 for _ in result.duals))

    monkeypatch.setattr(_LinearSession, "solve", bad_prices)
    with pytest.raises(st.OptimizationError, match="invalid_solution"):
        dispatch([5]).optimize(backend=backend)
    assert backend._session is None


@pytest.mark.parametrize(("error", "status"), [(1e-3, "infeasible"), (1e-9, "limit")])
def test_full_solve_does_not_retry_clear_failures(monkeypatch, error, status):
    backend = st.ScreenedHighsBackend()

    def fail(session):
        monkeypatch.setattr(
            session.h, "getInfo", lambda: SimpleNamespace(max_primal_infeasibility=error)
        )
        raise st.OptimizationError(status)

    with patch.object(_LinearSession, "solve", autospec=True, side_effect=fail) as solve:
        with pytest.raises(st.OptimizationError, match=status):
            dispatch([5]).optimize(backend=backend)
        solve.assert_called_once()
    assert backend._session is None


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


def test_one_shot_assembly_cannot_reuse_a_models_basis_or_prepare_an_update():
    demand = [5]
    network = dispatch(demand)
    backend = st.ScreenedHighsBackend(min_columns=0)
    first = network.optimize(backend=backend)
    assert backend._session.h.getBasis().valid
    lp = assemble(first.model)
    prices = np.array(first.solution.duals)
    hint = Estimate(np.ones(3), np.ones(len(prices)), 1, 3, prices)
    with patch("stevfns.backends.screened.estimate", return_value=hint):
        single = backend._solve_once(lp)
    assert single.values == pytest.approx(first.solution.values)
    assert single.duals == pytest.approx(first.solution.duals)
    assert backend.last_run.certified_estimate_prices
    assert backend._session is backend._deferred is None
    demand[0] = 2
    assert network.optimize(backend=backend).objective == pytest.approx(23)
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
    # These prices exactly support the expensive restricted solution. They
    # violate the reduced cost of the omitted cheap column on the full LP.
    omit_cheap = Estimate(np.array([0.0, 1.0]), np.array([0.0]), 2, 1, np.array([9.0]))
    with patch("stevfns.backends.screened.estimate", return_value=omit_cheap):
        result = net.optimize(backend=backend)
    assert result.objective == pytest.approx(4)
    assert backend.last_run.method == "fallback"
    assert backend.last_run.native_solves > 1
    assert result.solution.solver == "highs"


@pytest.mark.parametrize("price", [2.0, 3.0, np.nan])
def test_only_certified_prices_can_defer_the_dual_solve(price):
    demand = [2]
    net = st.Network()
    x = st.State("x", lower=1, upper=8)
    net.add_process("source", cost=2 * x, outputs={"goods": x})
    net.add_process("load", inputs={"goods": st.Parameter(lambda t, s: demand[0])})
    # Trial prices include the artificial upper bound. The public solution
    # retains the single original balance price.
    hint = Estimate(np.ones(1), np.array([0.0, 2.0]), 2, 1, np.array([price, 0.0]))
    backend = st.ScreenedHighsBackend(min_columns=0)
    with patch("stevfns.backends.screened.estimate", return_value=hint):
        first = net.optimize(backend=backend)
    assert first.solution.duals == pytest.approx([2.0])
    assert first.objective == pytest.approx(4)
    assert backend.last_run.certificate.valid
    assert backend.last_run.certified_estimate_prices is (price == 2.0)
    assert backend.last_run.native_solves == (1 if price == 2 else 2)
    demand[0] = 6
    second = net.optimize(backend=backend)
    assert second.objective == pytest.approx(12)
    assert backend.last_run.method == "updated"
    assert backend.last_run.native_solves == (2 if price == 2 else 1)
    assert not backend.last_run.certified_estimate_prices
    demand[0] = 9
    with pytest.raises(st.OptimizationError, match="infeasible"):
        net.optimize(backend=backend)
    assert backend._session is None
    assert first.objective == pytest.approx(4)


@pytest.mark.parametrize("error", [-2e-5, 2e-5])
def test_correction_restores_bounds_and_preserves_the_first_result_on_update(error):
    demand = [2]
    net = st.Network()
    lot = st.State("lot", lower=1, upper=5)
    net.add_process("source", cost=2 * lot, outputs={"goods": lot})
    net.add_process("load", inputs={"goods": st.Parameter(lambda t, s: demand[0])})
    # Standard form subtracts 1 from the lot and adds an upper bound row.
    point = np.array([1 + error])
    hint = Estimate(np.ones(1), np.array([0.0, 3.0]), 2, 1, np.array([2.0, 0.0]), point)
    backend = st.ScreenedHighsBackend(min_columns=0)
    with patch("stevfns.backends.screened.estimate", return_value=hint):
        result = net.optimize(backend=backend)
    assert backend.last_run.corrected_estimate
    assert backend.last_run.certified_estimate_prices
    assert backend.last_run.native_solves == 1
    assert backend.last_run.certificate.valid
    assert result.solution.duals == pytest.approx([2])
    assert result.solution.values == pytest.approx([2], abs=1e-10)
    assert point[0] == 1 + error
    demand[0] = 4
    assert net.optimize(backend=backend).objective == pytest.approx(8)
    assert backend.last_run.method == "updated"
    assert not backend.last_run.corrected_estimate
    assert result.objective == pytest.approx(4)


@pytest.mark.parametrize(("length", "calls"), [(2, 2), (17, 13)])
def test_correction_adds_newly_disturbed_balances_and_limits_retries(length, calls):
    # The final demand is the only initial violation. Moving its supply
    # exposes one earlier balance at a time, each needing a new decision.
    net = st.Network()
    x = st.State("flow")
    net.add_process("source", cost=x, outputs={"item0": x})
    for i in range(1, length):
        net.add_process(f"link{i}", inputs={f"item{i - 1}": x}, outputs={f"item{i}": x})
    net.add_process("load", inputs={f"item{length - 1}": 4})
    direct = net.optimize(backend=st.HighsBackend())
    hint = Estimate(
        np.ones(length),
        np.zeros(length),
        1,
        length,
        np.asarray(direct.solution.duals),
        np.full(length, 4 - 2e-5),
    )
    backend = st.ScreenedHighsBackend(min_columns=0)
    with patch("stevfns.backends.screened.estimate", return_value=hint):
        result = net.optimize(backend=backend)
    assert backend.last_run.corrected_estimate
    assert backend.last_run.correction_rows == length
    assert backend.last_run.native_solves == calls
    assert backend.last_run.certificate.valid
    assert result.solution.values == pytest.approx(direct.solution.values, abs=1e-10)
    assert result.objective == pytest.approx(4)


@pytest.mark.parametrize("economic", [True, False])
def test_refined_point_must_certify_or_retry_the_original(economic):
    net = st.Network()
    x = st.State("supply")
    net.add_process("cheap", cost=x, outputs={"power": x})
    net.add_process("expensive", cost=9 * x, outputs={"power": x})
    net.add_process("load", inputs={"power": 4})
    # A balanced plan with unnecessary expensive dispatch must lose to
    # a valid correction of the earlier, less feasible point.
    point = np.array([4 - 1e-5, 0.0])
    refined = np.array([4 - 1e-6, 0.0 if economic else 1e-6])
    hint = Estimate(np.ones(2), np.zeros(1), 1, 2, np.ones(1), point, refined)
    backend = st.ScreenedHighsBackend(min_columns=0)
    with patch("stevfns.backends.screened.estimate", return_value=hint):
        result = net.optimize(backend=backend)
    assert backend.last_run.refined_estimate is economic
    assert backend.last_run.corrected_estimate
    assert backend.last_run.certificate.valid
    assert backend.last_run.native_solves == (1 if economic else 2)
    assert result.solution.values == pytest.approx([4, 0], abs=1e-10)
    np.testing.assert_array_equal(point, [4 - 1e-5, 0.0])


def test_correction_only_moves_variables_in_violated_rows():
    net = st.Network()
    x = st.State("flow")
    for resource in ("water", "heat", "electricity"):
        net.add_process(resource, cost=x, outputs={resource: x})
        net.add_process(f"load-{resource}", inputs={resource: 1})
    hint = Estimate(np.ones(3), np.zeros(3), 1, 3, np.ones(3), np.array([1, 1 + 2e-5, 1]))
    backend = st.ScreenedHighsBackend(min_columns=0)
    with patch("stevfns.backends.screened.estimate", return_value=hint):
        result = net.optimize(backend=backend)
    assert backend.last_run.corrected_estimate
    assert backend.last_run.correction_rows == 1
    assert backend.last_run.primal_columns == 1
    assert result.solution.values == pytest.approx([1, 1, 1])


def test_retry_moves_a_previously_screened_flow_and_reserves_iterations():
    net = st.Network()
    x = st.State("flow")
    net.add_process("supply", cost=x, outputs={"power": x})
    net.add_process("boiler", cost=x, outputs={"heat": x})
    net.add_process("load", inputs={"power": 4, "heat": 2})
    # The second column is below the first cutoff. The local correction
    # cannot restore both balances, but the wider one can.
    hint = Estimate(
        np.array([1.0, 1e-6]), np.zeros(2), 1, 2, np.ones(2), np.array([4 - 1e-5, 2 - 1e-5])
    )
    backend = st.ScreenedHighsBackend(min_columns=0)
    with (
        patch("stevfns.backends.screened.estimate", return_value=hint),
        patch.object(_Trials, "_minimize", autospec=True, side_effect=_Trials._minimize) as run,
    ):
        result = net.optimize(backend=backend)
    assert result.solution.values == pytest.approx((4, 2), abs=1e-10)
    assert backend.last_run.corrected_estimate
    assert backend.last_run.certificate.valid
    assert backend.last_run.native_solves == 2
    local, wider = run.call_args_list
    assert local.kwargs["pivot_limit"] == 1000
    assert not local.kwargs["tighter_primal"]
    assert 1000 <= wider.kwargs["pivot_limit"] <= 2000
    assert wider.kwargs["tighter_primal"]


@pytest.mark.parametrize("valid", [False, True])
def test_joint_prediction_requires_valid_prices_and_preserves_updates(valid):
    net = st.Network()
    x = st.State("supply")
    demand = [4.0]
    net.add_process("source", cost=2 * x, outputs={"power": x})
    net.add_process("load", inputs={"power": st.Parameter(lambda t, s: demand[0])})
    # Only one of the two estimates has valid marginal costs.
    point = np.array([4.0 - 1e-5])
    original = np.array([3.0 if valid else 2.0])
    predicted = np.array([2.0 if valid else 3.0])
    hint = Estimate(
        np.ones(1),
        np.zeros(1),
        1,
        1,
        original,
        point,
        refined_pair=(np.array([4.0 + 1e-5]), predicted),
    )
    backend = st.ScreenedHighsBackend(min_columns=0, factorization="pardiso")
    with patch("stevfns.backends.screened.estimate", return_value=hint) as estimator:
        result = net.optimize(backend=backend)
    estimator.assert_called_once()
    assert not backend.last_run.rescale_attempted
    assert result.objective == pytest.approx(8)
    assert result.solution.duals == pytest.approx([2])
    assert backend.last_run.certificate.valid
    assert backend.last_run.refined_prices is valid
    assert backend.last_run.refined_estimate is valid
    demand[0] = 5
    assert net.optimize(backend=backend).objective == pytest.approx(10)
    assert backend.last_run.method == "updated"
    assert not backend.last_run.refined_prices
    assert not backend.last_run.rescale_attempted
    assert result.objective == pytest.approx(8)


@pytest.mark.parametrize(
    "proposal", ["point", "refined", "pair", "invalid", "missing", "error"]
)
def test_rescaled_estimate_restores_primal_units_and_keeps_the_original_lp(proposal):
    from scipy import sparse

    # The lower bound shifts demand from five to four. The upper bound
    # becomes a cap of six. Both right-hand sides must scale together.
    lp = LinearProgram(
        np.array([1.0, 2.0]),
        sparse.csr_matrix([[1.0, 1.0]]),
        np.array([5.0]),
        [0],
        [],
        np.array([[1.0, 7.0], [0.0, np.inf]]),
        None,
    )
    prices = np.array([-1.0, 0.0])
    point = np.array([4.0 - 1e-5, 1e-5])
    # The initial point is feasible but spends money on the expensive
    # generator. Even a zero correction must pass the cost check.
    first = Estimate(np.ones(2), np.ones(2), 2, 3, prices, point, refined_pair=(point, prices))
    optimum = np.array([64.0, 0.0])
    retry = replace(first, point=16 * point, refined_pair=None)
    if proposal == "point":
        retry = replace(retry, point=optimum)
    elif proposal == "refined":
        retry = replace(retry, refined_point=optimum)
    elif proposal == "pair":
        retry = replace(retry, refined_pair=(optimum, prices))
    elif proposal == "invalid":
        retry = replace(retry, point=optimum, prices=16 * prices)
    elif proposal == "missing":
        retry = None
    else:
        retry = RuntimeError("factorization failed")
    backend = st.ScreenedHighsBackend(min_columns=0, factorization="pardiso")
    with patch("stevfns.backends.screened.estimate", side_effect=[first, retry]) as estimate:
        result = backend._solve_once(lp)
    original, scaled = estimate.call_args_list
    assert original.args[1] == pytest.approx([4, 6])
    assert scaled.args[1] == pytest.approx([64, 96])
    assert scaled.args[2] == pytest.approx([1, 2])
    assert lp.rhs == pytest.approx([5])
    assert result.values == pytest.approx([5, 0])
    assert result.duals == pytest.approx([-1])
    stats = backend.last_run
    assert stats.rescale_attempted
    assert stats.certificate.valid
    assert stats.corrected_estimate == (proposal in {"point", "refined", "pair"})
    assert stats.refined_estimate == (proposal in {"refined", "pair"})
    assert stats.refined_prices == (proposal == "pair")


def test_large_problem_reserves_enough_iterations_to_finish_a_wider_correction():
    from scipy import sparse

    # One pivot per missing unit. The first attempt runs out of pivots
    # one row from completion. The wider retry must start from scratch.
    n, m = 250_000, 1001
    lp = LinearProgram(
        np.zeros(n),
        sparse.eye(m, n, format="csr"),
        np.ones(m),
        list(range(m)),
        [],
        np.broadcast_to([0.0, np.inf], (n, 2)),
        None,
    )
    point = np.zeros(n)
    point[:m] = 1 - 1e-6
    hint = Estimate(point.copy(), np.zeros(m), 1, m, np.zeros(m), point)
    backend = st.ScreenedHighsBackend(min_columns=0)
    with patch("stevfns.backends.screened.estimate", return_value=hint):
        result = backend._solve_once(lp)
    assert backend.last_run.corrected_estimate
    assert backend.last_run.native_solves == 2
    assert backend.last_run.certificate.valid
    assert result.values[:m] == pytest.approx(np.ones(m), abs=1e-10)
    assert not any(result.values[m:])


@pytest.mark.parametrize("demand", [0.0, 7.0])
def test_trim_zero_cost_installations_down_to_required_peak(demand):
    from scipy.sparse import csr_matrix

    # Paid shipment, installation, stock, free peak. Installing excess
    # stock changes no cost but the shipment still needs enough capacity.
    lp = LinearProgram(
        np.array([2.0, 0.0, 0.0, 0.0]),
        csr_matrix([[-1.0, 0, 0, 0], [0, -1, 1, 0], [0, 0, -1, 1], [1, 0, 0, -1]]),
        np.array([-demand, 0.0, 0.0, 0.0]),
        [1],
        [0, 2, 3],
        np.array([[0.0, np.inf]] * 3 + [[-np.inf, np.inf]]),
        None,
    )
    point = np.array([demand, 100.0, 100.0, 90.0])
    prices = np.array([2.0, 0.0, 0.0, 0.0])
    hint = Estimate(np.ones(4), np.zeros(4), 1, 4, prices, point)
    backend = st.ScreenedHighsBackend(min_columns=0)
    with patch("stevfns.backends.screened.estimate", return_value=hint):
        solution = backend._solve_once(lp)
    assert backend.last_run.corrected_estimate
    assert backend.last_run.trimmed_columns == 3
    assert backend.last_run.native_solves == 2
    assert backend.last_run.certificate.valid
    assert solution.values == pytest.approx([demand] * 4)
    assert solution.duals == pytest.approx(prices)
    assert point.tolist() == [demand, 100.0, 100.0, 90.0]


@pytest.mark.parametrize("overstep", ["rounding", "large"])
def test_trim_shortens_the_whole_direction_only_for_roundoff(monkeypatch, overstep):
    from scipy.sparse import csr_matrix

    stock = 45_430.5219103086
    lp = LinearProgram(
        np.zeros(2),
        csr_matrix([[1.0, -1.0]]),
        np.zeros(1),
        [0],
        [],
        np.array([[0.0, np.inf]] * 2),
        None,
    )
    point = np.full(2, stock)
    hint = Estimate(np.ones(2), np.zeros(1), 1, 1, np.zeros(1), point)
    backend = st.ScreenedHighsBackend(min_columns=0)
    minimize = _Trials._minimize

    def solve(self, matrix, cost, *args, **kwargs):
        if np.all(cost < 0):
            extra = np.nextafter(stock, np.inf) if overstep == "rounding" else stock + 1e-4
            return np.array([extra, stock])
        return minimize(self, matrix, cost, *args, **kwargs)

    monkeypatch.setattr(_Trials, "_minimize", solve)
    with patch("stevfns.backends.screened.estimate", return_value=hint):
        solution = backend._solve_once(lp)
    assert backend.last_run.certificate.valid
    if overstep == "rounding":
        assert backend.last_run.trimmed_columns == 2
        first, second = solution.values
        assert 0 <= first <= second < 1e-9
        assert second > 0
    else:
        assert backend.last_run.trimmed_columns == 0
        assert solution.values == pytest.approx(point)


def test_trim_handles_free_reflected_boxed_fixed_and_shifted_columns():
    from scipy.sparse import csr_matrix

    inf = np.inf
    bounds = np.array(
        [
            [1, inf],
            [-inf, -3],
            [-inf, inf],
            [-10, inf],
            [-inf, 10],
            [-3, 3],
            [4, 4],
            [-10, inf],
            [-inf, 10],
            [0, inf],
        ]
    )
    # Only a true zero cost qualifies, even for a tiny coefficient.
    lp = LinearProgram(
        np.array([0.0] * 9 + [1e-12]),
        csr_matrix(([1.0], ([0], [5])), shape=(1, 10)),
        np.array([3.0]),
        [],
        [0],
        bounds,
        None,
    )
    # Reflected and shifted values in standard form. The bounded
    # coordinate has a cap row. Fixed coordinates are omitted.
    point = np.array([8.0, 2.0, -9.0, 8.0, 8.0, 5.0, 13.0, 14.0, 1.0])
    hint = Estimate(np.ones(9), np.zeros(2), 1, 2, np.zeros(2), point)
    backend = st.ScreenedHighsBackend(min_columns=0)
    with patch("stevfns.backends.screened.estimate", return_value=hint):
        solution = backend._solve_once(lp)
    assert backend.last_run.certificate.valid
    assert backend.last_run.trimmed_columns == 5
    assert solution.values == pytest.approx([1, -3, 0, -2, 2, 2, 4, 0, 0, 1])


def test_trim_preserves_bounded_alternate_optima_even_with_zero_prices():
    from scipy.sparse import csr_matrix

    # Neither row alone blocks reducing the two values to zero, but
    # -u + 2v <= 0 and 2u - v <= 0 admit no nonzero positive ray.
    lp = LinearProgram(
        np.zeros(2),
        csr_matrix([[-1.0, 2.0], [2.0, -1.0]]),
        np.full(2, 2.0),
        [],
        [0, 1],
        np.array([[0.0, np.inf]] * 2),
        None,
    )
    hint = Estimate(np.ones(2), np.zeros(2), 1, 2, np.zeros(2), np.ones(2))
    backend = st.ScreenedHighsBackend(min_columns=0)
    with patch("stevfns.backends.screened.estimate", return_value=hint):
        solution = backend._solve_once(lp)
    assert backend.last_run.trimmed_columns == 0
    assert backend.last_run.native_solves == 2
    assert backend.last_run.certificate.valid
    assert solution.values == pytest.approx([1, 1])


@pytest.mark.parametrize("trial", ["success", "skip", "error", "infeasible", "wrong_cost"])
def test_secondary_plan_requires_a_certificate_and_reoptimizes_on_update(trial):
    demand = [2]
    network = st.Network()
    sent = st.State("sent")
    stock = st.State("stock")
    network.add_process("link", cost=sent, limits=[sent - stock], outputs={"power": sent})
    network.add_process("load", inputs={"power": st.Parameter(lambda t, s: demand[0])})
    point = np.array([2.0, 9.0])
    hint = Estimate(np.ones(2), np.zeros(2), 1, 2, np.array([0.0, 1.0]), point)
    secondary = {
        "success": _Trials._trim,
        "skip": lambda *_: None,
        "error": RuntimeError("secondary solve failed"),
        "infeasible": lambda *_: np.array([2.0, 1.0]),
        "wrong_cost": lambda *_: np.array([3.0, 3.0]),
    }[trial]
    backend = st.ScreenedHighsBackend(min_columns=0)
    with (
        patch("stevfns.backends.screened.estimate", return_value=hint),
        patch.object(_Trials, "_trim", autospec=True, side_effect=secondary) as attempted,
    ):
        first = network.optimize(backend=backend)
    attempted.assert_called_once()
    assert backend.last_run.trimmed_columns == int(trial == "success")
    assert backend.last_run.certificate.valid
    expected = [2, 2] if trial == "success" else [2, 9]
    assert first.solution.values == pytest.approx(expected)
    assert backend._deferred[1] == pytest.approx(expected)
    demand[0] = 12
    second = network.optimize(backend=backend)
    assert backend.last_run.method == "updated"
    assert backend.last_run.trimmed_columns == 0
    assert second.objective == pytest.approx(12)
    assert first.objective == pytest.approx(2)
    assert first.solution.values == pytest.approx(expected)


def test_closest_feasible_correction_can_be_suboptimal_on_the_real_objective():
    net = st.Network()
    x = st.State("power")
    net.add_process("cheap", cost=x, outputs={"power": x})
    net.add_process("expensive", cost=9 * x, outputs={"power": x})
    net.add_process("load", inputs={"power": 4})
    # The zero correction is feasible, but leaves positive output on a
    # column with strictly positive reduced cost. Retry the economic LP.
    hint = Estimate(
        np.array([1.0, 0.0]), np.zeros(1), 1, 1, np.ones(1), np.array([4 - 1e-6, 1e-6])
    )
    backend = st.ScreenedHighsBackend(min_columns=0)
    with patch("stevfns.backends.screened.estimate", return_value=hint):
        result = net.optimize(backend=backend)
    assert backend.last_run.native_solves == 2
    assert not backend.last_run.corrected_estimate
    assert backend.last_run.certificate.valid
    assert result.solution.values == pytest.approx([4, 0], abs=1e-10)


def test_failed_basis_preparation_still_reoptimizes_the_updated_lp():
    demand = [5]
    network = dispatch(demand)
    direct = network.optimize(backend=st.HighsBackend())
    prices = np.array(direct.solution.duals)
    hint = Estimate(np.ones(3), np.ones(len(prices)), 1, 3, prices)
    backend = st.ScreenedHighsBackend(min_columns=0)
    with patch("stevfns.backends.screened.estimate", return_value=hint):
        first = network.optimize(backend=backend)
    assert backend.last_run.certified_estimate_prices
    demand[0] = 2
    with patch("stevfns.backends.screened._Trials._minimize", return_value=None) as rejected:
        second = network.optimize(backend=backend)
    assert rejected.called
    assert backend.last_run.method == "updated"
    assert first.objective == pytest.approx(46)
    assert second.objective == pytest.approx(23)
    assert second.solution.duals[-1] == pytest.approx(3)


def test_wider_retry_recovers_a_small_positive_column_before_fallback():
    net = st.Network()
    x = st.State("power")
    net.add_process("source", cost=x, outputs={"power": x})
    net.add_process("load", inputs={"power": 4})
    hint = Estimate(np.array([1e-9]), np.zeros(1), 1, 1, np.ones(1))
    backend = st.ScreenedHighsBackend(min_columns=0)
    with patch("stevfns.backends.screened.estimate", return_value=hint):
        result = net.optimize(backend=backend)
    assert result.objective == pytest.approx(4)
    assert backend.last_run.certified_estimate_prices
    assert backend.last_run.method == "screened"


def test_wider_retry_releases_false_bindings_and_preserves_the_actual_limits():
    x = st.State("x")
    net = st.Network()
    net.add_process("supply", cost=x, limits=[x - 3, 2 - x])
    direct = net.optimize(backend=st.HighsBackend())
    # The hint has correctly selected x but cannot be right about both
    # inequalities binding. Both still matter after dropping the guess.
    hint = Estimate(np.ones(1), np.zeros(2), 1, 1, np.array(direct.solution.duals))
    backend = st.ScreenedHighsBackend(min_columns=0)
    with patch("stevfns.backends.screened.estimate", return_value=hint):
        result = net.optimize(backend=backend)
    assert result.objective == direct.objective == pytest.approx(2)
    assert backend.last_run.method == "screened"
    assert backend.last_run.certificate.valid
    assert backend.last_run.native_solves == 3


def test_pardiso_prices_and_repeated_updates_match_direct_highs():
    pytest.importorskip("pydiso")
    demand = [5]
    net = dispatch(demand)
    backend = st.ScreenedHighsBackend(min_columns=0, factorization="pardiso")
    for i, quantity in enumerate([5, 2, 7]):
        demand[0] = quantity
        result = net.optimize(backend=backend)
        reference = net.optimize(backend=st.HighsBackend())
        assert result.objective == pytest.approx(reference.objective)
        assert result.solution.values == pytest.approx(reference.solution.values)
        assert result.solution.duals == pytest.approx(reference.solution.duals, abs=1e-7)
        assert backend.last_run.method == ("screened" if i == 0 else "updated")
        if i == 0:
            assert backend.last_run.certificate.valid
            assert backend.last_run.native_solves == 1
        else:
            assert backend._session.h.getBasis().valid


def test_pardiso_numerical_failure_uses_the_full_lp():
    module = pytest.importorskip("pydiso.mkl_solver")
    backend = st.ScreenedHighsBackend(min_columns=0, factorization="pardiso")
    with patch.object(module, "MKLPardisoSolver", side_effect=module.PardisoError("singular")):
        result = dispatch([5]).optimize(backend=backend)
    assert result.objective == pytest.approx(46)
    assert backend.last_run.method == "fallback"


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
    with pytest.raises(ValueError, match="factorization"):
        st.ScreenedHighsBackend(factorization="unknown")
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


@pytest.mark.parametrize("correction", [False, True])
def test_signed_bounds_recover_values_prices_and_update_basis(correction):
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
    if correction:
        # Lot has a cap, returns are reflected, contract is fixed and the
        # free delivery column must move even with a zero activity hint.
        hint = Estimate(
            np.array([1.0, 0.0, 1.0, 0.0]),
            np.zeros(3),
            2,
            1,
            np.array([6.0, 7.0, 4.0]),
            np.array([7.0, 0.0, 7.0, 9.25 + 1e-6]),
        )
        with patch("stevfns.backends.screened.estimate", return_value=hint):
            first = net.optimize(backend=backend)
    else:
        first = net.optimize(backend=backend)
    assert backend.last_run.method == "screened"
    assert backend.last_run.certificate.valid
    assert backend.last_run.corrected_estimate is correction
    if not correction:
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
