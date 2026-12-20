import pytest

import stevfns as st
from stevfns.model import evaluate


def test_shared_columns_and_recourse():
    n = st.Network([5, 6], scenarios={"wet": 0.25, "dry": 0.75})
    build = st.State("build", upper=1, shared=True)
    buy = st.State("buy")
    price = st.Parameter(lambda t, s: 2 if s == "wet" else 4)
    n.add_process(
        "plant", outputs={"power": buy}, cost=3 * build + price * buy, limits=[buy - 10 * build]
    )
    model = n.compile()
    assert len(model.variables) == 6
    cols = model.columns
    assert cols["wet", "plant", 5, "build"] == cols["dry", "plant", 5, "build"]
    assert cols["wet", "plant", 5, "build"] != cols["wet", "plant", 6, "build"]
    assert cols["wet", "plant", 5, "buy"] != cols["dry", "plant", 5, "buy"]
    assert model.objective([1] * 6) == pytest.approx(2 * (3 + 0.25 * 2 + 0.75 * 4))
    assert [row.residual([1] * 6) for row in model.rows] == [-9, -9, -1, -1] * 2


def test_parameter_evaluated_once_per_occurrence_and_scenario():
    seen = []

    def measurement(t, scenario):
        seen.append((t, scenario))
        return 2

    n = st.Network([0, 1])
    z = st.Parameter(measurement)
    n.add_process("a", outputs={"x": z, "y": z * z}, cost=z + z)
    model = n.compile()
    assert seen == [(0, "base"), (1, "base")]
    assert model.objective([]) == 8
    assert [evaluate(flow.rule, []) for flow in model.flows] == [2, 4, 2, 4]


def test_repeated_rule_shares_data_only_within_one_occurrence():
    seen = []

    def read(time, scenario):
        seen.append((time, scenario))
        return len(seen)

    x = st.State("dispatch")
    flow = x + st.Parameter(read)
    plant = st.Process("plant", cost=x, outputs={"power": flow, "heat": flow})
    network = st.Network([0, 1], scenarios={"low": 0.5, "high": 0.5})
    network.add("a", plant)
    network.add("b", plant)
    assert not seen
    first = network.compile()
    second = network.compile()
    assert seen == [(t, s) for s in ("low", "high") for t in (0, 1, 0, 1)] * 2
    values = [10 * i for i in range(8)]
    for model, start in ((first, 1), (second, 9)):
        expected = [x + reading for reading, x in enumerate(values, start) for _ in range(2)]
        assert [evaluate(f.rule, values) for f in model.flows] == expected
        assert model.objective(values) == sum(values) / 2


def test_resource_rows_use_resource_time_and_out_minus_in():
    n = st.Network()
    n.add_resource("stock", balance="curtail")
    n.add_process("ship", outputs={"stock": st.Arrow(5, 2)})
    n.add_process("sell", inputs={"stock": 2}, times=[1, 2])
    rows = n.compile().rows
    assert {row.key: row.residual([]) for row in rows} == {
        ("base", "stock", 2): -3,
        ("base", "stock", 1): 2,
    }
    assert {r.kind for r in rows} == {"curtail"}


def test_invalid_input_includes_node_context():
    n = st.Network()
    with pytest.raises(ValueError, match="at least one"):
        n.compile()
    n.add_process("demand", inputs={"food": st.Parameter(lambda t, s: {}[t])})
    with pytest.raises(ValueError, match=r"base.*demand.*0"):
        n.compile()


def test_evaluate_nonlinear_rules():
    n = st.Network()
    x = st.State("x")
    n.add_process("a", cost=st.maximum(abs(x - 8), st.sqrt(x)) + x * x)
    model = n.compile()
    assert model.objective([4]) == 20
    assert model.objective([9]) == 84
    with pytest.raises(TypeError, match="compiled"):
        evaluate(x, [4])


def test_compiled_unary_and_binary_parameter_expressions():
    n = st.Network([0, 1])
    price = st.Parameter(lambda t, s: 4 + t)
    x = st.State("x")
    n.add_process(
        "plant",
        outputs={"power": x * x},
        cost=st.maximum(st.sqrt(price**2), abs(x - price)),
    )
    model = n.compile()
    assert model.objective([1, 12]) == 11
    assert [row.residual([1, 12]) for row in model.rows] == [-1, -144]
    assert [evaluate(flow.rule, [1, 12]) for flow in model.flows] == [1, 144]


def test_recompile_rebinds_shared_parameters_and_preserves_old_snapshots():
    current = {"low": 2, "high": 5}
    seen = []

    def measure(t, s):
        seen.append((t, s))
        return current[s] + t

    n = st.Network([0, 1], scenarios={"low": 0.25, "high": 0.75})
    x = st.State("x", shared=True)
    y = st.State("y")
    z = st.Parameter(measure)
    n.add_process(
        "plant",
        cost=z * x + y,
        inputs={"fuel": y + z},
        outputs={"power": st.Arrow(z * x, 1)},
        limits=[y - z],
    )
    n.add_process("load", inputs={"power": z}, times=[1, 2])
    first = n.compile()
    first_calls = seen.copy()
    assert len(first_calls) == 8
    values = [1.0] * 6
    old_rows = [r.residual(values) for r in first.rows]
    current.update(low=8, high=11)
    second = n.compile()
    assert seen == first_calls * 2
    assert first.columns == second.columns
    assert len(second.variables) == 6
    assert second.objective(values) - first.objective(values) == 12
    assert [r.residual(values) for r in first.rows] == old_rows
    for previous, row in zip(old_rows, second.rows, strict=True):
        if row.kind == "limit":
            assert row.residual(values) == previous - 6
        elif row.key[1] == "fuel":
            assert row.residual(values) == previous + 6
        else:
            # One delayed dynamic supply and a dynamic withdrawal share this row.
            assert row.residual(values) == previous == 1
    for before, after in zip(first.flows, second.flows, strict=True):
        assert evaluate(after.rule, values) - evaluate(before.rule, values) == 6
    del current["high"]
    with pytest.raises(ValueError, match=r"high.*plant"):
        n.compile()
    current["high"] = 11
    assert n.compile() == second


def test_static_recompile_after_canvas_edits():
    n = st.Network()
    n.add_resource("supply", kind="power")
    n.add_resource("load", kind="power")
    n.add_process("plant", outputs={"supply": st.State("x")})
    before = n.compile()
    n.add_process("city", inputs={"load": 2})
    assert len(n.compile().rows) == 2
    n.merge_resources("supply", "load")
    merged = n.compile()
    assert merged.rows[0].residual([3]) == -1
    n.set_balance("supply", "curtail", times=[0])
    assert n.compile().rows[0].kind == "curtail"
    n.set_balance("supply", "conserve")
    assert n.compile() == merged
    assert before.rows[0].residual([3]) == -3
