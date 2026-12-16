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
