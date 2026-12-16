from datetime import datetime

import pytest

import stevfns as st


def test_apple_press_merge_joins_only_matching_times():
    n = st.Network([8, 9])
    kg = st.State("kg", upper=100)
    press = st.Process("press", inputs={"apples": kg}, outputs={"juice": 0.8 * kg})
    n.add_process("orchard", outputs={"apples": st.Arrow(kg, delay=1)})
    n.add("press", press, connections={"apples": "local apples"})
    assert n.resources["local apples"].kind == "apples"
    assert n.resources["local apples"].location != n.resources["apples"].location
    before = n.expand()
    assert len(before.resource_nodes) == 6
    n.merge_resources("apples", "local apples")
    graph = n.expand()
    assert len(graph.process_nodes) == 4
    assert len(graph.edges) == 6
    assert len(graph.resource_nodes) == 5
    assert ("apples", 10) in graph.resource_nodes
    assert ("local apples", 9) in before.resource_nodes
    assert [e.process for e in graph.edges if e.resource == ("apples", 9)] == [
        ("orchard", 8),
        ("press", 9),
    ]


def test_resource_can_be_both_input_and_output():
    n = st.Network()
    n.add_process("carry", inputs={"a": 1}, outputs={"a": st.Arrow(1, 1)})
    assert set(n.expand().resource_nodes) == {("a", 0), ("a", 1)}
    assert list(n.processes) == ["carry"]


def test_invalid_merge_is_atomic():
    n = st.Network()
    n.add_resource("a", kind="fruit")
    n.add_resource("b", kind="fruit")
    n.add_process("supply", outputs={"b": 1})
    n.add_process("shop", inputs={"a": 1, "b": 2})
    with pytest.raises(ValueError, match="Duplicate arrow"):
        n.merge_resources("a", "b")
    assert n.processes["supply"].connections["b"] == "b"
    n.add_resource("c", kind="fruit", balance="curtail")
    with pytest.raises(ValueError, match="same kind"):
        n.merge_resources("a", "c")
    with pytest.raises(ValueError, match="different"):
        n.merge_resources("a", "a")
    assert set(n.resources) == {"a", "b", "c"}


def test_validation_before_changes():
    n = st.Network()
    with pytest.raises(ValueError, match="balance"):
        n.add_resource("r", balance="free")
    with pytest.raises(ValueError, match="Unknown process ports"):
        n.add("x", st.Process("x", inputs={"a": 1}), connections={"b": "c"})
    with pytest.raises(TypeError, match="same time"):
        n.add_process("x", times=[datetime(2025, 1, 1)])
    with pytest.raises(ValueError, match="unique"):
        n.add_process("x", times=[1, 1])
    assert not n.resources
    assert not n.processes
    n.add_process("x", inputs={"r": 1})
    with pytest.raises(ValueError, match="already exists"):
        n.add_process("x")
    with pytest.raises(ValueError, match="already exists"):
        n.add_resource("r")
    with pytest.raises(TypeError, match="mix"):
        st.Network([1, datetime(2025, 1, 1)])


def test_probabilities():
    assert st.Network().scenarios == {"base": 1.0}
    with pytest.raises(ValueError, match="positive"):
        st.Network(scenarios={"a": 1, "b": 0})
    with pytest.raises(ValueError, match="sum"):
        st.Network(scenarios={"a": 0.3, "b": 0.3})


def test_boundary_rule_uses_resource_time_and_resets():
    n = st.Network([0, 1])
    n.add_process("delivery", outputs={"stock": st.Arrow(2, 1)})
    n.add_process("load", inputs={"stock": 2}, times=[1])
    n.set_balance("stock", "curtail", times=[2])
    result = n.optimize()
    assert result.balances["rule"].tolist() == ["conserve", "curtail"]
    assert result.balances["curtailment"].tolist() == [0, 2]
    n.set_balance("stock", "conserve", times=[2])
    assert not n.resources["stock"].overrides
    with pytest.raises(st.OptimizationError, match="stock"):
        n.optimize()
    n.set_balance("stock", "curtail")
    assert n.resources["stock"].balance_at(1) == "curtail"
    with pytest.raises(TypeError, match="Resource times"):
        n.set_balance("stock", "conserve", times=[datetime(2025, 1, 1)])
