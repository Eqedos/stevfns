import math

import pytest

import stevfns as st


def test_rules_reference_named_states():
    x = st.State("input", upper=3)
    y = st.State("units", kind="integer")
    price = st.Parameter(lambda t, s: 5)
    rule = st.maximum(abs(x - 2 * y) ** 2 / 3, 1 - st.sqrt(x)) + price
    assert [v.name for v in rule.leaves() if isinstance(v, st.State)] == [
        "input",
        "units",
        "input",
    ]
    assert list(rule.leaves())[-1] is price
    with pytest.raises(TypeError, match="truth value"):
        bool(rule)


def test_bounds_and_domains():
    assert st.State("on", kind="binary").upper == 1
    assert st.State("on", lower=1, kind="binary").lower == 1
    assert st.State("free", lower=-math.inf).upper == math.inf
    with pytest.raises(ValueError, match="No integer"):
        st.State("n", 0.2, 0.8, kind="integer")
    with pytest.raises(ValueError, match="Empty bounds"):
        st.State("n", 2, 1)
    with pytest.raises(ValueError, match="Empty bounds"):
        st.State("n", 2, kind="binary")
    with pytest.raises(ValueError, match="Unknown"):
        st.State("n", kind="count")
    with pytest.raises(TypeError, match="boolean"):
        st.State("n", shared=1)


def test_invalid_rules_fail_early():
    with pytest.raises(ValueError, match="nonempty"):
        st.State(" ")
    with pytest.raises(ValueError, match="finite"):
        st.State("x", upper=math.nan)
    with pytest.raises(TypeError, match="real number"):
        st.State("x") + "y"
    with pytest.raises(TypeError, match="function"):
        st.Parameter(1)
    with pytest.raises(ValueError, match="square"):
        st.State("x") ** 3
