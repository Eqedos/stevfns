import math

import pytest

import stevfns as st


class Fixed:
    def __init__(self, *values, duals=None):
        self.values = values
        self.duals = duals

    def solve(self, model):
        return st.Solution(self.values, "fixed", self.duals)


def test_backend_protocol_and_tables():
    n = st.Network(scenarios={"a": 0.2, "b": 0.8})
    n.add_resource("food", balance="curtail")
    x = st.State("kg", shared=True)
    n.add_process("supply", outputs={"food": st.Arrow(x, delay=1)}, cost=3 * x)
    n.add_process(
        "shop", times=[1], inputs={"food": st.Parameter(lambda t, s: 2 if s == "a" else 4)}
    )
    result = n.optimize(backend=Fixed(4, duals=(0, 3)))
    assert result.objective == pytest.approx(12)
    assert result.max_violation == 0
    assert result.states["value"].tolist() == [4, 4]
    assert result.process_costs["supply"] == pytest.approx(12)
    assert result.flows.loc[("a", "supply", 0, "output", "food"), "resource_time"] == 1
    assert result.balances.loc[("a", "food", 1), "curtailment"] == 2
    assert result.balances.loc[("b", "food", 1), "dual"] == 3


@pytest.mark.parametrize("values", [(), (0, 1), (math.nan,), (0.2,), (2,), (-1,)])
def test_invalid_solver_output(values):
    n = st.Network()
    n.add_process("plant", cost=st.State("on", kind="binary"))
    with pytest.raises(st.OptimizationError, match="invalid_solution"):
        n.optimize(backend=Fixed(*values))


def test_verification_and_tolerance():
    n = st.Network()
    n.add_process("test", inputs={"apples": 1e-7})
    result = n.optimize(backend=Fixed())
    assert result.states.empty
    assert result.max_violation == pytest.approx(1e-7)
    assert math.isnan(result.balances["dual"].iloc[0])
    with pytest.raises(st.OptimizationError, match="apples"):
        n.optimize(backend=Fixed(), tolerance=1e-9)
    with pytest.raises(st.OptimizationError, match="dual"):
        n.optimize(backend=Fixed(duals=()))
    with pytest.raises(ValueError, match="negative"):
        n.optimize(backend=Fixed(), tolerance=-1)


def test_empty_tables():
    n = st.Network()
    n.add_process("fixed", cost=3)
    result = n.optimize(backend=Fixed())
    assert result.balances.empty
    assert result.flows.empty
    assert result.objective == 3
