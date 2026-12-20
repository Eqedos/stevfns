from importlib.util import find_spec
from pathlib import Path
from runpy import run_path

import pytest

import stevfns as st


@pytest.mark.parametrize(
    ("example", "cost", "message"),
    [
        ("apple_press", 32.0, "Total cost = $32.00"),
        ("convex_dispatch", 24.0, "Fuel cost = 24.00"),
        ("capacity_expansion", 18.25, "Expected cost = 18.25"),
        pytest.param(
            "order_fulfillment",
            560.0,
            "Fulfilment cost = $560.00",
            marks=pytest.mark.skipif(find_spec("highspy") is None, reason="Optional highspy"),
        ),
    ],
)
def test_examples(example, cost, message, capsys):
    path = Path(__file__).parents[1] / "examples" / f"{example}.py"
    result = run_path(str(path), run_name="__main__")["result"]
    assert isinstance(result, st.Result)
    assert result.objective == pytest.approx(cost)
    assert message in capsys.readouterr().out
    if example == "apple_press":
        assert result.balances["curtailment"].sum() == pytest.approx(32)
    if example == "order_fulfillment":
        assert result.solution.values == pytest.approx([40, 65, 80, 0, 0, 15])
        assert st.CVXPYBackend().solve(result.model).values == pytest.approx(
            result.solution.values, abs=1e-5
        )
    if example == "capacity_expansion":
        assert result.process_costs["Build"] == pytest.approx(6)
        assert result.states.loc[("high", "Imports", 2, "purchases"), "value"] == pytest.approx(
            4
        )
