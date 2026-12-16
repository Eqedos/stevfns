"""One investment now, then dispatch and imports in two demand scenarios."""

import stevfns as st


def build() -> st.Network:
    """Build once at time zero and make capacity available in both hours."""
    n = st.Network([1, 2], scenarios={"low": 0.75, "high": 0.25})
    units = st.State("units", upper=3, kind="integer", shared=True)
    investment = st.Process(
        "Expansion",
        outputs={f"hour {i}": st.Arrow(5 * units, delay=i) for i in (1, 2)},
        cost=6 * units,
    )
    n.add_resource("Capacity", balance="curtail")
    n.add(
        "Build",
        investment,
        times=[0],
        connections={"hour 1": "Capacity", "hour 2": "Capacity"},
    )

    output = st.State("output")
    n.add_process("Plant", inputs={"Capacity": output}, outputs={"Power": output}, cost=output)
    purchases = st.State("purchases")
    n.add_process("Imports", outputs={"Power": purchases}, cost=4 * purchases)
    demand = st.Parameter(lambda t, s: 9 if t == 2 and s == "high" else 4)
    n.add_process("Demand", inputs={"Power": demand})
    return n


if __name__ == "__main__":
    result = build().optimize(backend=st.SciPyBackend())
    print(result.states)
    print(result.process_costs)
    print(f"Expected cost = {result.objective:.2f}")
