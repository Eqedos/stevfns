"""Press apples delivered one hour after harvest. The press costs $32."""

import stevfns as st


def build() -> st.Network:
    """Build a two-hour orchard, press and juice order."""
    n = st.Network(snapshots=st.schedule(start=8, period=1, count=2))
    harvest = st.State("harvest", upper=120)
    n.add_process("Orchard", outputs={"Apples": st.Arrow(harvest, delay=1)})

    kg = st.State("kg", upper=100)
    press = st.Process(
        "Apple press",
        inputs={"Apples": kg},
        outputs={"Juice": 0.8 * kg, "Pulp": 0.2 * kg},
        cost=0.20 * kg,
    )
    n.add("Press", press, times=[9, 10], connections={"Apples": "Press apples"})
    n.merge_resources("Apples", "Press apples")
    n.set_balance("Pulp", "curtail")

    orders: dict[st.Time, float] = {9: 80, 10: 48}
    n.add_process(
        "Orders", inputs={"Juice": st.Parameter(lambda t, s: orders[t])}, times=orders
    )
    return n


if __name__ == "__main__":
    network = build()
    result = network.optimize()
    print(result.states)
    print(result.balances)
    print(f"Total cost = ${result.objective:.2f}")
