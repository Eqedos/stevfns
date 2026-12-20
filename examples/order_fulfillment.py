"""Order supplies a day ahead, with tiered rates and an express alternative.

Run with uv run --locked --extra screened python examples/order_fulfillment.py
"""

import stevfns as st


def build(days: int = 3) -> st.Network:
    """Fulfil daily orders with a regular supplier and same-day deliveries."""
    arrivals = st.schedule(1, 1, days)
    n = st.Network(snapshots=arrivals)
    quantity = st.State("quantity", upper=80)
    # The first 50 units cost $2 each, then $3. The supplier also charges
    # $0.50 per unit above or below the agreed daily volume of 55.
    rates = st.maximum(2 * quantity, 3 * quantity - 50)
    n.add_process(
        "Regular",
        outputs={"Goods": st.Arrow(quantity, delay=1)},
        cost=rates + 0.5 * abs(quantity - 55),
        times=st.schedule(0, 1, days),
    )
    express = st.State("quantity")
    n.add_process("Express", outputs={"Goods": express}, cost=8 * express)
    orders = {day: (40, 65, 95)[i % 3] for i, day in enumerate(arrivals)}
    n.add_process("Orders", inputs={"Goods": st.Parameter(lambda day, scenario: orders[day])})
    return n


if __name__ == "__main__":
    backend = st.ScreenedHighsBackend()
    result = build().optimize(backend=backend)
    print(result.states)
    print(f"Fulfilment cost = ${result.objective:.2f}")
