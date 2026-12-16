"""Minimize fuel purchases with a quadratic fuel requirement."""

import stevfns as st


def build() -> st.Network:
    """Supply six units of power from two generating units."""
    n = st.Network()
    fuel = st.State("purchased")
    n.add_resource("Fuel", balance="curtail")
    n.add_process("Supplier", outputs={"Fuel": fuel}, cost=fuel)

    first = st.State("first", upper=5)
    second = st.State("second", upper=5)
    n.add_process(
        "Generator",
        inputs={"Fuel": first**2 + 2 * second**2},
        outputs={"Power": first + second},
    )
    n.add_process("Demand", inputs={"Power": 6})
    return n


if __name__ == "__main__":
    result = build().optimize()
    print(result.states)
    print(f"Fuel cost = {result.objective:.2f}")
