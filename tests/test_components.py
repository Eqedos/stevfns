from datetime import UTC, datetime, timedelta

import pytest

import stevfns as st


def test_period_and_delays_are_independent():
    times = st.schedule(8, 2, 3)
    assert times == (8, 10, 12)
    kg = st.State("kg")
    shipment = st.Process(
        "ship", inputs={"farm": st.Arrow(kg, 1)}, outputs={"shop": st.Arrow(kg, 3)}
    )
    pick, drop = shipment.ports
    assert [pick.resource_time(t) for t in times] == [7, 9, 11]
    assert [drop.resource_time(t) for t in times] == [11, 13, 15]
    assert shipment.states == {"kg": kg}


def test_signed_delays_and_datetime_schedules():
    start = datetime(2026, 1, 1)
    hour = timedelta(hours=1)
    assert st.schedule(start, hour, 2) == (start, start + hour)
    process = st.Process(
        "test", inputs={"a": st.Arrow(1, -hour)}, outputs={"b": st.Arrow(2, -hour)}
    )
    assert [p.resource_time(start) for p in process.ports] == [start + hour, start - hour]


def test_invalid_time_arguments():
    with pytest.raises(ValueError, match="positive"):
        st.schedule(0, 0, 1)
    with pytest.raises(ValueError, match="count"):
        st.schedule(0, 1, 0)
    with pytest.raises(TypeError, match="offsets"):
        st.schedule(0, timedelta(days=1), 2)
    with pytest.raises(TypeError, match="Times"):
        st.schedule(0.5, 1, 1)
    with pytest.raises(ValueError, match="timezone"):
        st.schedule(datetime(2026, 1, 1, tzinfo=UTC), timedelta(days=1), 2)
    with pytest.raises(TypeError, match="delay"):
        st.Arrow(1, delay=1.1)


def test_inconsistent_state_bounds_fail():
    with pytest.raises(ValueError, match="Conflicting"):
        st.Process("unit", cost=st.State("x"), limits=[st.State("x", upper=5) - 3])
