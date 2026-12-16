"""Exact piecewise-linear inventory DP for this single-resource test only."""

from time import perf_counter

import numpy as np
from compare import fixed_costs
from dispatch import ETA, FEE, SIZES, data


def inventory_dp(demand, price, sizes, recover=True):
    """Return optimal operating costs at empty terminal stock for each size.

    V_t(h) is the minimum cost through hour t, ending with inventory h.
    Represent its derivative by constant marginal prices on successive
    intervals, then merge these intervals with the next two generation blocks.
    """
    assert demand.min() >= 0
    assert demand.max() <= 10
    assert price.max() <= 5
    scenarios, hours = demand.shape
    batch = scenarios * len(sizes)
    load = np.tile(demand, (len(sizes), 1))
    k = np.repeat(sizes, scenarios)
    costs = np.zeros(batch)
    widths = np.zeros((batch, 0))
    rates = np.zeros((batch, 0))
    history = []
    current = np.stack([k, np.full(batch, 10.0)], axis=1)
    offer = np.full((batch, 2), 5.0)
    for t in range(hours):
        # One carried unit now delivers ETA, so adjust both width and slope.
        offer[:, 0] = price[t]
        quotes = np.concatenate([offer, rates / ETA], axis=1)
        volumes = np.concatenate([current, widths * ETA], axis=1)
        order = quotes.argsort(axis=1)
        quotes = np.take_along_axis(quotes, order, axis=1)
        volumes = np.take_along_axis(volumes, order, axis=1)
        starts = volumes.cumsum(axis=1) - volumes
        required = load[:, t, None]
        used = np.clip(required - starts, 0.0, volumes)
        costs += (used * quotes).sum(axis=1)
        if recover:
            history.append((starts, volumes, order >= 2))
        # Remove demand from the left and truncate at the storage limit.
        remaining = np.clip(required + 15 - starts, 0.0, volumes) - used
        mask = remaining > 1e-12
        count = mask.sum(axis=1).max()
        widths = np.zeros((batch, count))
        rates = np.zeros((batch, count))
        row, col = np.nonzero(mask)
        pos = mask.cumsum(axis=1)[row, col] - 1
        widths[row, pos] = remaining[row, col]
        rates[row, pos] = quotes[row, col]

    if recover:
        # Recover the schedule backwards and check every primal constraint.
        stock = np.zeros((batch, hours + 1))
        for t in range(hours - 1, -1, -1):
            starts, volumes, carry = history[t]
            required = load[:, t] + stock[:, t + 1]
            used = np.clip(required[:, None] - starts, 0.0, volumes)
            stock[:, t] = (used * carry).sum(axis=1) / ETA
        assert abs(stock[:, 0]).max() < 1e-7
        assert stock.max() <= 15 + 1e-7
        assert stock.min() >= -1e-7
        generation = load + stock[:, 1:] - ETA * stock[:, :-1]
        base = np.minimum(k[:, None], generation)
        peak = generation - base
        assert base.min() >= -1e-7
        assert peak.max() <= 10 + 1e-7
        assert np.max(abs((price * base + 5 * peak).sum(axis=1) - costs)) < 1e-6
    return costs.reshape(len(sizes), scenarios).mean(axis=1)


if __name__ == "__main__":
    d, p = data(720, 12)
    exact = fixed_costs(d, p, SIZES)
    for plans in (SIZES, np.array([3])):
        for full in (False, True):
            times = []
            for _ in range(5):
                start = perf_counter()
                op = inventory_dp(d, p, plans, full)
                times.append(perf_counter() - start)
                assert np.max(abs(exact[plans] - op)) < 1e-6
            print(
                "Plans",
                plans,
                "recover",
                full,
                "median s",
                np.median(times),
                "cost",
                op + FEE * len(p) * plans,
            )
