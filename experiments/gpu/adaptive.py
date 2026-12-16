"""Screen a ring with feasible inventory schedules and FP64 price cuts.

Any schedule passing the box and balance checks gives an upper bound.
Any price array gives a lower bound after minimizing all boxes, including
the storage and transfer arcs. The heuristics determine speed only.
"""

import numba as nb
import numpy as np
from dispatch import ETA, SIZES
from linked import ZONES


@nb.njit(cache=True)
def _inventory(d, k, x):
    """Reserve enough stock to keep the original local backup schedule."""
    zones, hours = d.shape
    for z in range(zones):
        stock = 0.0
        for t in range(hours - 1):
            stock = min(15.0, max(0.0, k + ETA * stock - d[z, t]))
            x[z, t, 2] = stock
        # Leave unused cheap generation available for other zones. Never
        # carry surplus that would require dumping energy at the horizon.
        needed = 0.0
        for t in range(hours - 1, -1, -1):
            required = d[z, t] + needed
            needed = 0.0
            if t:
                needed = min(x[z, t - 1, 2], max(0.0, (required - k) / ETA))
                x[z, t - 1, 2] = needed
            output = required - ETA * needed
            x[z, t, 0] = min(output, k)
            x[z, t, 1] = max(0.0, output - k)


@nb.njit(cache=True)
def _transfer(k, x):
    """Displace backup with spare generation along available paths."""
    zones, hours, _ = x.shape
    for z in range(zones):
        for t in range(hours):
            spare = k - x[z, t, 0]
            if spare <= 1e-9:
                continue
            cur = z
            gain = 1.0
            for length in range(1, min(zones, 33)):
                spare = min(spare, (1.5 - x[cur, t, 4]) / gain)
                if spare <= 1e-9:
                    break
                gain *= 0.98
                cur = (cur + 1) % zones
                sent = min(spare, x[cur, t, 1] / gain)
                if sent <= 1e-9:
                    continue
                x[z, t, 0] += sent
                x[cur, t, 1] -= sent * gain
                spare -= sent
                for j in range(length):
                    x[(z + j) % zones, t, 4] += sent
                    sent *= 0.98


@nb.njit(cache=True)
def _primal(d, p, k, x):
    """Independently check the schedule and initialize local prices."""
    zones, hours = d.shape
    cost = 0.0
    for z in range(zones):
        src = (z + zones - 1) % zones
        future = 0.0
        for t in range(hours - 1, -1, -1):
            a, b, h, _, f = x[z, t]
            carry = ETA * x[z, t - 1, 2] if t else 0.0
            net = a + b + carry + 0.98 * x[src, t, 4] - d[z, t] - h - f
            if not (
                abs(net) < 1e-8
                and -1e-9 <= a <= k + 1e-9
                and -1e-9 <= b <= 10 + 1e-9
                and 0 <= h <= 15
                and (t + 1 < hours or h == 0)
                and 0 <= f <= 1.5 + 1e-9
            ):
                return np.nan
            cost += p[z, t] * a + 5 * b + 0.02 * f
            future = 5.0 if b > 1e-8 else max(p[z, t], ETA * future)
            x[z, t, 3] = future
    return cost / zones


@nb.njit(cache=True)
def _raise_prices(d, k, x, y):
    """Propagate a neighbour's marginal value across one more link."""
    zones, hours = d.shape
    for z in range(zones):
        dest = (z + 1) % zones
        carry = 0.0
        for t in range(hours):
            # Half the line capacity is a guess for export. It affects
            # only which prices we try, never the actual limits or costs.
            carry = min(15.0, max(0.0, k + ETA * carry - d[z, t] - 0.75))
            price = x[z, t, 3]
            if carry == 0.0:
                price = max(price, 0.98 * x[dest, t, 3] - 0.02)
            y[z, t] = price
        for t in range(hours - 2, -1, -1):
            y[z, t] = max(y[z, t], ETA * y[z, t + 1])
    x[:, :, 3] = y


@nb.njit(cache=True)
def _bound(d, p, x, lower):
    """Use one complete scenario's price vector for all six capacities."""
    zones, hours = d.shape
    intercept = slope = 0.0
    for z in range(zones):
        dest = (z + 1) % zones
        for t in range(hours):
            price = x[z, t, 3]
            slope += min(0.0, p[z, t] - price)
            intercept += d[z, t] * price + 10.0 * min(0.0, 5.0 - price)
            intercept += 1.5 * min(0.0, 0.02 + price - 0.98 * x[dest, t, 3])
            if t + 1 < hours:
                intercept += 15.0 * min(0.0, price - ETA * x[z, t + 1, 3])
    for j in range(len(SIZES)):
        lower[j] = max(lower[j], (intercept + j * slope) / zones)


@nb.njit(parallel=True, cache=True)
def _propose(d, p, zones, plans):
    scenarios = len(d) // zones
    hints = np.zeros((len(plans), len(d), d.shape[1], 5))
    cuts = np.full((len(plans), scenarios, len(SIZES)), -np.inf)
    costs = np.empty((len(plans), scenarios))
    for task in nb.prange(len(plans) * scenarios):
        i, s = task // scenarios, task % scenarios
        part = slice(s * zones, (s + 1) * zones)
        k = plans[i]
        x = hints[i, part]
        load = d[part]
        price = p[part]
        _inventory(load, k, x)
        _transfer(k, x)
        costs[i, s] = _primal(load, price, k, x)
        _bound(load, price, x, cuts[i, s])
        y = np.empty_like(load)
        for _ in range(2):
            _raise_prices(load, k, x, y)
            _bound(load, price, x, cuts[i, s])
    return hints, cuts, costs


def candidates(d, p, fee, zones=ZONES):
    """Try middle capacities first, then cover every remaining possibility."""
    hours = d.shape[1]
    build = fee * hours * SIZES
    # The uniform backup price is valid for every plan and tight up to
    # minimum demand. Keep a separate lower bound for each scenario.
    load = d.reshape(-1, zones * hours)
    price = p.reshape(load.shape)
    intercept = 5 * load.sum(axis=1) / zones
    slope = (price.sum(axis=1) - 5 * load.shape[1]) / zones
    lower = intercept[:, None] + slope[:, None] * SIZES
    upper = np.where(d.min() >= SIZES, lower.mean(axis=0), np.inf)
    hints = {}
    # For free capacity the largest size dominates all others.
    todo = SIZES[-1:] if fee == 0 else SIZES[3:5]
    while True:
        raw, cuts, costs = _propose(d, p, zones, todo)
        if not np.isfinite(costs).all() or not np.isfinite(cuts).all():
            raise ValueError("Invalid capacity bounds or inventory schedule")
        lower = np.maximum(lower, cuts.max(axis=0))
        upper[todo] = costs.mean(axis=1)
        hints.update(zip(todo, raw, strict=True))
        if fee == 0:
            keep = todo
        else:
            keep = SIZES[lower.mean(axis=0) + build <= min(upper + build) + 1e-6]
        if not len(keep):
            raise ValueError("All capacities eliminated")
        todo = np.array([k for k in keep if k not in hints], dtype=np.int64)
        if not len(todo):
            return keep, hints
