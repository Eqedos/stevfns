"""Parallel FP64 bound evaluation for the ring benchmark."""

import numba as nb
import numpy as np
from dispatch import ETA, SIZES
from linked import ZONES, cut_bounds


@nb.njit(cache=True, parallel=True)
def _chains(d, p, state, links, zones):
    """Keep each storage chain local. Transfer decisions are already fixed."""
    rows, hours = d.shape
    plans = len(SIZES)
    base = np.empty((plans, rows, hours))
    peak = np.empty_like(base)
    flow = np.empty_like(base)
    stock = np.empty((plans, rows, hours - 1))
    cuts = np.empty((plans, rows, 3))

    for task in nb.prange(plans * rows):
        k = task // rows
        row = task % rows
        start = row - row % zones
        src = start + (row + zones - 1) % zones
        dst = start + (row + 1) % zones
        adjusted = np.empty(hours)
        intercept = slope = cost = 0.0
        valid = True
        headroom = 0.0
        for t in range(hours - 1, -1, -1):
            # Evaluate the dual affine cut using the original FP64 inputs.
            price = np.float64(state[k, row, t, 3])
            dest_price = np.float64(state[k, dst, t, 3])
            slope += min(0.0, p[row, t] - price)
            intercept += d[row, t] * price + 10.0 * min(0.0, 5.0 - price)
            intercept += 1.5 * min(0.0, 0.02 + price - 0.98 * dest_price)
            if t + 1 < hours:
                future = np.float64(state[k, row, t + 1, 3])
                intercept += 15.0 * min(0.0, price - ETA * future)
                stock[k, row, t] = headroom

            f = min(max(np.float64(links[k, row, t]), 0.0), 1.5)
            incoming = min(max(np.float64(links[k, src, t]), 0.0), 1.5)
            flow[k, row, t] = f
            load = d[row, t] + f - 0.98 * incoming
            adjusted[t] = load
            valid &= 0.0 <= load <= 10.0 and p[row, t] <= 5.0
            headroom = min(15.0, (load + headroom) / ETA)

        # Overwrite headroom with the feasible schedule in the forward pass.
        previous = 0.0
        for t in range(hours):
            h = 0.0
            if t + 1 < hours:
                lower = ETA * previous - adjusted[t]
                upper = min(stock[k, row, t], lower + SIZES[k] + 10.0)
                proposed = np.float64(state[k, row, t, 2])
                h = min(max(proposed, max(0.0, lower)), upper)
                stock[k, row, t] = h
            needed = adjusted[t] + h - ETA * previous
            a = min(needed, SIZES[k])
            b = needed - a
            base[k, row, t] = a
            peak[k, row, t] = b
            residual = adjusted[t] + h - a - b - ETA * previous
            valid &= abs(residual) < 1e-8 and a >= -1e-8
            valid &= -1e-8 <= b <= 10.0 + 1e-8 and -1e-8 <= h <= 15.0 + 1e-8
            cost += p[row, t] * a + 5.0 * b + 0.02 * flow[k, row, t]
            previous = h
        cuts[k, row, 0] = intercept
        cuts[k, row, 1] = slope
        cuts[k, row, 2] = cost if valid else np.nan

    return cuts, (base, peak, stock, flow)


def fast_bounds(d, p, state, links, zones=ZONES):
    """Combine zones before maximizing price cuts, as in linked.bounds."""
    shape = (len(SIZES), *d.shape)
    if (
        zones < 2
        or not len(d)
        or d.shape != p.shape
        or d.shape[0] % zones
        or state.shape != (*shape, 4)
        or links.shape != shape
    ):
        raise ValueError("Inconsistent linked profiles or incomplete ring")
    parts, schedule = _chains(d, p, state, links, zones)
    if not np.isfinite(parts).all():
        raise ValueError("Invalid bounds or infeasible dispatch repair")
    intercept, slope, costs = np.moveaxis(parts, -1, 0)
    return cut_bounds(intercept, slope, zones), costs.mean(axis=1), schedule
