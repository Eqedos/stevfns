"""Inexact PDHG bounds for a specific storage LP. No GPU dependency."""

import numpy as np
from dispatch import ETA, SIZES


def repair(demand, price, inventory, return_schedule=False):
    """Recover feasible operating costs for each (size, scenario).

    This constructive repair relies on nonnegative demand, sufficient backup,
    cheap generation below the backup price, and no terminal stock.
    """
    assert demand.min() >= 0
    assert demand.max() <= 10
    assert price.max() <= 5
    capacity = SIZES[:, None]
    hours = demand.shape[-1]
    # Stock remaining after each hour must be absorbable by future demand.
    headroom = np.zeros_like(demand)
    for t in range(hours - 2, -1, -1):
        headroom[..., t] = np.minimum(15, (demand[..., t + 1] + headroom[..., t + 1]) / ETA)
    stock = np.zeros((*inventory.shape[:-1], hours))
    previous = 0.0
    for t in range(hours - 1):
        lower = ETA * previous - demand[..., t]
        upper = lower + capacity + 10
        previous = np.clip(
            inventory[..., t], np.maximum(0, lower), np.minimum(headroom[..., t], upper)
        )
        stock[..., t] = previous
    needed = demand + stock
    needed[..., 1:] -= ETA * stock[..., :-1]
    base = np.minimum(needed, capacity[..., None])
    peak = needed - base
    residual = demand + stock - base - peak
    residual[..., 1:] -= ETA * stock[..., :-1]
    assert np.max(abs(residual)) < 1e-8
    assert base.min() >= -1e-8
    assert peak.min() >= -1e-8
    assert peak.max() <= 10 + 1e-8
    assert stock.min() >= -1e-8
    assert stock.max() <= 15 + 1e-8
    if return_schedule:
        return base, peak, stock[..., :-1]
    return (price * base + 5 * peak).sum(axis=-1)


def price_bounds(demand, price, lam):
    """Each price vector gives an affine lower bound for *all* capacities.

    Residual is demand minus net supply. Minimize the Lagrangian over the
    boxes analytically, then take the tightest cut per size per scenario.
    """
    slope = np.minimum(0, price - lam).sum(axis=-1)
    intercept = (lam * demand + 10 * np.minimum(0, 5 - lam)).sum(axis=-1)
    intercept += 15 * np.minimum(0, lam[..., :-1] - ETA * lam[..., 1:]).sum(axis=-1)
    return (intercept[:, None, :] + slope[:, None, :] * SIZES[None, :, None]).max(axis=0)


def screen(demand, price, checkpoints=(10, 30, 100, 200, 300)):
    """PDHG on all six capacities, broadcasting over scenario and hour.

    This is a CPU NumPy reference for the GPU experiment. It intentionally
    keeps even eliminated candidates active to compare multiple fees.
    """
    capacity = SIZES[:, None, None]
    base = np.zeros((len(SIZES), *demand.shape))
    peak = base.copy()
    lam = base.copy()
    stock = base[..., :-1].copy()
    tau = 1.0
    # A=[-I, -I, carry]. Its squared operator norm is at most 2+(1+ETA)^2.
    sigma = 0.99 / (tau * (2 + (1 + ETA) ** 2))
    lower = np.full(len(SIZES), -np.inf)
    upper = np.full(len(SIZES), np.inf)
    records = {}
    for iteration in range(1, max(checkpoints) + 1):
        a = np.clip(base + tau * (lam - price), 0, capacity)
        b = np.clip(peak + tau * (lam - 5), 0, 10)
        h = np.clip(stock + tau * (ETA * lam[..., 1:] - lam[..., :-1]), 0, 15)
        residual = demand - 2 * (a + b) + base + peak
        extrapolated = 2 * h - stock
        residual[..., :-1] += extrapolated
        residual[..., 1:] -= ETA * extrapolated
        lam += sigma * residual
        base, peak, stock = a, b, h
        if iteration in checkpoints:
            lower = np.maximum(lower, price_bounds(demand, price, lam).mean(axis=1))
            upper = np.minimum(upper, repair(demand, price, stock).mean(axis=1))
            records[iteration] = (lower, upper)
    return records
