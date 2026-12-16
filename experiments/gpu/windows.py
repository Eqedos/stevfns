"""Generate provisional dispatches in parallel for long storage chains."""

import numpy as np
from forest import _solve, topology
from linked import ZONES, linked_matrices

# Window length and overlap are performance choices. The full-horizon
# certificate in forest.finish is required even when all window LPs solve.
OVERLAP = 120
MIN_CORE = 512


def _blocks(x, hours):
    """Views in LP order. A zone has no stock column after its final hour."""
    n = ZONES * hours
    return (
        x[:n].reshape(ZONES, hours),
        x[n : 2 * n].reshape(ZONES, hours),
        x[2 * n : -n].reshape(ZONES, hours - 1),
        x[-n:].reshape(ZONES, hours),
    )


def proposals(pool, workers, d, p, states, links, keep):
    """Use surplus workers to propose flows and prices, never an objective."""
    hours = d.shape[1]
    scenarios = len(d) // ZONES
    parts = min(workers // scenarios, hours // MIN_CORE)
    if parts < 2:
        return {}
    core = (hours + parts - 1) // parts
    width = core + 2 * OVERLAP
    template = linked_matrices(d[:ZONES, :width], p[:ZONES, :width])
    graph = topology(template["A_eq"])
    n = ZONES * width
    bounds = {}
    for k in keep:
        bounds[k] = template["bounds"][:, 1].copy()
        bounds[k][:n] = k

    def solve(job):
        k, s, start = job
        region = slice(s * ZONES, (s + 1) * ZONES)
        left = max(0, min(start - OVERLAP, hours - width))
        sl = slice(left, left + width)
        state = states[k, region, sl]
        hint = np.concatenate(
            (
                state[..., 0].ravel(),
                state[..., 1].ravel(),
                state[:, :-1, 2].ravel(),
                links[k, region, sl].ravel(),
            )
        )
        cost = template["c"].copy()
        cost[:n] = p[region, sl].ravel() / ZONES
        answer = _solve(graph, d[region, sl].ravel(), cost, bounds[k], hint, 2 * n)
        return left, answer

    # Start with the larger, usually more expensive capacity. Each worker
    # uses a private basis and shares the same read-only window graph.
    jobs = [
        (k, s, start)
        for k in reversed(keep)
        for s in range(scenarios)
        for start in range(0, hours, core)
    ]
    merged = {}
    for (k, s, start), (left, answer) in zip(jobs, pool.map(solve, jobs), strict=True):
        key = k, s
        if answer is None:
            merged[key] = None
            continue
        if key not in merged:
            merged[key] = np.empty(ZONES * (4 * hours - 1)), np.empty(ZONES * hours)
        if merged[key] is None:
            continue
        flows, prices = merged[key]
        x, dual = answer
        end = min(start + core, hours)
        offset = start - left
        for dst, src in zip(_blocks(flows, hours), _blocks(x, width), strict=True):
            count = min(end, dst.shape[1]) - start
            dst[:, start : start + count] = src[:, offset : offset + count]
        prices.reshape(ZONES, hours)[:, start:end] = dual.reshape(ZONES, width)[
            :, offset : offset + end - start
        ]
    return merged
