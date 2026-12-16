"""Generate provisional dispatches in parallel for long storage chains."""

import numpy as np
from forest import PIVOTS_PER_NODE, _solve
from layout import boxes, layout
from linked import ZONES
from transfer import postpone

# Window length and overlap are performance choices. The full-horizon
# certificate in forest.finish is required even when all window LPs solve.
OVERLAP = 120
MIN_CORE = 512


def _blocks(x, hours, zones):
    """Views in LP order. A zone has no stock column after its final hour."""
    n = zones * hours
    return (
        x[:n].reshape(zones, hours),
        x[n : 2 * n].reshape(zones, hours),
        x[2 * n : -n].reshape(zones, hours - 1),
        x[-n:].reshape(zones, hours),
    )


def proposals(pool, workers, d, p, states, links, keep, zones=ZONES):
    """Use surplus workers to propose flows and prices, never an objective."""
    hours = d.shape[1]
    scenarios = len(d) // zones
    parts = min(workers // scenarios, hours // MIN_CORE)
    if parts < 2:
        return {}
    core = (hours + parts - 1) // parts
    width = core + 2 * OVERLAP
    template = layout(zones, width)
    graph = template.graph
    n = zones * width
    bounds = {k: boxes(zones, width, k)[:, 1] for k in keep}

    def solve(job):
        k, s, start = job
        region = slice(s * zones, (s + 1) * zones)
        left = max(0, min(start - OVERLAP, hours - width))
        sl = slice(left, left + width)
        state = states[k][region, sl]
        hint = np.concatenate(
            (
                state[..., 0].ravel(),
                state[..., 1].ravel(),
                state[:, :-1, 2].ravel(),
                links[k][region, sl].ravel(),
            )
        )
        postpone(hint, zones, width, 2 if k == 5 else 1)
        cost = template.cost.copy()
        cost[:n] = p[region, sl].ravel() / zones
        answer = _solve(
            graph, d[region, sl].ravel(), cost, bounds[k], hint, PIVOTS_PER_NODE * n
        )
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
            merged[key] = np.empty(zones * (4 * hours - 1)), np.empty(zones * hours)
        if merged[key] is None:
            continue
        flows, prices = merged[key]
        x, dual = answer
        end = min(start + core, hours)
        offset = start - left
        for dst, src in zip(
            _blocks(flows, hours, zones), _blocks(x, width, zones), strict=True
        ):
            count = min(end, dst.shape[1]) - start
            dst[:, start : start + count] = src[:, offset : offset + count]
        prices.reshape(zones, hours)[:, start:end] = dual.reshape(zones, width)[
            :, offset : offset + end - start
        ]
    return merged
