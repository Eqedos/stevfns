"""Reduce unnecessary transfers in a provisional dispatch before basis selection."""

import numba as nb
import numpy as np
from dispatch import ETA


@nb.njit(cache=True, nogil=True)
def postpone(hint, zones, hours, passes=1):
    """Delay line use when both storage chains and future flows allow it.

    Delaying q at hour t adds q to source inventory, removes 0.98 q from
    destination inventory and requires sending ETA q later at t+1. This
    preserves each node's residual and saves (1-ETA) q units of line use.
    All operations are on private hints. Only the full LP can certify them.
    """
    n = zones * hours
    room = np.empty(hours)
    room[-1] = 0.0
    for _ in range(passes):
        changed = False
        for z in range(zones):
            src = 2 * n + z * (hours - 1)
            dst = 2 * n + (z + 1) % zones * (hours - 1)
            line = 3 * n - zones + z * hours
            # A deferred transfer must fit at some later time, possibly
            # after postponing part of that later hour's transfer too.
            cap = 0.0
            for t in range(hours - 2, -1, -1):
                cap = min(
                    15.0 - hint[src + t],
                    hint[dst + t] / 0.98,
                    (1.5 - hint[line + t + 1] + cap) / ETA,
                )
                room[t] = max(0.0, cap)
            previous = 0.0
            for t in range(hours):
                available = hint[line + t] + ETA * previous
                delayed = min(room[t], max(0.0, available))
                hint[line + t] = available - delayed
                if delayed > 0:
                    hint[src + t] += delayed
                    hint[dst + t] -= 0.98 * delayed
                    changed |= delayed > 1e-6
                previous = delayed
        if not changed:
            break
