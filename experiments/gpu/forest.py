"""Dual simplex for the bounded ring LP, with one basic column per node.

Each column touches either one node (generation) or two (storage, transfer).
Keep a forest rooted at generators so basis solves are tree traversals.
Return None for unsupported pivots or an uncertified result. The caller
then uses the original HiGHS finish on the complete scenario.
"""

import numba as nb
import numpy as np


def topology(matrix):
    """Index the two ends of each column once, sharing them across jobs."""
    csc = matrix.tocsc()
    n = matrix.shape[0]
    first = csc.indptr[:-1]
    last = csc.indptr[1:] - 1
    # The first two blocks must be identities, and all other columns arcs.
    if (
        not np.all(last[: 2 * n] == first[: 2 * n])
        or not np.all(last[2 * n :] == first[2 * n :] + 1)
        or not np.array_equal(csc.indices[: 2 * n], np.tile(np.arange(n), 2))
        or not np.all(csc.data[: 2 * n] == 1)
        or not np.all(np.isfinite(csc.data) & (csc.data != 0))
    ):
        raise ValueError("Expected generation, storage and transfer columns")
    # A generator's second endpoint is a dummy node with price zero.
    ends = (
        csc.indices[first],
        np.where(first == last, n, csc.indices[last]),
        csc.data[first],
        np.where(first == last, 0.0, csc.data[last]),
    )
    return matrix.indptr, matrix.indices, ends


@nb.njit(inline="always")
def _edge(ends, row, col):
    """Return the opposite node and the local and remote coefficients."""
    left, right, a, b = ends
    if left[col] == row:
        return right[col], a[col], b[col]
    return left[col], b[col], a[col]


@nb.njit(cache=True)
def _basis(graph, demand, cost, upper, hint, queue):
    """Grow trees from generators over approximately interior flows."""
    ptr, cols, ends = graph
    n = len(demand)
    basic = np.full(n, -1)
    owner = np.full(len(cost), -1)
    price = np.zeros(n + 1)
    size = 0
    for row in range(n):
        col = row + n if hint[row + n] > 1e-5 else row
        if col == row and not 1e-5 < hint[col] < upper[col] - 1e-5:
            continue
        basic[row] = col
        owner[col] = row
        price[row] = cost[col]
        queue[size] = row
        size += 1

    head = 0
    for seed in range(-1, n):
        # First expand all generators together. An unreached component
        # can always start a new tree with a backup generator.
        if seed >= 0:
            if basic[seed] >= 0:
                continue
            basic[seed] = seed + n
            owner[seed + n] = seed
            price[seed] = cost[seed + n]
            queue[size] = seed
            size += 1
        while head < size:
            row = queue[head]
            head += 1
            for pos in range(ptr[row], ptr[row + 1]):
                col = cols[pos]
                if col < 2 * n or not 1e-5 < hint[col] < upper[col] - 1e-5:
                    continue
                other, a, b = _edge(ends, row, col)
                if basic[other] >= 0:
                    continue
                basic[other] = col
                owner[col] = other
                price[other] = (cost[col] - a * price[row]) / b
                queue[size] = other
                size += 1

    # Set nonbasic variables by reduced cost. Recover basic flows from
    # leaves to roots. The resulting point can still violate box bounds.
    x = np.zeros_like(cost)
    rhs = demand.copy()
    left, right, a, b = ends
    for col in range(len(cost)):
        if owner[col] >= 0:
            continue
        i, j = left[col], right[col]
        reduced = cost[col] - a[col] * price[i] - b[col] * price[j]
        if reduced < -1e-12 or (abs(reduced) <= 1e-12 and hint[col] > 0.5 * upper[col]):
            x[col] = upper[col]
            rhs[i] -= a[col] * x[col]
            if j < n:
                rhs[j] -= b[col] * x[col]
    for index in range(n - 1, -1, -1):
        row = queue[index]
        col = basic[row]
        parent, local, remote = _edge(ends, row, col)
        x[col] = rhs[row] / local
        if parent < n:
            rhs[parent] -= remote * x[col]
    return basic, owner, x, price


@nb.njit(cache=True, nogil=True)
def _solve(graph, demand, cost, upper, hint, limit):
    ptr, cols, ends = graph
    n = len(demand)
    queue = np.empty(n, np.int64)
    direction = np.zeros(n + 1)
    basic, owner, x, price = _basis(graph, demand, cost, upper, hint, queue)
    row = -1
    feasible = 0
    while feasible < n:
        row = (row + 1) % n
        leaving = basic[row]
        if -1e-9 <= x[leaving] <= upper[leaving] + 1e-9:
            feasible += 1
            continue
        if limit <= 0:
            return None
        limit -= 1
        feasible = 0
        parent, local, remote = _edge(ends, row, leaving)
        target = 0.0 if x[leaving] < 0 else upper[leaving]
        delta = target - x[leaving]

        # Solve B.T @ direction = +/- unit(leaving) on its subtree.
        direction[row] = (1.0 if delta > 0 else -1.0) / local
        queue[0] = row
        size = 1
        head = 0
        while head < size:
            node = queue[head]
            head += 1
            for pos in range(ptr[node], ptr[node + 1]):
                col = cols[pos]
                child = owner[col]
                if child >= 0 and child != node:
                    _, a, b = _edge(ends, node, col)
                    direction[child] = -direction[node] * a / b
                    if direction[child] == 0 or not np.isfinite(direction[child]):
                        return None
                    queue[size] = child
                    size += 1

        # Move prices until a nonbasic reduced cost first reaches zero.
        ratio = np.inf
        entering = -1
        anchor = -1
        for index in range(size):
            node = queue[index]
            for pos in range(ptr[node], ptr[node + 1]):
                col = cols[pos]
                if owner[col] >= 0 or upper[col] == 0:
                    continue
                other, a, b = _edge(ends, node, col)
                slope = a * direction[node] + b * direction[other]
                if (x[col] == 0 and slope >= -1e-10) or (x[col] != 0 and slope <= 1e-10):
                    continue
                reduced = cost[col] - a * price[node] - b * price[other]
                step = -reduced / slope
                if step < ratio:
                    ratio, entering, anchor = step, col, node
        if entering < 0:
            return None
        other, _, _ = _edge(ends, anchor, entering)
        if direction[other] != 0:
            # A gain cycle is a possible LP basis but is not a tree.
            return None
        for index in range(size):
            node = queue[index]
            price[node] -= ratio * direction[node]
            direction[node] = 0.0

        # Re-root the detached subtree at the entering edge. Repair the
        # change to the leaving flow along the two paths to generators.
        x[leaving] = target
        owner[leaving] = -1
        node = anchor
        col = entering
        while True:
            old = basic[node]
            basic[node] = col
            owner[col] = node
            if node == row:
                break
            node, _, _ = _edge(ends, node, old)
            col = old
        for side in range(2):
            node = row if side == 0 else parent
            change = -delta * (local if side == 0 else remote)
            while node < n:
                col = basic[node]
                node, a, b = _edge(ends, node, col)
                x[col] += change / a
                change = -change * b / a
    return x, price[:n]


def finish(problem, graph, hint, limit=None):
    """Accept only a feasible point with a matching full LP lower bound."""
    rhs = problem["b_eq"]
    matrix = problem["A_eq"]
    cost = problem["c"]
    upper = problem["bounds"][:, 1]
    if hint.shape != cost.shape or not np.all(problem["bounds"][:, 0] == 0):
        raise ValueError("Expected one hint per variable and zero lower bounds")
    if limit is None:
        limit = 2 * len(rhs)
    result = _solve(graph, rhs, cost, upper, hint, limit)
    if result is None:
        return None
    x, price = result
    value = cost @ x
    reduced = cost - matrix.T @ price
    dual = rhs @ price + np.minimum(0, reduced) @ upper
    if (
        abs(value - dual) < 1e-6
        and np.max(abs(matrix @ x - rhs)) < 1e-6
        and np.min(x) > -1e-6
        and np.max(x - upper) < 1e-6
    ):
        return value
    return None
