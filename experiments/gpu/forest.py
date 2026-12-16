"""Dual simplex for the bounded ring LP, with one basic column per node.

Each column touches either one node (generation) or two (storage, transfer).
Keep a forest rooted at generators so basis solves are tree traversals.
Return None for unsupported pivots or an uncertified result. The caller
then uses the original HiGHS finish on the complete scenario.
"""

import numba as nb
import numpy as np
from transfer import postpone

# A large build can couple many hours before a backup generator becomes
# marginal. A budget of two pivots per node often abandoned these solves.
PIVOTS_PER_NODE = 6


def topology(matrix):
    """Index the two ends of each column once, sharing them across jobs."""
    if matrix.format != "csr" or not matrix.has_canonical_format:
        raise ValueError("Expected a canonical CSR matrix")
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
def _edge(left, right, a, b, row):
    """Return the opposite node and the local and remote coefficients."""
    # Pass scalars here. Repeatedly unpacking arrays inside the pivot loop
    # adds shared Numba reference count updates on each edge visit.
    if left == row:
        return right, a, b
    return left, b, a


@nb.njit(cache=True)
def _basis(graph, demand, cost, upper, hint, queue):
    """Grow trees from generators over approximately interior flows."""
    ptr, cols, ends = graph
    left, right, u, v = ends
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
            # The first two entries in each canonical row are generators.
            for pos in range(ptr[row] + 2, ptr[row + 1]):
                col = cols[pos]
                if not 1e-5 < hint[col] < upper[col] - 1e-5:
                    continue
                other, a, b = _edge(left[col], right[col], u[col], v[col], row)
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
    for col in range(len(cost)):
        if owner[col] >= 0:
            continue
        i, j = left[col], right[col]
        reduced = cost[col] - u[col] * price[i] - v[col] * price[j]
        if reduced < -1e-12 or (abs(reduced) <= 1e-12 and hint[col] > 0.5 * upper[col]):
            x[col] = upper[col]
            rhs[i] -= u[col] * x[col]
            if j < n:
                rhs[j] -= v[col] * x[col]
    for index in range(n - 1, -1, -1):
        row = queue[index]
        col = basic[row]
        parent, local, remote = _edge(left[col], right[col], u[col], v[col], row)
        x[col] = rhs[row] / local
        if parent < n:
            rhs[parent] -= remote * x[col]
    return basic, owner, x, price


@nb.njit(cache=True, nogil=True)
def _solve(graph, demand, cost, upper, hint, limit):
    ptr, cols, ends = graph
    left, right, u, v = ends
    n = len(demand)
    queue = np.empty(n, np.int64)
    direction = np.zeros(n + 1)
    basic, owner, x, price = _basis(graph, demand, cost, upper, hint, queue)
    row = -1
    feasible = 0
    while feasible < n:
        row += 1
        if row == n:
            row = 0
        leaving = basic[row]
        if -1e-9 <= x[leaving] <= upper[leaving] + 1e-9:
            feasible += 1
            continue
        if limit <= 0:
            return None
        limit -= 1
        feasible = 0
        parent, local, remote = _edge(
            left[leaving], right[leaving], u[leaving], v[leaving], row
        )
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
            for pos in range(ptr[node] + 2, ptr[node + 1]):
                col = cols[pos]
                child = owner[col]
                if child >= 0 and child != node:
                    _, a, b = _edge(left[col], right[col], u[col], v[col], node)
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
            # Generators are unit columns. They have no other endpoint
            # and their reduced costs depend only on the local price.
            for col in (node, node + n):
                slope = direction[node]
                if (
                    owner[col] >= 0
                    or upper[col] == 0
                    or (x[col] == 0 and slope >= -1e-10)
                    or (x[col] != 0 and slope <= 1e-10)
                ):
                    continue
                step = (price[node] - cost[col]) / slope
                if step < ratio:
                    ratio, entering, anchor = step, col, node
            for pos in range(ptr[node] + 2, ptr[node + 1]):
                col = cols[pos]
                if owner[col] >= 0 or upper[col] == 0:
                    continue
                other, a, b = _edge(left[col], right[col], u[col], v[col], node)
                slope = a * direction[node] + b * direction[other]
                if (x[col] == 0 and slope >= -1e-10) or (x[col] != 0 and slope <= 1e-10):
                    continue
                reduced = cost[col] - a * price[node] - b * price[other]
                step = -reduced / slope
                if step < ratio:
                    ratio, entering, anchor = step, col, node
        if entering < 0:
            return None
        other, _, _ = _edge(left[entering], right[entering], u[entering], v[entering], anchor)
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
            node, _, _ = _edge(left[old], right[old], u[old], v[old], node)
            col = old
        # Advance both paths together so that the two dependent chains
        # of memory reads overlap. Both contributions apply after a join.
        near, far = row, parent
        first, second = -delta * local, -delta * remote
        while near < n or far < n:
            if near < n:
                col = basic[near]
                near, a, b = _edge(left[col], right[col], u[col], v[col], near)
                first /= a
                x[col] += first
                first *= -b
            if far < n:
                col = basic[far]
                far, a, b = _edge(left[col], right[col], u[col], v[col], far)
                second /= a
                x[col] += second
                second *= -b
    return x, price[:n]


@nb.njit(cache=True, nogil=True)
def _certify(matrix, rhs, cost, upper, x, price):
    """Recompute all residuals and reduced costs from the original CSR rows."""
    ptr, cols, data = matrix
    reduced = cost.copy()
    dual = 0.0
    for row in range(len(rhs)):
        balance = 0.0
        for pos in range(ptr[row], ptr[row + 1]):
            col = cols[pos]
            balance += data[pos] * x[col]
            reduced[col] -= data[pos] * price[row]
        if not abs(balance - rhs[row]) < 1e-6:
            return None
        dual += price[row] * rhs[row]
    value = 0.0
    for col in range(len(cost)):
        if not (x[col] > -1e-6 and x[col] - upper[col] < 1e-6):
            return None
        value += cost[col] * x[col]
        dual += min(reduced[col], 0.0) * upper[col]
    return value if abs(value - dual) < 1e-6 else None


@nb.njit(cache=True, nogil=True)
def _checked_solve(graph, matrix, rhs, cost, upper, hint, limit, out=None):
    result = _solve(graph, rhs, cost, upper, hint, limit)
    if result is None:
        return None
    x, price = result
    value = _certify(matrix, rhs, cost, upper, x, price)
    if value is not None and out is not None:
        out[:] = x
    return value


@nb.njit(cache=True, nogil=True)
def dispatch(graph, matrix, template_cost, upper, demand, prices, state, links, out=None):
    """Pack one scenario and solve it without holding the interpreter lock."""
    zones, hours = demand.shape
    n = zones * hours
    if (
        prices.shape != demand.shape
        or links.shape != demand.shape
        or state.shape != (zones, hours, 4)
        or len(template_cost) != 4 * n - zones
        or upper.shape != template_cost.shape
        or len(matrix[0]) != n + 1
    ):
        raise ValueError("Inconsistent dispatch inputs")
    cost = template_cost.copy()
    hint = np.empty(len(cost), np.float32)
    for z in range(zones):
        for t in range(hours):
            i = z * hours + t
            cost[i] = prices[z, t] / zones
            # A terminal inventory is never a decision variable.
            hint[i] = state[z, t, 0]
            hint[n + i] = state[z, t, 1]
            if t + 1 < hours:
                hint[2 * n + i - z] = state[z, t, 2]
            hint[3 * n - zones + i] = links[z, t]
    postpone(hint, zones, hours, 2 if upper[0] == 5 else 1)
    return _checked_solve(
        graph, matrix, demand.ravel(), cost, upper, hint, PIVOTS_PER_NODE * n, out
    )


def finish(problem, graph, hint, limit=None, *, price=None, out=None):
    """Accept only a feasible point with a matching full LP lower bound."""
    rhs = problem["b_eq"]
    matrix = problem["A_eq"]
    cost = problem["c"]
    upper = problem["bounds"][:, 1]
    if (
        matrix.shape != (len(rhs), len(cost))
        or matrix.indptr is not graph[0]
        or matrix.indices is not graph[1]
        or hint.shape != cost.shape
        or (price is not None and price.shape != rhs.shape)
        or (out is not None and (out.shape != cost.shape or out.dtype != float))
        or upper.shape != cost.shape
        or not np.all(problem["bounds"][:, 0] == 0)
    ):
        raise ValueError("Expected one hint per variable and zero lower bounds")
    if limit is None:
        limit = PIVOTS_PER_NODE * len(rhs)
    csr = matrix.indptr, matrix.indices, matrix.data
    if price is not None:
        # Overlapping windows can disagree about stock or its price. Only
        # the original full LP, including every boundary arc, can accept them.
        value = _certify(csr, rhs, cost, upper, hint, price)
        if value is not None:
            if out is not None:
                out[:] = hint
            return value
        # A rejected proposal may still suggest a good basis.
        hint = hint.astype(np.float32)
    return _checked_solve(graph, csr, rhs, cost, upper, hint, limit, out)
