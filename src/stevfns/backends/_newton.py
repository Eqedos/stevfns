"""Sparse Newton steps for LP screening. No candidate is a solver result here."""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from scipy.sparse import csc_matrix, csr_matrix

Vector = NDArray[np.float64]
Mask = NDArray[np.bool_]
Indices = NDArray[np.intp]
Factorization = Literal["superlu", "pardiso"]


def _triangle(matrix: csr_matrix, offset: int, size: int) -> tuple[Indices, Indices, Vector]:
    """Indices and products for the upper triangle of -T diag(u) Tᵀ.

    Each column of T has at most ten entries. Group products by positions in
    a column to avoid a Python loop over the dispatch variables.
    """
    counts = np.diff(matrix.indptr)
    positions = []
    weights = []
    columns = []
    for left in range(counts.max(initial=0)):
        group = np.flatnonzero(counts > left)
        start = matrix.indptr[group]
        a = start + left
        col = matrix.indices[a].astype(np.intp) + offset
        for right in range(left + 1):
            b = start + right
            positions.append(col * size + matrix.indices[b] + offset)
            columns.append(group)
            weights.append(-matrix.data[a] * matrix.data[b])
    if not positions:
        empty = np.empty(0, dtype=np.intp)
        return empty, empty, np.empty(0)
    return np.concatenate(positions), np.concatenate(columns), np.concatenate(weights)


class _Pardiso:
    """Reuse symbolic analysis for one symmetric sparsity pattern."""

    def __init__(self, pattern: csc_matrix, *, native_ordering: bool) -> None:
        from scipy import sparse

        try:
            self.module = import_module("pydiso.mkl_solver")
        except ImportError as exc:
            raise ImportError(
                "PARDISO requires stevfns[pardiso] on x86-64 Linux or Windows "
                "with Python 3.12+. Use factorization='superlu' on other platforms."
            ) from exc
        self.engine: Any = None
        self.native_ordering = native_ordering
        self.upper = upper = sparse.triu(pattern, format="csr")
        upper.sort_indices()
        self.scatter = upper.data - 1
        self.row = np.repeat(np.arange(upper.shape[0], dtype=np.int32), np.diff(upper.indptr))
        # A structural diagonal is always present and first in each upper row.
        self.diagonal = self.scatter[upper.indptr[:-1]]

    def factor(self, values: Vector, refine: bool) -> None:
        """Rescale the diagonal every step as the barrier weights diverge."""
        a = self.upper
        # Tiny diagonals on free variables and equalities can amplify a
        # coupling by 1e9. Limit that factor to 100 when refining and
        # correct for roundoff in the triangular solves on the same pattern.
        floor = 1e-2 if refine else 1e-9
        self.refinement_steps = 2 if refine else 0
        self.scale: Vector = 1 / np.sqrt(np.maximum(floor, abs(values[self.diagonal])))
        d = self.scale
        a.data = values[self.scatter] * d[self.row] * d[a.indices]
        module = self.module
        try:
            if self.engine is None:
                # Keep an external permutation when available. Otherwise
                # PARDISO orders the pattern during the first analysis.
                ordering = (
                    module.FillReducingOrdering.NESTED_DISSECTION
                    if self.native_ordering
                    else np.arange(len(d), dtype=np.int32)
                )
                self.engine = module.MKLPardisoSolver(
                    a,
                    matrix_type=module.MatrixType.REAL_SYMMETRIC_INDEFINITE,
                    fill_reducing_ordering=ordering,
                    scaling=False,
                    weighted_matching=False,
                    bunch_kaufman_pivoting=False,
                    pivoting_perturbation=13,
                )
            else:
                self.engine.refactor(a)
        except module.PardisoError as exc:
            raise RuntimeError("PARDISO factorization failed") from exc

    def solve(self, rhs: Vector) -> Vector:
        try:
            x: Vector = self.engine.solve(
                self.scale * rhs, max_iterative_refinement_steps=self.refinement_steps
            )
        except self.module.PardisoError as exc:
            raise RuntimeError("PARDISO solve failed") from exc
        return self.scale * x


def _minimum_degree(graph: csr_matrix) -> Indices:
    """Order a sparsity graph once with SciPy when PyMetis is unavailable."""
    from scipy.sparse.linalg import splu

    # Keep high-degree vertices until last to limit fill between local blocks.
    degree = np.diff(graph.indptr)
    hubs = degree > max(np.sqrt(len(degree)), degree.mean())
    local, high = np.flatnonzero(~hubs), np.flatnonzero(hubs)
    # SuperLU exposes its ordering through a factorization. Use I plus the
    # graph Laplacian so this analysis is independent of numerical pivots
    # and cancellation in the Newton matrix. Discard the factors immediately.
    local_graph = graph[local][:, local].astype(float).tocsc()
    local_graph.data.fill(-1.0)
    local_graph.setdiag(1 + np.diff(local_graph.indptr))
    lu = splu(
        local_graph,
        permc_spec="MMD_AT_PLUS_A",
        diag_pivot_thresh=0.0,
        options={"SymmetricMode": True},
    )
    return np.concatenate((local[np.argsort(lu.perm_c)], high[np.argsort(degree[high])]))


def _external_order(pattern: csc_matrix, factorization: Factorization) -> Indices | None:
    """None lets PARDISO compute its own nested dissection order."""
    size = pattern.shape[0]
    if size <= 128:
        return np.arange(size, dtype=np.intp)
    graph = pattern.tocsr(copy=True)
    graph.setdiag(0)
    graph.eliminate_zeros()
    graph.sort_indices()
    try:
        metis = import_module("pymetis")
    except ImportError:
        return None if factorization == "pardiso" else _minimum_degree(graph)
    # An investment or budget can connect thousands of local dispatch
    # equations. Eliminating it early couples those equations to each other.
    # Keep a small tail of the highest-degree vertices out of the recursive
    # dissection. Limit the tail to sqrt(size) and never split a degree tie.
    if factorization == "pardiso":
        degree = np.diff(graph.indptr)
        count = round(np.sqrt(size))
        cutoff = max(np.sqrt(size), np.partition(degree, -count)[-count])
        hubs = np.flatnonzero(degree > cutoff)
        if len(hubs):
            local = np.flatnonzero(degree <= cutoff)
            subgraph = graph[local][:, local]
            subgraph.sort_indices()
            order = _dissect(subgraph, metis)
            return np.concatenate((local[order], hubs[np.argsort(degree[hubs])]))
    return _dissect(graph, metis)


def _dissect(graph: csr_matrix, metis: Any) -> Indices:
    dtype = metis.zero_copy_dtype()
    adjacency = metis.CSRAdjacency(graph.indptr.astype(dtype), graph.indices.astype(dtype))
    order = metis.nested_dissection(adjacency, options=metis.Options(seed=42, nseps=2))[0]
    return np.asarray(order, dtype=np.intp)


class _Ordering:
    """Compute a fill-reducing order once and reuse the CSC scatter each step."""

    def __init__(self, size: int, positions: Indices, factorization: Factorization) -> None:
        from scipy import sparse

        col, row = np.divmod(positions, size)
        # Entry IDs start at one so conversion to a symmetric graph keeps
        # structural zeros, even when two contributions happen to cancel.
        ids = np.arange(1, len(col) + 1, dtype=np.intp)
        upper = sparse.csc_matrix((ids, (row, col)), shape=(size, size))
        symmetric = upper + sparse.triu(upper, k=1).T
        permutation = _external_order(symmetric, factorization)
        order = np.arange(size) if permutation is None else permutation
        self.order = order
        self.inverse = np.argsort(order)
        self.matrix = symmetric[order][:, order].tocsc()
        self.matrix.sort_indices()
        self.scatter = self.matrix.data - 1
        self.pardiso = (
            _Pardiso(self.matrix, native_ordering=permutation is None)
            if factorization == "pardiso"
            else None
        )

    def factor(self, values: Vector, pivot: float, refine: bool) -> Any:
        if self.pardiso is not None:
            self.pardiso.factor(values, refine)
            return self.pardiso

        from scipy.sparse.linalg import splu

        self.matrix.data = values[self.scatter]
        return splu(
            self.matrix,
            permc_spec="NATURAL",
            diag_pivot_thresh=pivot,
            options={"SymmetricMode": True},
        )


class NewtonSystem:
    """Condense the symmetric system [D Aᵀ; A -S] for positive diagonals D, S.

    Retain free and highly connected columns K. Eliminate short columns J
    together with at most one two-entry inequality per column. For example,
    one dispatch column and its hourly peak row give the local block

        [d a]⁻¹     [u  v]
        [a -s]   =  [v -l] .

    Store its three weights rather than subtracting two nearly equal numbers
    when a peak binds. Unpaired columns have u = 1/d. This is algebraic
    elimination, including the effects of all rows, costs and links.
    """

    def __init__(
        self,
        matrix: csr_matrix,
        free: Mask,
        equality: Mask,
        factorization: Factorization = "superlu",
    ) -> None:
        keep = free | (np.bincount(matrix.indices, minlength=len(free)) > 10)
        self.k = np.flatnonzero(keep)
        self.j = np.flatnonzero(~keep)
        short = matrix[:, ~keep]
        long = matrix[:, keep]
        candidates = np.flatnonzero(
            ~equality & (np.diff(short.indptr) == 1) & (np.diff(long.indptr) == 1)
        )
        incident = short.indices[short.indptr[candidates]]
        self.pairs = candidates[np.unique(incident, return_index=True)[1]]
        other = np.ones(len(equality), dtype=bool)
        other[self.pairs] = False
        self.rows = np.flatnonzero(other)
        left, right = short.indptr[self.pairs], long.indptr[self.pairs]
        self.local, self.hub = short.indices[left], long.indices[right]
        self.a, self.b = short.data[left], long.data[right]

        # In the remaining rows A = [T C]. Precompute the gather and scatter
        # indices for C - T diag(v) B and -S - T diag(u) Tᵀ.
        self.t = short[other].tocsr()
        self.tt = self.t.T.tocsr()
        coupling = long[other].tocoo()
        n = len(self.k)
        self.size = size = n + len(self.rows)
        triangle, self.ui, self.uw = _triangle(self.tt, n, size)
        paired = self.t[:, self.local].tocoo()
        self.vi = paired.col
        self.vw = -paired.data * self.b[self.vi]
        positions = np.concatenate(
            [
                np.arange(size, dtype=np.intp) * (size + 1),
                (coupling.row.astype(np.intp) + n) * size + coupling.col,
                triangle,
                (paired.row.astype(np.intp) + n) * size + self.hub[self.vi],
            ]
        )
        pattern, self.scatter = np.unique(positions, return_inverse=True)
        self.ordering = _Ordering(size, pattern, factorization)
        self.entries = np.empty(len(positions))
        start = size + coupling.nnz
        self.entries[size:start] = coupling.data
        self.u_terms = self.entries[start : start + len(self.ui)]
        self.v_terms = self.entries[start + len(self.ui) :]

    def factor(
        self,
        d: Vector,
        s: Vector,
        regularization: float,
        pivot: float = 0.0,
        *,
        refine: bool = False,
    ) -> None:
        """Refresh only the diagonal-dependent weights and numerical factors."""
        local, hub, a, b = self.local, self.hub, self.a, self.b
        dj = d[self.j] + regularization
        sq = s[self.pairs] + regularization
        inv = 1 / (dj[local] * sq + a * a)
        self.u = 1 / dj
        self.u[local] = sq * inv
        self.v = a * inv
        self.lam = dj[local] * inv
        n = len(self.k)
        self.entries[:n] = (
            d[self.k] + regularization + np.bincount(hub, b * b * self.lam, minlength=n)
        )
        self.entries[n : self.size] = -s[self.rows] - regularization
        np.multiply(self.uw, self.u[self.ui], out=self.u_terms)
        np.multiply(self.vw, self.v[self.vi], out=self.v_terms)
        values = np.bincount(self.scatter, self.entries).astype(np.float64, copy=False)
        self.lu = self.ordering.factor(values, pivot, refine)

    def solve(self, primal: Vector, dual: Vector) -> tuple[Vector, Vector]:
        """Solve for both blocks, recovering the eliminated components in LP order."""
        local, hub, b = self.local, self.hub, self.b
        p, q = primal[self.j], dual[self.pairs]
        x = self.u * p
        x[local] += self.v * q
        w = self.v * p[local] - self.lam * q
        n = len(self.k)
        rhs = np.empty(self.size)
        rhs[:n] = primal[self.k] - np.bincount(hub, b * w, minlength=n)
        rhs[n:] = dual[self.rows] - self.t @ x
        result = self.lu.solve(rhs[self.ordering.order])[self.ordering.inverse]

        dx, dw = np.empty_like(primal), np.empty_like(dual)
        dx[self.k], dw[self.rows] = result[:n], result[n:]
        p -= self.tt @ result[n:]
        q -= b * result[:n][hub]
        x = self.u * p
        x[local] += self.v * q
        dx[self.j] = x
        dw[self.pairs] = self.v * p[local] - self.lam * q
        return dx, dw
