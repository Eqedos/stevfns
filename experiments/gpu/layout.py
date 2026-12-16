"""Reusable immutable coefficients for one fixed ring topology."""

from dataclasses import dataclass
from functools import cached_property, lru_cache

import numpy as np
from forest import topology
from linked import linked_matrices
from scipy.sparse import csr_matrix


@dataclass(frozen=True, eq=False)
class Layout:
    matrix: csr_matrix
    cost: np.ndarray
    bounds: np.ndarray

    @cached_property
    def graph(self):
        graph = topology(self.matrix)
        for array in graph[2]:
            array.setflags(write=False)
        return graph

    @property
    def csr(self):
        return self.matrix.indptr, self.matrix.indices, self.matrix.data


@lru_cache(maxsize=4)
def layout(zones, hours):
    """Cache by dimensions only. No scenario data or solutions are retained."""
    zeros = np.zeros((zones, hours))
    template = linked_matrices(zeros, zeros, zones)
    result = Layout(template["A_eq"], template["c"], template["bounds"])
    for array in (*result.csr, result.cost, result.bounds):
        array.setflags(write=False)
    return result


@lru_cache(maxsize=8)
def boxes(zones, hours, k):
    """One set of bounds per capacity, shared by all workers."""
    result = layout(zones, hours).bounds.copy(order="F")
    result[: zones * hours, 1] = k
    result.setflags(write=False)
    return result
