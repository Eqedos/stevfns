"""Graphviz DOT export for the canvas and its expanded graph."""

from __future__ import annotations

from collections.abc import Iterable
from json import dumps

from .components import Port
from .network import Network


def _nodes(prefix: str, shape: str, color: str, labels: Iterable[str]) -> Iterable[str]:
    for i, label in enumerate(labels):
        quoted = dumps(label, ensure_ascii=False)
        yield f'  {prefix}{i} [shape={shape}, fillcolor="{color}", label={quoted}];'


def _arrow(process: int, resource: int, port: Port) -> str:
    p, r = f"p{process}", f"r{resource}"
    start, end = (r, p) if port.direction == "input" else (p, r)
    delay = port.arrow.delay
    label = f' [label="Δt = {delay}"]' if delay else ""
    return f"  {start} -> {end}{label};"


def to_dot(network: Network, expanded: bool) -> str:
    """Return standalone DOT without requiring a local Graphviz installation."""
    lines = [
        "digraph STEVFNs {",
        "  rankdir=LR;",
        '  node [style=filled, fontname="Helvetica", color="#234057"];',
        '  edge [fontname="Helvetica", color="#234057", fontsize=10];',
    ]
    if expanded:
        graph = network.expand()
        p_ids = {node: i for i, node in enumerate(graph.process_nodes)}
        r_ids = {node: i for i, node in enumerate(graph.resource_nodes)}
        lines.extend(_nodes("p", "square", "#dceaff", (f"{p}\n{t}" for p, t in p_ids)))
        lines.extend(_nodes("r", "circle", "#d9f5e5", (f"{r}\n{t}" for r, t in r_ids)))
        for edge in graph.edges:
            lines.append(_arrow(p_ids[edge.process], r_ids[edge.resource], edge.port))
    else:
        resources = {name: i for i, name in enumerate(network.resources)}
        lines.extend(_nodes("p", "square", "#dceaff", network.processes))
        lines.extend(_nodes("r", "circle", "#d9f5e5", resources))
        for i, box in enumerate(network.processes.values()):
            for port in box.process.ports:
                lines.append(_arrow(i, resources[box.connections[port.name]], port))
    return "\n".join([*lines, "}"]) + "\n"
