"""Build single-road-resilient station networks within the same physical length interval."""

import itertools
import math
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import distance_transform_edt

from .network import (Network, Surface, _astar, adjacency_for, critical_bridges, edge,
                           graph_distances, path_edges, terminals_linked)
from .resilience import RoadGraph


SCOUT_MARGIN_M = 10000
TERRITORY_FALLOFF_M = 5000
GUIDE_RANGE_M = 3000
GUIDE_PENALTY = 0.6
RING_SEPARATION_M = 2400
BUDGET_TOLERANCE = 0.005


def guided_surface(surface, guide, guide_range_m=GUIDE_RANGE_M, guide_penalty=GUIDE_PENALTY):
    if guide is None:
        return surface
    occupied = np.zeros(surface.shape, dtype=bool)
    if guide:
        occupied.flat[np.asarray(sorted(guide), dtype=np.int32).ravel()] = True
    distance = distance_transform_edt(~occupied) * surface.cell if guide else np.inf
    factor = 1 + guide_penalty * np.minimum(distance / guide_range_m, 1)
    return Surface(surface.prepared, blocked=surface.blocked, cost=surface.cost * factor)


def station_tour(reference):
    """Minimum-cost ordering of the small, fixed set of science stations, anchored at base."""
    def cost(order):
        return sum(reference[i, j] for i, j in zip((0, *order), (*order, 0)))
    return (0, *min(itertools.permutations(range(1, len(reference))), key=cost), 0)


def lock_transition(graph, u, v):
    start, end = graph.indptr[u:u + 2]
    offset = graph.indices[start:end].searchsorted(v)
    if start + offset >= end or graph.indices[start + offset] != v:
        raise ValueError("Переход отсутствует в графе рельефа")
    graph.data[start + offset] = np.inf


def build_ring(surface, guide, order, guide_range_m=GUIDE_RANGE_M, guide_penalty=GUIDE_PENALTY,
               ring_separation_m=RING_SEPARATION_M):
    navigation = guided_surface(surface, guide, guide_range_m=guide_range_m, guide_penalty=guide_penalty)
    graph = navigation.graphs()[0].copy()
    graph.sort_indices()
    occupied = np.zeros(surface.shape, dtype=bool)
    ring = set()
    for i, j in zip(order, order[1:]):
        nearby = (distance_transform_edt(~occupied) * surface.cell <= ring_separation_m
                  if ring else occupied)
        route, _ = _astar(graph.indptr, graph.indices, graph.data, surface.w, surface.nodes[i],
                          surface.nodes[j], surface.cell * navigation.min_weight, nearby.ravel())
        if not len(route):
            return None
        for u, v in zip(route, route[1:]):
            lock_transition(graph, u, v)
            lock_transition(graph, v, u)
        ring.update(path_edges(route))
        occupied.flat[route] = True
    return ring


@dataclass
class BudgetDesign:
    network: Network
    length_km: float
    ring_km: float
    route_mask: int


def short_connections(surface, ring, routes):
    """Two shorter budget increments, each shortening a real path between ring vertices."""
    adj = adjacency_for(ring)
    lengths = {e: surface.length(*e) for e in ring}
    savings = {}
    for route in routes:
        on_ring = [i for i, u in enumerate(route) if u in adj]
        for start, end in zip(on_ring, on_ring[1:]):
            u, v = int(route[start]), int(route[end])
            section = frozenset(path_edges(route[start:end + 1]))
            if section & ring or section in savings:
                continue
            length = sum(surface.length(*e) for e in sorted(section))
            if not surface.cell < length <= 10000:
                continue
            distances, _ = graph_distances(adj, lengths, u)
            gain = distances[v] - length
            if gain > 1e-6:
                savings[section] = gain
    ranked = sorted(savings, key=lambda part: (-savings[part], sorted(part)))
    if not ranked:
        return []
    other = next((part for part in ranked[1:] if not part & ranked[0]), None)
    return [ranked[0], other] if other else [ranked[0]]


def budget_networks(surface, guide, reference, routes, budgets_km, tolerance=BUDGET_TOLERANCE,
                    guide_range_m=GUIDE_RANGE_M, guide_penalty=GUIDE_PENALTY,
                    ring_separation_m=RING_SEPARATION_M):
    """Search all in-band unions of a closed trail, station routes and short connections."""
    if len(routes) > 15:
        raise ValueError("Полный перебор бюджетных сетей поддерживает до шести станций")
    ring = build_ring(surface, guide, station_tour(reference), guide_range_m=guide_range_m,
                      guide_penalty=guide_penalty, ring_separation_m=ring_separation_m)
    if ring is None:
        return {b: None for b in budgets_km}
    attached = set(surface.nodes)
    ring_km = sum(surface.length(*e) for e in sorted(ring)) / 1000
    overlays = [path_edges(route) for route in routes]
    overlays.extend(short_connections(surface, ring, routes))
    bits = defaultdict(int)
    for j, route in enumerate(overlays):
        for e in route - ring:
            bits[e] |= 1 << j
    # An extra edge of membership mask m is omitted iff no selected route contains it.
    subset_length = np.zeros(1 << len(overlays))
    for e, mask in bits.items():
        subset_length[mask] += surface.length(*e) / 1000
    for j in range(len(overlays)):
        width = 1 << j
        blocks = subset_length.reshape(-1, 2 * width)
        blocks[:, width:] += blocks[:, :width]
    all_lengths = ring_km + subset_length[-1] - subset_length[::-1]
    overlay_graph = RoadGraph(surface, Network(ring | set(bits), attached))
    chain_masks = np.array([bits.get(edge(*chain[:2]), 0) for chain in overlay_graph.chains])
    optional = chain_masks != 0
    designs = {}
    for budget in budgets_km:
        feasible = np.flatnonzero((all_lengths >= budget * (1 - tolerance) - 1e-9)
                                  & (all_lengths <= budget + 1e-9))
        if not len(feasible):
            designs[budget] = None
            continue
        def score(mask):
            closed = np.flatnonzero(optional & ((chain_masks & mask) == 0))
            return (round(float(overlay_graph.distances(closed).mean()), 10), all_lengths[mask], mask)
        selected = int(min(feasible, key=score))
        built = ring.copy()
        for j, route in enumerate(overlays):
            if selected & (1 << j):
                built.update(route)
        net = Network(built, attached)
        if not terminals_linked(net, surface.nodes) or critical_bridges(adjacency_for(built), attached, surface.nodes[0]):
            raise ValueError("Нарушено обязательное условие связности при потере одной дороги")
        km = sum(surface.length(*e) for e in sorted(built)) / 1000
        if not math.isclose(km, all_lengths[selected], abs_tol=1e-7):
            raise ValueError("Длина объединения дорог не совпала с суммой уникальных переходов")
        designs[budget] = BudgetDesign(net, km, ring_km, selected)
    return designs
