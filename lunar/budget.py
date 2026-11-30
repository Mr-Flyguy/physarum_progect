"""Build single-road-resilient station networks within the same physical length interval."""

import itertools
import math
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree

from .network import (Network, Surface, _astar, adjacency_for, critical_bridges, edge,
                           graph_distances, path_edges, terminals_linked)
from .resilience import RoadGraph


SCOUT_MARGIN_M = 10000
TERRITORY_FALLOFF_M = 5000
GUIDE_RANGE_M = 3000
GUIDE_PENALTY = 0.6
RING_SEPARATION_M = 2400
GUIDE_MODE = "static"
BUDGET_TOLERANCE = 0.005


def guided_surface(surface, guide, guide_range_m=GUIDE_RANGE_M, guide_penalty=GUIDE_PENALTY,
                   exclude_mask=None):
    if guide is None:
        return surface
    occupied = np.zeros(surface.shape, dtype=bool)
    if guide:
        occupied.flat[np.asarray(sorted(guide), dtype=np.int32).ravel()] = True
    if exclude_mask is not None:
        occupied &= ~exclude_mask
    if occupied.any():
        distance = distance_transform_edt(~occupied) * surface.cell
        factor = 1 + guide_penalty * np.minimum(distance / guide_range_m, 1)
    else:
        factor = 1.0 + guide_penalty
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


def _surface_csr(surface):
    """Cached sorted geometric CSR template and endpoint indices for fast leg reweighting."""
    cached = getattr(surface, "_budget_csr", None)
    if cached is None:
        _, geometric = surface.graphs()
        geom = geometric.copy()
        geom.sort_indices()
        row_idx = np.repeat(np.arange(surface.size, dtype=np.int32), np.diff(geom.indptr))
        cached = (geom.indptr, geom.indices, geom.data, row_idx, surface.allowed.ravel())
        surface._budget_csr = cached
    return cached


def _guided_weights(surface, guide_mask, guide_range_m, guide_penalty, exclude_mask=None):
    if guide_mask is None:
        return surface.cost.ravel().astype(np.float64)
    active = guide_mask if exclude_mask is None else (guide_mask & ~exclude_mask)
    if active.any():
        distance = distance_transform_edt(~active) * surface.cell
        factor = 1 + guide_penalty * np.minimum(distance / guide_range_m, 1)
    else:
        factor = 1.0 + guide_penalty
    return (surface.cost * factor).ravel().astype(np.float64)


def build_ring_legs(surface, guide, order, guide_range_m=GUIDE_RANGE_M, guide_penalty=GUIDE_PENALTY,
                    ring_separation_m=RING_SEPARATION_M, guide_mode=GUIDE_MODE):
    if guide_mode not in ("static", "exclusive"):
        raise ValueError(f"Неизвестный режим ориентира: {guide_mode}")
    indptr, indices, geom_data, row_idx, allowed = _surface_csr(surface)
    guide_mask = None
    if guide is not None:
        guide_mask = np.zeros(surface.shape, dtype=bool)
        if guide:
            guide_mask.flat[np.asarray(sorted(guide), dtype=np.int32).ravel()] = True
    occupied = np.zeros(surface.shape, dtype=bool)
    ring = set()
    legs = []
    locked = []
    static_weights = None
    static_data = None
    static_min = None
    if guide is None or guide_mode == "static":
        static_weights = _guided_weights(surface, guide_mask, guide_range_m, guide_penalty)
        static_data = geom_data * (static_weights[row_idx] + static_weights[indices]) / 2
        static_min = float(static_weights[allowed].min()) if allowed.any() else 1.0
    for i, j in zip(order, order[1:]):
        nearby = (distance_transform_edt(~occupied) * surface.cell <= ring_separation_m
                  if ring else occupied)
        if static_data is not None:
            data, min_weight = static_data, static_min
        else:
            weights = _guided_weights(surface, guide_mask, guide_range_m, guide_penalty,
                                      exclude_mask=nearby if ring else None)
            data = geom_data * (weights[row_idx] + weights[indices]) / 2
            if locked:
                data[locked] = np.inf
            min_weight = float(weights[allowed].min()) if allowed.any() else 1.0
        route, _ = _astar(indptr, indices, data, surface.w, surface.nodes[i],
                          surface.nodes[j], surface.cell * min_weight, nearby.ravel())
        if not len(route):
            return None
        for u, v in zip(route, route[1:]):
            for a, b in ((u, v), (v, u)):
                start, end = indptr[a], indptr[a + 1]
                offset = indices[start:end].searchsorted(b)
                if start + offset >= end or indices[start + offset] != b:
                    raise ValueError("Переход отсутствует в графе рельефа")
                if static_data is not None:
                    static_data[start + offset] = np.inf
                else:
                    locked.append(start + offset)
        leg_edges = path_edges(route)
        legs.append(leg_edges)
        ring.update(leg_edges)
        occupied.flat[route] = True
    return legs


def build_ring(surface, guide, order, guide_range_m=GUIDE_RANGE_M, guide_penalty=GUIDE_PENALTY,
               ring_separation_m=RING_SEPARATION_M, guide_mode=GUIDE_MODE):
    legs = build_ring_legs(surface, guide, order, guide_range_m=guide_range_m,
                           guide_penalty=guide_penalty, ring_separation_m=ring_separation_m,
                           guide_mode=guide_mode)
    return set().union(*legs) if legs is not None else None


@dataclass
class BudgetDesign:
    network: Network
    length_km: float
    ring_km: float
    route_mask: int
    ring_legs: list = None


def ring_separation_metrics(surface, ring_legs, square_side_m, station_margin_m=5000.0):
    """Measure distance from each ring cell >5 km from stations to the nearest cell of another leg."""
    if not ring_legs:
        return dict(ring_sep_median_m=None, ring_vulnerable_share=None,
                    ring_vulnerable_total_share=None, ring_vulnerable_km=None,
                    ring_eval_km=None, vulnerable_edges=set())
    stations = np.zeros(surface.shape, dtype=bool)
    stations.flat[surface.nodes] = True
    station_dist_m = distance_transform_edt(~stations) * surface.cell
    cell_legs = defaultdict(set)
    cell_length_km = defaultdict(float)
    ring_edges = set()
    for leg_idx, leg in enumerate(ring_legs):
        for u, v in leg:
            e = edge(u, v)
            ring_edges.add(e)
            cell_legs[u].add(leg_idx)
            cell_legs[v].add(leg_idx)
    for u, v in ring_edges:
        half_km = surface.length(u, v) / 2000.0
        cell_length_km[u] += half_km
        cell_length_km[v] += half_km
    ring_km = sum(cell_length_km.values())

    leg_cells = [sorted({u for e in leg for u in e}) for leg in ring_legs]
    cell_sep_m = {}
    for leg_idx, cells in enumerate(leg_cells):
        eval_cells = [c for c in cells if len(cell_legs[c]) == 1 and station_dist_m.flat[c] > station_margin_m]
        other_cells = sorted({c for j, other in enumerate(leg_cells) if j != leg_idx for c in other})
        if not eval_cells or not other_cells:
            continue
        other_rc = np.column_stack(np.divmod(np.asarray(other_cells, dtype=np.int64), surface.w))
        eval_rc = np.column_stack(np.divmod(np.asarray(eval_cells, dtype=np.int64), surface.w))
        dists_cells, _ = cKDTree(other_rc).query(eval_rc, k=1)
        for c, d_cells in zip(eval_cells, dists_cells):
            cell_sep_m[c] = float(d_cells * surface.cell)
    for c, legs_here in cell_legs.items():
        if len(legs_here) > 1 and station_dist_m.flat[c] > station_margin_m:
            cell_sep_m[c] = 0.0

    if not cell_sep_m:
        return dict(ring_sep_median_m=None, ring_vulnerable_share=None,
                    ring_vulnerable_total_share=None, ring_vulnerable_km=0.0,
                    ring_eval_km=0.0, vulnerable_edges=set())
    eval_km = sum(cell_length_km[c] for c in cell_sep_m)
    vulnerable_cells = {c for c, d in cell_sep_m.items() if d < square_side_m}
    vulnerable_km = sum(cell_length_km[c] for c in vulnerable_cells)
    vulnerable_edges = {e for e in ring_edges if e[0] in vulnerable_cells or e[1] in vulnerable_cells}
    return dict(
        ring_sep_median_m=float(np.median(list(cell_sep_m.values()))),
        ring_vulnerable_share=(vulnerable_km / eval_km) if eval_km > 0 else None,
        ring_vulnerable_total_share=(vulnerable_km / ring_km) if ring_km > 0 else None,
        ring_vulnerable_km=float(vulnerable_km),
        ring_eval_km=float(eval_km),
        vulnerable_edges=vulnerable_edges,
    )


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
                    ring_separation_m=RING_SEPARATION_M, guide_mode=GUIDE_MODE):
    """Search all in-band unions of a closed trail, station routes and short connections."""
    if len(routes) > 15:
        raise ValueError("Полный перебор бюджетных сетей поддерживает до шести станций")
    legs = build_ring_legs(surface, guide, station_tour(reference), guide_range_m=guide_range_m,
                           guide_penalty=guide_penalty, ring_separation_m=ring_separation_m,
                           guide_mode=guide_mode)
    if legs is None:
        return {b: None for b in budgets_km}
    ring = set().union(*legs)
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
        designs[budget] = BudgetDesign(net, km, ring_km, selected, legs)
    return designs
