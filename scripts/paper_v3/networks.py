"""Network pool construction, Physarum skeleton simulation, D3 trimming, and D5 closure adaptation."""

from __future__ import annotations

import itertools
import math

import numpy as np
from scipy.ndimage import distance_transform_edt

from lunar.budget import _surface_csr, budget_networks, guided_surface
from lunar.network import (
    Network,
    SlimeMoldSimulation,
    _astar,
    baseline_edges,
    edge,
    extract_network,
    path_edges,
    prune_leaves,
    reference_paths,
    station_hull_distance,
    terminals_linked,
)
from lunar.resilience import road_chains

from .protocol import ADVariant, CONSTRUCTION_RULES, PGVariant


def ad_pool_and_guide(surface, f_div: float, r_div: float, base_routes: dict | None = None) -> tuple[dict, set]:
    """Sequential diversity-penalized 15 A* routes in sorted pair order and their union guide edges."""
    pairs = sorted(itertools.combinations(range(len(surface.nodes)), 2))
    if abs(f_div - 1.0) <= 1e-12:
        routes = base_routes if base_routes is not None else reference_paths(surface)[0]
        guide = set().union(*(path_edges(routes[p]) for p in pairs))
        return {p: routes[p] for p in pairs}, guide

    indptr, indices, geom_data, row_idx, allowed = _surface_csr(surface)
    base_cost = surface.cost.astype(np.float64)
    pool_cells = np.zeros(surface.shape, dtype=bool)
    ad_routes = {}
    guide_edges = set()
    for pair in pairs:
        i, j = pair
        if pool_cells.any():
            dist_m = distance_transform_edt(~pool_cells) * surface.cell
            mult = np.where(dist_m <= r_div, float(f_div), 1.0)
            weights = (base_cost * mult).ravel()
        else:
            weights = base_cost.ravel()
        data = geom_data * (weights[row_idx] + weights[indices]) / 2.0
        min_weight = float(weights[allowed].min()) if allowed.any() else 1.0
        route, _ = _astar(indptr, indices, data, surface.w, surface.nodes[i], surface.nodes[j], surface.cell * min_weight)
        if not len(route):
            return {}, set()
        ad_routes[pair] = route
        pool_cells.flat[route] = True
        guide_edges.update(path_edges(route))
    return ad_routes, guide_edges


def pg_pool_routes(surface, skeleton_edges: set, p_pool: float, r_pool: float) -> dict:
    """Recompute 15 shortest paths on static guided_surface attracted to Physarum skeleton."""
    guided = guided_surface(surface, skeleton_edges, guide_range_m=r_pool, guide_penalty=p_pool, exclude_mask=None)
    routes, _ = reference_paths(guided, cache_dir=None)
    return routes


def simulate_pg_skeleton(
    surface,
    base_agents: dict,
    variant: PGVariant,
    seed: int,
    food_cache: dict,
    checkpoint_path=None,
    need_trace: bool = False,
) -> tuple[Network, np.ndarray | None, float]:
    """Run SlimeMoldSimulation without pruning phase and extract skeleton_core."""
    settings = variant.to_agent_settings(base_agents)
    decay = settings["decay_rate"]
    hull_m = station_hull_distance(surface, surface.allowed)
    remote = (hull_m > 20000.0).ravel()
    sim = SlimeMoldSimulation(surface, settings, np.random.default_rng(seed), decay, food_cache=food_cache)
    for _ in range(variant.steps):
        sim.step()
    if checkpoint_path is not None:
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        sim.checkpoint(checkpoint_path, {"build_s": 0.0, "extract_s": 0.0})
    net = extract_network(surface, sim.trace, settings["connector_m"], "skeleton_core")
    total_trace = float(sim.trace.sum(dtype=np.float64))
    remote_share = float(sim.trace.ravel()[remote].sum(dtype=np.float64) / total_trace) if total_trace else 0.0
    trace_arr = sim.trace.copy() if need_trace else None
    return net, trace_arr, remote_share


def build_design_with_pool_rule(
    surface,
    method: str,
    reference: np.ndarray,
    base_routes: dict,
    guide_edges: set | None,
    budgets: list[int],
    pool_mode: str = "own_guided",
    p_pool: float = 0.6,
    r_pool: float = 3000.0,
    ad_routes: dict | None = None,
    ring_separation_m: float = CONSTRUCTION_RULES["ring_separation_m"],
) -> dict:
    """Apply uniform ring rules + method-specific pool rule and track pool fallback flags."""
    pairs = sorted(base_routes)
    shared_list = [base_routes[p] for p in pairs]
    common_kw = dict(
        tolerance=CONSTRUCTION_RULES["tolerance_fraction_below"],
        guide_range_m=CONSTRUCTION_RULES["ring_guide_range_m"],
        guide_penalty=CONSTRUCTION_RULES["ring_guide_penalty"],
        ring_separation_m=ring_separation_m,
        guide_mode=CONSTRUCTION_RULES["guide_mode"],
    )

    if pool_mode not in ("own_guided", "shared"):
        raise ValueError(f"Unknown pool_mode: {pool_mode}")

    if pool_mode == "shared" or method in ("AG", "TO"):
        designs = budget_networks(surface, guide_edges, reference, shared_list, budgets, **common_kw)
        return {
            b: {
                "design": designs[b],
                "feasible": designs[b] is not None,
                "own_pool_feasible": designs[b] is not None if method in ("AG", "TO") else False,
                "pool_fallback": False,
            }
            for b in budgets
        }

    if method in ("MG", "KMB"):
        designs = budget_networks(surface, guide_edges, reference, shared_list, budgets, **common_kw)
        return {
            b: {
                "design": designs[b],
                "feasible": designs[b] is not None,
                "own_pool_feasible": False,
                "pool_fallback": True,
            }
            for b in budgets
        }

    if method == "AD":
        if not ad_routes:
            return {
                b: {"design": None, "feasible": False, "own_pool_feasible": False, "pool_fallback": False}
                for b in budgets
            }
        ad_list = [ad_routes[p] for p in pairs]
        designs = budget_networks(surface, guide_edges, reference, ad_list, budgets, **common_kw)
        return {
            b: {
                "design": designs[b],
                "feasible": designs[b] is not None,
                "own_pool_feasible": designs[b] is not None,
                "pool_fallback": False,
            }
            for b in budgets
        }

    if method == "PG":
        if not guide_edges:
            return {
                b: {"design": None, "feasible": False, "own_pool_feasible": False, "pool_fallback": False}
                for b in budgets
            }
        own_routes = pg_pool_routes(surface, guide_edges, p_pool, r_pool)
        own_list = [own_routes[p] for p in pairs]
        own_designs = budget_networks(surface, guide_edges, reference, own_list, budgets, **common_kw)
        if all(own_designs[b] is not None for b in budgets):
            return {
                b: {
                    "design": own_designs[b],
                    "feasible": True,
                    "own_pool_feasible": True,
                    "pool_fallback": False,
                }
                for b in budgets
            }
        # Fallback to shared A* pool per seed when any required budget misses the length band on own pool.
        shared_designs = budget_networks(surface, guide_edges, reference, shared_list, budgets, **common_kw)
        out = {}
        for b in budgets:
            if own_designs[b] is not None:
                out[b] = {
                    "design": own_designs[b],
                    "feasible": True,
                    "own_pool_feasible": True,
                    "pool_fallback": False,
                }
            else:
                out[b] = {
                    "design": shared_designs[b],
                    "feasible": shared_designs[b] is not None,
                    "own_pool_feasible": False,
                    "pool_fallback": True,
                }
        return out

    raise ValueError(f"Unknown method: {method}")


def trim_native_skeleton(surface, skeleton_net: Network, trace: np.ndarray, target_km: float) -> Network:
    """Iteratively drop weakest-trace road chains while preserving terminal connectivity and stripping dangling leaves."""
    terminals = set(surface.nodes)
    edges = set(skeleton_net.edges)
    attached = set(skeleton_net.attached)
    total_km = sum(surface.length(*e) for e in edges) / 1000.0
    trace_flat = trace.ravel()

    while total_km > target_km + 1e-9:
        chains = road_chains(edges, terminals)
        if not chains:
            break
        candidates = []
        for ch in chains:
            pts = sorted(set(int(u) for u in ch))
            mean_tr = float(trace_flat[pts].mean()) if pts else 0.0
            candidates.append((mean_tr, -len(ch), tuple(int(u) for u in ch)))
        candidates.sort()
        removed = False
        for _, _, ch in candidates:
            rem_edges = edges - path_edges(ch)
            rem_edges = prune_leaves(set(rem_edges), terminals)
            cand_net = Network(rem_edges, attached)
            if terminals_linked(cand_net, surface.nodes):
                edges = rem_edges
                total_km = sum(surface.length(*e) for e in edges) / 1000.0
                removed = True
                break
        if not removed:
            break
    return Network(edges, attached)


def run_d5_closure_adaptation(
    surface,
    closed_surface,
    base_agents: dict,
    pg_variant: PGVariant,
    seed: int,
    ckpt_path,
    orig_designs: dict,
    food_cache: dict,
    budgets: list[int],
    include_deterministic: bool = True,
) -> list[dict]:
    """Run D5 post-closure adaptation (AG, TO, PG_continue, PG_restart) on a closed surface."""
    closed_routes, closed_ref = reference_paths(closed_surface, cache_dir=None)
    results = []

    if include_deterministic:
        ag_guide = baseline_edges("astar", closed_surface, closed_routes, closed_ref)
        for m_name, guide in (("AG_adapt", ag_guide), ("TO_adapt", None)):
            built = build_design_with_pool_rule(closed_surface, m_name[:2], closed_ref, closed_routes, guide, budgets)
            for b in budgets:
                rec = built[b]
                orig = orig_designs[(m_name[:2], "", b)]
                net = rec["design"].network if rec["design"] is not None else None
                results.append(dict(method=m_name, seed="", budget_km=b, adapted_net=net, orig_net=orig, feasible=rec["feasible"], pool_fallback=rec["pool_fallback"]))

    pg_settings = pg_variant.to_agent_settings(base_agents)
    decay = pg_settings["decay_rate"]

    # Continue 100 steps from saved checkpoint using restore(..., closure=True)
    sim_cont = SlimeMoldSimulation(closed_surface, pg_settings, np.random.default_rng(seed), decay,
                                   initial=ckpt_path, closure=True, food_cache=food_cache)
    for _ in range(100):
        sim_cont.step()
    cont_skel = extract_network(closed_surface, sim_cont.trace, pg_settings["connector_m"], "skeleton_core")
    cont_built = build_design_with_pool_rule(
        closed_surface, "PG", closed_ref, closed_routes, cont_skel.edges, budgets,
        pool_mode="own_guided", p_pool=pg_variant.p_pool, r_pool=pg_variant.r_pool,
    )
    for b in budgets:
        rec = cont_built[b]
        net = rec["design"].network if rec["design"] is not None else None
        results.append(dict(method="PG_continue", seed=seed, budget_km=b, adapted_net=net,
                            orig_net=orig_designs[("PG", seed, b)], feasible=rec["feasible"],
                            pool_fallback=rec["pool_fallback"]))

    # Restart from scratch on closed_surface
    sim_rst = SlimeMoldSimulation(closed_surface, pg_settings, np.random.default_rng(seed), decay,
                                  food_cache=food_cache)
    for _ in range(pg_variant.steps):
        sim_rst.step()
    rst_skel = extract_network(closed_surface, sim_rst.trace, pg_settings["connector_m"], "skeleton_core")
    rst_built = build_design_with_pool_rule(
        closed_surface, "PG", closed_ref, closed_routes, rst_skel.edges, budgets,
        pool_mode="own_guided", p_pool=pg_variant.p_pool, r_pool=pg_variant.r_pool,
    )
    for b in budgets:
        rec = rst_built[b]
        net = rec["design"].network if rec["design"] is not None else None
        results.append(dict(method="PG_restart", seed=seed, budget_km=b, adapted_net=net,
                            orig_net=orig_designs[("PG", seed, b)], feasible=rec["feasible"],
                            pool_fallback=rec["pool_fallback"]))
    return results
