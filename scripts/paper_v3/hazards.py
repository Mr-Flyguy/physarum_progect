"""Hazard probability fields, centre sampling, compact trial evaluation, and D2 mechanism metrics."""

from __future__ import annotations

from collections import defaultdict
import math

import numpy as np
from scipy.spatial import cKDTree

from lunar.budget import ring_separation_metrics
from lunar.budget_experiment import _geometric_midpoint, own_path_site_scenario
from lunar.network import edge, evaluate, station_hull_distance
from lunar.resilience import Observation, RoadGraph, summarize


CENTRE_MARGIN_M = 5000.0
MODELS = ("U", "T", "R")


def centre_pool_and_probs(surface, model: str, hull_m: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Return candidate centre cell indices (<= 5 km from station hull) and normalized weights."""
    if hull_m is None:
        hull_m = station_hull_distance(surface, surface.allowed)
    pool = np.flatnonzero(surface.allowed.ravel() & (hull_m.ravel() <= CENTRE_MARGIN_M))
    if not pool.size:
        raise ValueError("Empty hazard centre pool")
    if model == "U":
        weights = np.ones(pool.size, dtype=np.float64)
    elif model == "T":
        weights = np.maximum(surface.cost.ravel()[pool].astype(np.float64) - 1.0, 0.0)
    elif model == "R":
        ra = surface.prepared.arrays.get("rock_fraction")
        if ra is None:
            raise ValueError("Prepared array 'rock_fraction' is required for model R")
        weights = np.maximum(np.nan_to_num(ra.ravel()[pool].astype(np.float64), nan=0.0), 0.0)
    else:
        raise ValueError(f"Unknown hazard model: {model}")
    total = float(weights.sum())
    if not math.isfinite(total) or total <= 0.0:
        raise ValueError(f"Non-positive probability mass for hazard model {model}")
    probs = weights / total
    return pool, probs


def sample_centres(pool: np.ndarray, probs: np.ndarray, trials: int, max_k: int, seed: int) -> np.ndarray:
    """Sample max_k distinct centres per trial without replacement proportional to probs."""
    if int(np.count_nonzero(probs > 0)) < max_k:
        raise ValueError(f"Fewer than {max_k} positive-weight candidate cells in pool")
    rng = np.random.default_rng(seed)
    cdf = np.cumsum(probs, dtype=np.float64)
    cdf[-1] = 1.0
    out = np.empty((trials, max_k), dtype=np.int64)
    # Rejection against already-chosen items keeps exact sequential conditional weights
    # p[x] / (1 - sum(p[chosen])) while staying O(trials * max_k log |pool|) even for |pool| ~ 200k.
    draws = rng.random((trials, max_k))
    cand_indices = np.searchsorted(cdf, draws, side="right")
    cand_indices = np.minimum(cand_indices, len(pool) - 1)
    for t in range(trials):
        chosen: list[int] = []
        chosen_set: set[int] = set()
        for j in range(max_k):
            idx = int(cand_indices[t, j])
            while idx in chosen_set:
                idx = int(min(len(pool) - 1, np.searchsorted(cdf, rng.random(), side="right")))
            chosen.append(idx)
            chosen_set.add(idx)
        out[t] = pool[chosen]
    return out


def hazard_hit_map(surface, model: str, square_side_cells: int = 21, hull_m: np.ndarray | None = None) -> np.ndarray:
    """Exact cell hit probability map obtained by convolving P_model with a square_side x square_side window."""
    if square_side_cells < 1 or square_side_cells % 2 == 0:
        raise ValueError("square_side_cells must be a positive odd integer")
    pool, probs = centre_pool_and_probs(surface, model, hull_m=hull_m)
    prob_map = np.zeros(surface.shape, dtype=np.float64)
    prob_map.ravel()[pool] = probs
    half = (square_side_cells - 1) // 2
    padded = np.pad(prob_map, ((half, half), (half, half)), mode="constant", constant_values=0.0)
    cs = np.pad(padded, ((1, 0), (1, 0)), mode="constant", constant_values=0.0).cumsum(axis=0).cumsum(axis=1)
    s = square_side_cells
    return cs[s:, s:] - cs[:-s, s:] - cs[s:, :-s] + cs[:-s, :-s]


def mission_weights(surface) -> np.ndarray:
    """Weights of trips B -> target matching targets.csv."""
    return np.array([float(t["weight"]) for t in surface.terminals[1:]], dtype=np.float64)


def compact_from_distances(distances: np.ndarray, intact: np.ndarray, n_targets: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compress full trial x pair distance matrices into uint8/uint8/float16 summaries."""
    finite = np.isfinite(distances)
    reachable_count = finite.sum(axis=1).astype(np.uint8)
    # First (n_targets) entries of upper-triangle pairs (0, 1..n_targets) are base -> target trips.
    trip_hits = finite[:, :n_targets].astype(np.uint8)
    bits = (1 << np.arange(n_targets, dtype=np.uint8))
    trip_mask = (trip_hits @ bits).astype(np.uint8)
    extra = np.zeros_like(distances, dtype=np.float64)
    np.subtract(distances, intact[None, :], where=finite, out=extra)
    with np.errstate(divide="ignore", invalid="ignore"):
        mean_detour = np.where(reachable_count > 0, extra.sum(axis=1) / np.maximum(reachable_count, 1), np.nan)
    return reachable_count, trip_mask, mean_detour.astype(np.float16)


def summarize_compact(
    reachable_counts: list[np.ndarray] | np.ndarray,
    trip_masks: list[np.ndarray] | np.ndarray,
    weights: np.ndarray,
    n_pairs: int,
    mean_detour_km: list[np.ndarray] | np.ndarray | None = None,
) -> dict[str, float]:
    """Compute scalar availability metrics directly from compact trial arrays."""
    if isinstance(reachable_counts, np.ndarray):
        rc = reachable_counts.ravel()
        tm = np.asarray(trip_masks).ravel()
        md = np.asarray(mean_detour_km, dtype=np.float64).ravel() if mean_detour_km is not None else None
    else:
        rc = np.concatenate([np.atleast_1d(x) for x in reachable_counts])
        tm = np.concatenate([np.atleast_1d(x) for x in trip_masks])
        md = np.concatenate([np.atleast_1d(np.asarray(x, dtype=np.float64)) for x in mean_detour_km]) if mean_detour_km is not None else None

    w_norm = weights / weights.sum()
    bit_mat = ((tm[:, None] >> np.arange(len(weights), dtype=np.uint8)) & 1).astype(np.float64)
    weighted_trip_share = float((bit_mat @ w_norm).mean())
    detour_mean = None
    if md is not None:
        valid = np.isfinite(md) & (rc > 0)
        total_rc = int(rc[valid].sum())
        if total_rc > 0:
            detour_mean = float(np.sum(md[valid] * rc[valid]) / total_rc)
    return {
        "trials_total": int(rc.size),
        "reachable_share": float(rc.mean() / n_pairs),
        "all_connected_share": float(np.mean(rc == n_pairs)),
        "weighted_trip_share": weighted_trip_share,
        "mean_detour_km": detour_mean,
    }


def _chain_bitmasks_for_centres(surface, roads: RoadGraph, centres: np.ndarray, half_cells: int) -> tuple[list[int], np.ndarray]:
    """Return bitmask of failed roads per unique centre location reshaped to centres.shape."""
    if not roads.cell_roads:
        return [], np.zeros(centres.shape, dtype=int)
    cells = np.array(sorted(roads.cell_roads), dtype=np.int64)
    cell_masks = []
    for c in cells:
        mask = 0
        for r in roads.cell_roads[int(c)]:
            mask |= 1 << int(r)
        cell_masks.append(mask)
    unique, inverse = np.unique(centres.ravel(), return_inverse=True)
    locations = np.column_stack(np.divmod(unique, surface.w))
    cell_rc = np.column_stack(np.divmod(cells, surface.w))
    nearby = cKDTree(cell_rc).query_ball_point(locations, half_cells, p=np.inf)
    impacted = []
    for ids in nearby:
        m = 0
        for j in ids:
            m |= cell_masks[j]
        impacted.append(m)
    return impacted, inverse.reshape(centres.shape)


def _bitmask_to_list(mask: int, n_chains: int) -> tuple[int, ...]:
    failed = []
    m = int(mask)
    while m:
        lsb = m & -m
        idx = lsb.bit_length() - 1
        if idx < n_chains:
            failed.append(idx)
        m ^= lsb
    return tuple(failed)


def evaluate_network_suite(
    surface,
    net,
    reference: np.ndarray,
    energy_settings: dict,
    centres_by_model: dict[str, np.ndarray],
    size_counts: dict[int, list[int]],
    random_trials: int = 0,
    random_counts: tuple[int, ...] = (1, 2, 3),
    failure_seed: int = 40221,
    include_own_site: bool = True,
) -> dict:
    """Evaluate one network across U/T/R size x k grid, random failures, and own_path_site using compact outputs."""
    roads = RoadGraph(surface, net)
    intact = roads.distances()
    metrics, _ = evaluate(surface, net, reference, energy_settings)
    n_chains = len(roads.chains)
    n_targets = len(surface.terminals) - 1
    n_pairs = len(intact)
    m_weights = mission_weights(surface)

    # Distance matrix cache keyed by failed-road bitmask shares work across U, T, R and all sizes.
    dist_cache: dict[int, np.ndarray] = {0: intact}
    summary_rows = []
    compact_arrays: dict[tuple[str, int, int], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    def _get_dist(mask: int) -> np.ndarray:
        res = dist_cache.get(mask)
        if res is None:
            res = roads.distances(_bitmask_to_list(mask, n_chains))
            dist_cache[mask] = res
        return res

    # Store intact row once
    intact_rc, intact_tm, intact_md = compact_from_distances(intact[None, :], intact, n_targets)
    intact_summary = summarize_compact(intact_rc, intact_tm, m_weights, n_pairs, intact_md)
    summary_rows.append(
        dict(
            damage="intact",
            hazard_model="none",
            square_side_cells=0,
            cuts=0,
            trials_hit=0,
            mean_roads_lost=0.0,
            mean_failed_road_km=0.0,
            **intact_summary,
        )
    )

    # Spatial square scenarios per hazard model and square size
    sizes_sorted = sorted(size_counts)
    for model, centres in centres_by_model.items():
        max_k = max(max(ks) for ks in size_counts.values())
        trials = centres.shape[0]
        c_slice = centres[:, :max_k]
        for side in sizes_sorted:
            half = (side - 1) // 2
            impacted, trial_idx = _chain_bitmasks_for_centres(surface, roads, c_slice, half)
            ks_needed = sorted(size_counts[side])
            ks_set = set(ks_needed)
            cum_masks = [0] * trials
            for k_idx in range(max_k):
                k = k_idx + 1
                col = trial_idx[:, k_idx]
                for t in range(trials):
                    if impacted:
                        cum_masks[t] |= impacted[int(col[t])]
                if k not in ks_set:
                    continue
                d_mat = np.empty((trials, n_pairs), dtype=np.float64)
                roads_lost = np.empty(trials, dtype=np.float64)
                failed_km = np.empty(trials, dtype=np.float64)
                hits = 0
                for t in range(trials):
                    m = cum_masks[t]
                    d_mat[t] = _get_dist(m)
                    if m:
                        hits += 1
                        f_list = _bitmask_to_list(m, n_chains)
                        roads_lost[t] = len(f_list)
                        failed_km[t] = float(roads.lengths[list(f_list)].sum())
                    else:
                        roads_lost[t] = 0.0
                        failed_km[t] = 0.0
                rc, tm, md = compact_from_distances(d_mat, intact, n_targets)
                compact_arrays[(model, side, k)] = (rc, tm, md)
                sc = summarize_compact(rc, tm, m_weights, n_pairs, md)
                summary_rows.append(
                    dict(
                        damage="shared_squares",
                        hazard_model=model,
                        square_side_cells=side,
                        cuts=k,
                        trials_hit=hits,
                        mean_roads_lost=float(roads_lost.mean()),
                        mean_failed_road_km=float(failed_km.mean()),
                        **sc,
                    )
                )

    if random_trials > 0:
        for damage, k, distances, mean_lost, mean_km in roads.scenarios(random_counts, random_trials, failure_seed, None):
            if damage == "intact":
                continue
            rc, tm, md = compact_from_distances(distances, intact, n_targets)
            sc = summarize_compact(rc, tm, m_weights, n_pairs, md)
            summary_rows.append(
                dict(
                    damage=damage,
                    hazard_model="none",
                    square_side_cells=0,
                    cuts=k,
                    trials_hit=int(distances.shape[0]),
                    mean_roads_lost=float(mean_lost),
                    mean_failed_road_km=float(mean_km),
                    **sc,
                )
            )

    if include_own_site:
        ids = [t["id"] for t in surface.terminals]
        if {"B", "A"} <= set(ids):
            b_node = surface.nodes[ids.index("B")]
            a_node = surface.nodes[ids.index("A")]
            _, cuts, distances, lost, lost_km, hits = own_path_site_scenario(surface, net, roads, b_node, a_node)
            rc, tm, md = compact_from_distances(distances, intact, n_targets)
            sc = summarize_compact(rc, tm, m_weights, n_pairs, md)
            summary_rows.append(
                dict(
                    damage="own_path_site",
                    hazard_model="none",
                    square_side_cells=0,
                    cuts=cuts,
                    trials_hit=int(hits),
                    mean_roads_lost=float(lost),
                    mean_failed_road_km=float(lost_km),
                    **sc,
                )
            )

    intact_mean_trip_km = float(intact.mean()) if np.isfinite(intact).all() else math.inf
    return dict(
        roads=roads,
        metrics=metrics,
        intact=intact,
        intact_mean_trip_km=intact_mean_trip_km,
        summary_rows=summary_rows,
        compact_arrays=compact_arrays,
    )


def compute_parallel_share(surface, roads: RoadGraph, threshold_m: float = 2520.0) -> float:
    """Fraction of total road length within threshold_m of a non-adjacent road of the same network."""
    chains = roads.chains
    total_km = float(roads.lengths.sum())
    if len(chains) < 2 or total_km <= 0.0:
        return 0.0
    endpoints = [{int(c[0]), int(c[-1])} for c in chains]
    # Build one global spatial index over all road vertices annotated by chain index.
    all_pts = []
    pt_chain = []
    for cid, chain in enumerate(chains):
        unique_cells = sorted(set(int(u) for u in chain))
        rc = np.column_stack(np.divmod(np.asarray(unique_cells, dtype=np.int64), surface.w))
        all_pts.append(rc)
        pt_chain.extend([cid] * len(unique_cells))
    pts_arr = np.vstack(all_pts)
    pt_chain_arr = np.asarray(pt_chain, dtype=np.int32)
    tree = cKDTree(pts_arr)
    radius_cells = threshold_m / surface.cell
    parallel_km = 0.0
    for cid, chain in enumerate(chains):
        if len(chain) < 2:
            continue
        mids = np.array(
            [[(u // surface.w + v // surface.w) * 0.5, (u % surface.w + v % surface.w) * 0.5] for u, v in zip(chain, chain[1:])],
            dtype=np.float64,
        )
        edge_lens = np.array([surface.length(u, v) / 1000.0 for u, v in zip(chain, chain[1:])], dtype=np.float64)
        ep = endpoints[cid]
        nearby_lists = tree.query_ball_point(mids, r=radius_cells, p=2.0)
        for idx, cand_ids in enumerate(nearby_lists):
            if not cand_ids:
                continue
            mid = mids[idx]
            hit = False
            for pid in cand_ids:
                other = int(pt_chain_arr[pid])
                if other != cid and ep.isdisjoint(endpoints[other]):
                    if math.hypot(pts_arr[pid, 0] - mid[0], pts_arr[pid, 1] - mid[1]) * surface.cell < threshold_m:
                        hit = True
                        break
            if hit:
                parallel_km += float(edge_lens[idx])
    return float(parallel_km / total_km)


def compute_network_mechanism(
    surface,
    net,
    roads: RoadGraph,
    ring_legs: list | None,
    hit_maps: dict[str, np.ndarray],
    summary_rows: list[dict],
    square_side_m: float = 5040.0,
) -> dict:
    """Compute D2 mechanism indicators (exposure U/T/R, hits, parallel_share, ring separation)."""
    res = {}
    for model, hit_map in hit_maps.items():
        flat_map = hit_map.ravel()
        num = 0.0
        den = 0.0
        for u, exp_km in roads.cell_exposure.items():
            num += exp_km * float(flat_map[u])
            den += exp_km
        res[f"exposure_{model}"] = float(1000.0 * num / den) if den > 0 else 0.0

    res["parallel_share"] = compute_parallel_share(surface, roads, threshold_m=0.5 * square_side_m)
    ring_sep = ring_separation_metrics(surface, ring_legs, square_side_m) if ring_legs else {}
    res["ring_sep_median_m"] = ring_sep.get("ring_sep_median_m")
    res["ring_vulnerable_share"] = ring_sep.get("ring_vulnerable_share")

    n_pairs = len(roads.distances())
    by_k1 = {
        r["hazard_model"]: r
        for r in summary_rows
        if r["damage"] == "shared_squares" and r["square_side_cells"] == round(square_side_m / surface.cell) and r["cuts"] == 1
    }
    for model in MODELS:
        r = by_k1.get(model)
        if r and r["trials_hit"] > 0:
            hit_frac = r["trials_hit"] / r["trials_total"]
            res[f"roads_per_hit_{model}"] = float(r["mean_roads_lost"] / hit_frac)
            res[f"pairs_lost_per_hit_{model}"] = float(((1.0 - r["reachable_share"]) * n_pairs) / hit_frac)
        else:
            res[f"roads_per_hit_{model}"] = None
            res[f"pairs_lost_per_hit_{model}"] = None
    # Convenience overall averages across U, T, R at k=1
    for field in ("roads_per_hit", "pairs_lost_per_hit"):
        vals = [res[f"{field}_{m}"] for m in MODELS if res[f"{field}_{m}"] is not None]
        res[field] = float(np.mean(vals)) if vals else None
    return res
