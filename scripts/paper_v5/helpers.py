"""Part S hazard samplers (S1-S3), geometry statistics, Tero selection, Part S/T bootstrap evaluation, and IO."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt
from skimage.morphology import convex_hull_image

from lunar.network import reference_paths, station_hull_distance
from scripts.paper_v3.hazards import mission_weights, sample_centres, summarize_compact
from scripts.paper_v3.stats import apply_holm
from scripts.paper_v4.helpers import (
    _select_by_metric,
    centre_pool_and_probs_radius,
    read_csv_typed,
    run_paired_bootstrap_batch,
    write_csv_rows,
    write_json_lf,
)
from scripts.paper_v4.protocol_v4 import D20_RADIUS_M, DEFAULT_BUDGETS, H2_MARGIN_PP, MODELS, TIE_BAND_PP

from .protocol_v5 import (
    S1_LAMBDAS_M,
    S2_SIGMA_M,
    S3_SEG_SQUARES,
    S3_SEGMENT_M,
    TERO_FALLBACK,
    V5_BOOTSTRAP_SEED,
)


def station_distance_map(surface) -> np.ndarray:
    """Euclidean distance (meters) from every cell to the nearest terminal cell."""
    st_mask = np.zeros(surface.shape, dtype=bool)
    st_mask.flat[surface.nodes] = True
    return distance_transform_edt(~st_mask) * float(surface.cell)


def s1_pool_and_probs(
    surface,
    lambda_m: float,
    square_side: int,
    d_st_m: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return walkable cells within 6*lambda whose square does not cover any station, with exp(-d_st/lambda) weights."""
    if square_side < 1 or square_side % 2 == 0:
        raise ValueError("square_side must be positive odd")
    if d_st_m is None:
        d_st_m = station_distance_map(surface)

    half = (square_side - 1) // 2
    protected = np.zeros(surface.shape, dtype=bool)
    for t in surface.terminals:
        tr, tc = int(t["row"]), int(t["col"])
        r0, r1 = max(0, tr - half), min(surface.h, tr + half + 1)
        c0, c1 = max(0, tc - half), min(surface.w, tc + half + 1)
        protected[r0:r1, c0:c1] = True

    mask = surface.allowed & (d_st_m <= 6.0 * float(lambda_m)) & (~protected)
    pool = np.flatnonzero(mask.ravel())
    if not pool.size:
        raise ValueError(f"Empty S1 pool for lambda={lambda_m}, square_side={square_side}")
    weights = np.exp(-d_st_m.ravel()[pool] / float(lambda_m))
    probs = weights / float(weights.sum())
    return pool, probs


def s1_weight_grid(surface, lambda_m: float, d_st_m: np.ndarray | None = None) -> np.ndarray:
    """Normalized exp(-d_st/lambda) spatial weight surface on walkable cells with d_st <= 6*lambda."""
    if d_st_m is None:
        d_st_m = station_distance_map(surface)
    mask = surface.allowed & (d_st_m <= 6.0 * float(lambda_m))
    w = np.zeros(surface.shape, dtype=np.float64)
    w[mask] = np.exp(-d_st_m[mask] / float(lambda_m))
    tot = float(w.sum())
    if tot > 0:
        w /= tot
    return w


def sample_s1_near_station_centres(
    surface,
    lambda_m: float,
    square_side: int,
    trials: int,
    max_k: int,
    seed: int,
    d_st_m: np.ndarray | None = None,
) -> np.ndarray:
    """Sample distinct near-station hazard centres avoiding station protection pads."""
    pool, probs = s1_pool_and_probs(surface, lambda_m, square_side, d_st_m=d_st_m)
    return sample_centres(pool, probs, trials=trials, max_k=max_k, seed=int(seed))


def sample_s2_clustered_centres(
    surface,
    model: str,
    trials: int,
    max_events: int,
    seed: int,
    sigma_m: float = S2_SIGMA_M,
    hull_m: np.ndarray | None = None,
) -> np.ndarray:
    """Sample (trials, 3*max_events) clustered impact centres ordered by event [p0, c0a, c0b, p1, ...]."""
    pool, probs = centre_pool_and_probs_radius(surface, model, D20_RADIUS_M, hull_m=hull_m)
    parents = sample_centres(pool, probs, trials=trials, max_k=max_events, seed=int(seed))
    rng = np.random.default_rng(int(seed) + 100000)
    sigma_cells = float(sigma_m) / float(surface.cell)
    dr = np.rint(rng.normal(0.0, sigma_cells, size=(trials, max_events, 2))).astype(np.int64)
    dc = np.rint(rng.normal(0.0, sigma_cells, size=(trials, max_events, 2))).astype(np.int64)

    pr, pc = np.divmod(parents, surface.w)
    out = np.empty((trials, 3 * max_events), dtype=np.int64)
    for e_idx in range(max_events):
        out[:, 3 * e_idx] = parents[:, e_idx]
        for child_j in range(2):
            cr = np.clip(pr[:, e_idx] + dr[:, e_idx, child_j], 0, surface.h - 1)
            cc = np.clip(pc[:, e_idx] + dc[:, e_idx, child_j], 0, surface.w - 1)
            out[:, 3 * e_idx + 1 + child_j] = cr * surface.w + cc
    return out


def sample_s3_elongated_centres(
    surface,
    model: str,
    trials: int,
    max_events: int,
    seed: int,
    segment_m: float = S3_SEGMENT_M,
    squares_per_event: int = S3_SEG_SQUARES,
    hull_m: np.ndarray | None = None,
) -> np.ndarray:
    """Sample (trials, squares_per_event*max_events) 10 km oriented line-of-squares centres ordered by event."""
    pool, probs = centre_pool_and_probs_radius(surface, model, D20_RADIUS_M, hull_m=hull_m)
    mids = sample_centres(pool, probs, trials=trials, max_k=max_events, seed=int(seed))
    rng = np.random.default_rng(int(seed) + 200000)
    thetas = rng.uniform(0.0, math.pi, size=(trials, max_events))

    mr, mc = np.divmod(mids, surface.w)
    offsets_cells = np.linspace(-0.5 * float(segment_m), 0.5 * float(segment_m), int(squares_per_event)) / float(surface.cell)
    out = np.empty((trials, int(squares_per_event) * max_events), dtype=np.int64)
    for e_idx in range(max_events):
        sin_t = np.sin(thetas[:, e_idx])[:, None]
        cos_t = np.cos(thetas[:, e_idx])[:, None]
        rr = np.clip(mr[:, e_idx : e_idx + 1] + np.rint(offsets_cells[None, :] * sin_t).astype(np.int64), 0, surface.h - 1)
        cc = np.clip(mc[:, e_idx : e_idx + 1] + np.rint(offsets_cells[None, :] * cos_t).astype(np.int64), 0, surface.w - 1)
        out[:, e_idx * squares_per_event : (e_idx + 1) * squares_per_event] = rr * surface.w + cc
    return out


def compute_geometry_v5(surface, ref_matrix: np.ndarray | None = None) -> dict:
    """Compute station convex hull area, D5 hull-interior vs belt shares, and inter-station distance stats."""
    cell_km2 = (float(surface.cell) / 1000.0) ** 2
    stations_mask = np.zeros(surface.shape, dtype=bool)
    stations_mask.flat[surface.nodes] = True
    hull_poly = convex_hull_image(stations_mask)
    hull_m = station_hull_distance(surface, surface.allowed)

    d5_mask = surface.allowed & (hull_m <= 5000.0)
    d5_inside = d5_mask & (hull_m <= 0.0)
    d5_belt = d5_mask & (hull_m > 0.0) & (hull_m <= 5000.0)
    d5_cells = int(d5_mask.sum())
    in_cells = int(d5_inside.sum())
    belt_cells = int(d5_belt.sum())

    if ref_matrix is None:
        _, ref_matrix = reference_paths(surface)

    euclid_pairs = []
    geodesic_pairs = []
    n_t = len(surface.terminals)
    for i in range(n_t):
        ti = surface.terminals[i]
        for j in range(i + 1, n_t):
            tj = surface.terminals[j]
            d_eu = math.hypot(int(ti["row"]) - int(tj["row"]), int(ti["col"]) - int(tj["col"])) * float(surface.cell) / 1000.0
            d_geo = float(ref_matrix[i, j]) / 1000.0
            pair_name = f"{ti['id']}-{tj['id']}"
            euclid_pairs.append({"pair": pair_name, "euclidean_km": d_eu, "geodesic_weighted_km": d_geo})
            geodesic_pairs.append(d_geo)

    eu_vals = [p["euclidean_km"] for p in euclid_pairs]
    return {
        "hull_polygon_cells": int(hull_poly.sum()),
        "hull_polygon_area_km2": float(hull_poly.sum() * cell_km2),
        "hull_walkable_area_km2": float((hull_poly & surface.allowed).sum() * cell_km2),
        "d5_total_cells": d5_cells,
        "d5_total_area_km2": float(d5_cells * cell_km2),
        "d5_inside_hull_cells": in_cells,
        "d5_inside_hull_area_km2": float(in_cells * cell_km2),
        "d5_in_5km_belt_cells": belt_cells,
        "d5_in_5km_belt_area_km2": float(belt_cells * cell_km2),
        "d5_inside_hull_share": float(in_cells / d5_cells) if d5_cells else 0.0,
        "d5_in_5km_belt_share": float(belt_cells / d5_cells) if d5_cells else 0.0,
        "station_min_euclidean_km": float(min(eu_vals)),
        "station_max_euclidean_km": float(max(eu_vals)),
        "station_min_geodesic_weighted_km": float(min(geodesic_pairs)),
        "station_max_geodesic_weighted_km": float(max(geodesic_pairs)),
        "station_pairs": euclid_pairs,
    }


def select_tero_variants(exp_rows: list[dict]) -> dict:
    """Apply admissibility on Stage TA and select TR_sel (D20) and TR_bal (min(D5, D20)); fallback on empty."""
    tr_rows = [r for r in exp_rows if r.get("arm_type") == "TR"]
    admissible = [r for r in tr_rows if bool(r.get("admissible"))]

    def _pick(metric_fn):
        if not admissible:
            return TERO_FALLBACK["variant_id"], "fallback_no_admissible"
        best = max(metric_fn(r) for r in admissible)
        band = [r for r in admissible if metric_fn(r) >= best - TIE_BAND_PP - 1e-12]
        winner = min(band, key=lambda r: (float(r["mean_trip_km"]), -metric_fn(r), str(r["variant_id"])))
        reason = "tiebreak_within_0.2pp_min_trip" if len(band) > 1 else "max_score_admissible"
        return str(winner["variant_id"]), reason

    sel_id, sel_reason = _pick(lambda r: float(r["score20_pp"]))
    bal_id, bal_reason = _pick(lambda r: min(float(r["score5_pp"]), float(r["score20_pp"])))

    role_to_variant = {"TR_sel": sel_id, "TR_bal": bal_id}
    unique_variants = list(dict.fromkeys([sel_id, bal_id]))
    coincided = sel_id == bal_id
    by_id = {str(r["variant_id"]): r for r in tr_rows}

    return {
        "selected": {
            "TR_sel": {"variant_id": sel_id, "reason": sel_reason, "row": by_id.get(sel_id)},
            "TR_bal": {"variant_id": bal_id, "reason": bal_reason, "row": by_id.get(bal_id)},
        },
        "role_to_variant": role_to_variant,
        "unique_variant_ids": unique_variants,
        "coincident_tr_sel_tr_bal": coincided,
        "admissible_count": len(admissible),
        "total_tero_variants": len(tr_rows),
    }


def _bootstrap_sig(spec: dict) -> str:
    return hashlib.sha256(json.dumps(spec, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def _make_test_row(family: str, arm_role: str, vid: str, ctrl: str, zone_or_scen: str, mod_or_p: str, side: int, k: int, b: int, st: dict, metric: str = "reachable_share") -> dict:
    return {
        "family": family,
        "part": "S" if zone_or_scen in ("S1", "S2", "S3") else "T",
        "arm": arm_role,
        "variant_id": vid,
        "control": ctrl,
        "scenario_or_zone": zone_or_scen,
        "model_or_param": mod_or_p,
        "square_side_cells": int(side),
        "k": int(k),
        "budget_km": int(b),
        "metric": metric,
        "pg_or_tr_mean": float(st["pg_mean"]),
        "control_mean": float(st["ref_mean"]),
        "difference_pp": float(st["difference_pp"]),
        "lower_95_pp": float(st["lower_95_pp"]),
        "upper_95_pp": float(st["upper_95_pp"]),
        "lower_90_pp": float(st["lower_90_pp"]),
        "upper_90_pp": float(st["upper_90_pp"]),
        "ci_95": f"[{st['lower_95_pp']:+.2f}, {st['upper_95_pp']:+.2f}]",
        "p_value": float(st["p_value"]),
        "p_holm": "",
        "significant_05": "",
        "non_inferior": "",
        "rel_loss_reduction": float(st["rel_loss_reduction"]) if math.isfinite(st["rel_loss_reduction"]) else None,
        "trials": int(st["trials"]),
        "seeds": int(st["pg_seeds"]),
    }


def _verdict_part_s(arm: str, rows: list[dict]) -> dict:
    total = len(rows)
    pos = [r for r in rows if float(r["p_holm"]) < 0.05 and float(r["difference_pp"]) > 0]
    neg = [r for r in rows if float(r["p_holm"]) < 0.05 and float(r["difference_pp"]) < 0]
    adv_lbl = "преимущество TR" if arm.startswith("TR") else "преимущество PG"
    if total > 0 and (3 * len(pos) >= 2 * total) and len(neg) == 0:
        verdict = adv_lbl
    elif total > 0 and (3 * len(neg) >= 2 * total) and len(pos) == 0:
        verdict = "преимущество AG"
    else:
        verdict = "смешанно"
    return {
        "total": total,
        "sig_pos": len(pos),
        "sig_neg": len(neg),
        "sig_total": len(pos) + len(neg),
        "non_sig": total - len(pos) - len(neg),
        "mean_diff_pp": float(np.mean([float(r["difference_pp"]) for r in rows])) if rows else 0.0,
        "verdict": verdict,
    }


def evaluate_part_s_bootstrap(
    compact_s: dict[tuple[str, int, str, str, int, int], list],
    arm_to_vid: dict[str, str],
    include_tr_arms: list[str],
    draws: int,
    seed: int = V5_BOOTSTRAP_SEED,
    cache_path: Path | None = None,
    fingerprint: str = "",
    pool=None,
) -> tuple[list[dict], dict]:
    """Run paired bootstrap for Part S confirmatory (PG_v3, PG_sel, TR_sel) x (S1, S2, S3) and descriptive rows."""
    sig = _bootstrap_sig({"fp": fingerprint, "arms": arm_to_vid, "tr": include_tr_arms, "draws": draws, "seed": seed})
    if cache_path and cache_path.is_file():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if cached.get("signature") == sig:
                return cached["rows"], cached["summary"]
        except (OSError, json.JSONDecodeError, KeyError):
            pass

    s_cell_specs = []
    for lam in S1_LAMBDAS_M:
        for side in (7, 21):
            for k in (3, 10):
                s_cell_specs.append(("S1", f"L{lam}", side, k))
    for mod in MODELS:
        for side in (7, 21):
            for k in (3, 9):
                s_cell_specs.append(("S2", mod, side, k))
    for mod in MODELS:
        for k in (6, 18):
            s_cell_specs.append(("S3", mod, 7, k))

    conf_arms = ["PG_v3", "PG_sel"] + (["TR_sel"] if "TR_sel" in include_tr_arms else [])
    desc_arms = ["PG_default"] + (["TR_bal"] if "TR_bal" in include_tr_arms else [])
    all_pg_tr_arms = conf_arms + desc_arms
    other_ctrls = ("AD", "MG", "TO")

    unique_jobs_map: dict[tuple, tuple] = {}
    spec_list = []

    def _enqueue(vid: str, ctrl: str, scen: str, mp: str, side: int, k: int, b: int) -> None:
        key = (vid, ctrl, scen, mp, int(side), int(k), int(b))
        if key not in unique_jobs_map:
            pg_items = compact_s.get((vid, b, scen, mp, side, k))
            ctrl_items = compact_s.get((ctrl, b, scen, mp, side, k))
            if not pg_items or not ctrl_items:
                return
            pg_rc = np.stack([np.asarray(x[0], dtype=np.uint8) for x in pg_items], axis=0)
            ctrl_rc = np.stack([np.asarray(x[0], dtype=np.uint8) for x in ctrl_items], axis=0)
            c_seed = seed + len(spec_list) * 19
            spec_list.append((key, pg_rc, ctrl_rc, 15, draws, c_seed, 250))
            unique_jobs_map[key] = spec_list[-1]

    for b in DEFAULT_BUDGETS:
        for scen, mp, side, k in s_cell_specs:
            for arm in all_pg_tr_arms:
                vid = arm_to_vid[arm]
                _enqueue(vid, "AG", scen, mp, side, k, b)
                for ctrl in other_ctrls:
                    _enqueue(vid, ctrl, scen, mp, side, k, b)

    boot_res = run_paired_bootstrap_batch(spec_list, pool=pool)

    conf_rows: list[dict] = []
    desc_rows: list[dict] = []
    families_summary: dict[str, dict] = {}

    for arm in conf_arms:
        vid = arm_to_vid[arm]
        for scen in ("S1", "S2", "S3"):
            fam_name = f"{scen}_{arm}"
            frows = []
            for b in DEFAULT_BUDGETS:
                for sc, mp, side, k in s_cell_specs:
                    if sc != scen:
                        continue
                    st = boot_res.get((vid, "AG", sc, mp, side, k, b))
                    if st is not None:
                        frows.append(_make_test_row(fam_name, arm, vid, "AG", sc, mp, side, k, b, st))
            apply_holm(frows)
            conf_rows.extend(frows)
            families_summary[fam_name] = _verdict_part_s(arm, frows)

    for b in DEFAULT_BUDGETS:
        for sc, mp, side, k in s_cell_specs:
            for arm in desc_arms:
                vid = arm_to_vid[arm]
                st = boot_res.get((vid, "AG", sc, mp, side, k, b))
                if st is not None:
                    desc_rows.append(_make_test_row("DESC_S", arm, vid, "AG", sc, mp, side, k, b, st))
            for arm in all_pg_tr_arms:
                vid = arm_to_vid[arm]
                for ctrl in other_ctrls:
                    st = boot_res.get((vid, ctrl, sc, mp, side, k, b))
                    if st is not None:
                        desc_rows.append(_make_test_row("DESC_S", arm, vid, ctrl, sc, mp, side, k, b, st))

    all_rows = conf_rows + desc_rows
    if cache_path is not None:
        write_json_lf(cache_path, {"signature": sig, "rows": all_rows, "summary": families_summary})
    return all_rows, families_summary


def evaluate_part_t_bootstrap(
    compact_tb: dict[tuple[str, int, str, str, int], list],
    tr_role_to_vid: dict[str, str],
    v4_role_to_vid: dict[str, str],
    k_eq_vals: tuple[int, int],
    draws: int,
    seed: int = V5_BOOTSTRAP_SEED + 300000,
    cache_path: Path | None = None,
    fingerprint: str = "",
    pool=None,
) -> tuple[list[dict], dict]:
    """Run paired bootstrap for T1, T2a, T2b, T3, plus descriptive TR comparisons and D20 k_eq."""
    sig = _bootstrap_sig({"fp": fingerprint, "tr": tr_role_to_vid, "v4": v4_role_to_vid, "keq": list(k_eq_vals), "draws": draws, "seed": seed})
    if cache_path and cache_path.is_file():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if cached.get("signature") == sig:
                return cached["rows"], cached["summary"]
        except (OSError, json.JSONDecodeError, KeyError):
            pass

    tr_sel_vid = tr_role_to_vid["TR_sel"]
    tr_bal_vid = tr_role_to_vid["TR_bal"]
    pg_sel_vid = v4_role_to_vid["PG_sel"]
    pg_v3_vid = v4_role_to_vid["PG_v3"]

    spec_list = []
    seen = set()

    def _add(vid: str, ctrl: str, zone: str, mod: str, k: int, b: int) -> None:
        key = (vid, ctrl, zone, mod, int(k), int(b))
        if key in seen:
            return
        pg_items = compact_tb.get((vid, b, zone, mod, k))
        ctrl_items = compact_tb.get((ctrl, b, zone, mod, k))
        if not pg_items or not ctrl_items:
            return
        seen.add(key)
        pg_rc = np.stack([np.asarray(x[0], dtype=np.uint8) for x in pg_items], axis=0)
        ctrl_rc = np.stack([np.asarray(x[0], dtype=np.uint8) for x in ctrl_items], axis=0)
        c_seed = seed + len(spec_list) * 23
        spec_list.append((key, pg_rc, ctrl_rc, 15, draws, c_seed, 250))

    k3_eq, k10_eq = int(k_eq_vals[0]), int(k_eq_vals[1])
    for b in DEFAULT_BUDGETS:
        for mod in MODELS:
            for k in (3, 10):
                _add(tr_sel_vid, "AG", "D20", mod, k, b)
                _add(tr_bal_vid, "AG", "D20", mod, k, b)
                _add(tr_bal_vid, "AG", "D5", mod, k, b)
                _add(tr_sel_vid, "AG", "D5", mod, k, b)
                _add(pg_v3_vid, "AG", "D5", mod, k, b)
                _add(pg_v3_vid, "AG", "D20", mod, k, b)
                # Descriptive TR vs PG_v3, PG_sel, AD, MG, TO on D5 and D20
                for tr_vid in (tr_sel_vid, tr_bal_vid):
                    for ctrl_ref in (pg_v3_vid, pg_sel_vid, "AD", "MG", "TO"):
                        _add(tr_vid, ctrl_ref, "D5", mod, k, b)
                        _add(tr_vid, ctrl_ref, "D20", mod, k, b)
            for k in (k3_eq, k10_eq):
                for tr_vid in (tr_sel_vid, tr_bal_vid):
                    _add(tr_vid, "AG", "D20", mod, k, b)
                    for ctrl_ref in (pg_v3_vid, pg_sel_vid, "AD", "MG", "TO"):
                        _add(tr_vid, ctrl_ref, "D20", mod, k, b)

    boot_res = run_paired_bootstrap_batch(spec_list, pool=pool)

    def _get(fam, arm_role, vid, ctrl_name, ctrl_vid, zone, mod, k, b):
        st = boot_res.get((vid, ctrl_vid, zone, mod, k, b))
        if st is None:
            return None
        return _make_test_row(fam, arm_role, vid, ctrl_name, zone, mod, 21, k, b, st)

    t1 = [r for b in DEFAULT_BUDGETS for mod in MODELS for k in (3, 10) if (r := _get("T1", "TR_sel", tr_sel_vid, "AG", "AG", "D20", mod, k, b)) is not None]
    apply_holm(t1)

    t2a = []
    for b in DEFAULT_BUDGETS:
        for mod in MODELS:
            for k in (3, 10):
                r = _get("T2a", "TR_bal", tr_bal_vid, "AG", "AG", "D20", mod, k, b)
                if r is not None:
                    r["non_inferior"] = bool(r["lower_90_pp"] > H2_MARGIN_PP)
                    t2a.append(r)

    t2b = [r for b in DEFAULT_BUDGETS for mod in MODELS for k in (3, 10) if (r := _get("T2b", "TR_bal", tr_bal_vid, "AG", "AG", "D5", mod, k, b)) is not None]
    apply_holm(t2b)

    t3 = [r for b in DEFAULT_BUDGETS for mod in MODELS for k in (3, 10) if (r := _get("T3", "TR_sel", tr_sel_vid, "AG", "AG", "D5", mod, k, b)) is not None]
    apply_holm(t3)

    desc = []
    for b in DEFAULT_BUDGETS:
        for mod in MODELS:
            for k in (3, 10):
                for z in ("D5", "D20"):
                    if (r := _get("DESC_T_REF", "PG_v3", pg_v3_vid, "AG", "AG", z, mod, k, b)) is not None:
                        desc.append(r)
                for arm_r, vid in (("TR_sel", tr_sel_vid), ("TR_bal", tr_bal_vid)):
                    for cn, cv in (("PG_v3", pg_v3_vid), ("PG_sel", pg_sel_vid), ("AD", "AD"), ("MG", "MG"), ("TO", "TO")):
                        for z in ("D5", "D20"):
                            if (r := _get("DESC_T", arm_r, vid, cn, cv, z, mod, k, b)) is not None:
                                desc.append(r)
            for k in (k3_eq, k10_eq):
                for arm_r, vid in (("TR_sel", tr_sel_vid), ("TR_bal", tr_bal_vid)):
                    if (r := _get("DESC_T_KEQ", arm_r, vid, "AG", "AG", "D20", mod, k, b)) is not None:
                        desc.append(r)

    def _hst(rows):
        pos = [r for r in rows if float(r["p_holm"]) < 0.05 and float(r["difference_pp"]) > 0]
        neg = [r for r in rows if float(r["p_holm"]) < 0.05 and float(r["difference_pp"]) < 0]
        return {
            "total": len(rows),
            "sig_pos": len(pos),
            "sig_neg": len(neg),
            "sig_total": len(pos) + len(neg),
            "non_sig": len(rows) - len(pos) - len(neg),
            "mean_diff_pp": float(np.mean([float(r["difference_pp"]) for r in rows])) if rows else 0.0,
        }

    t1_st = _hst(t1)
    t2a_pass = sum(1 for r in t2a if r["non_inferior"] is True)
    t2a_st = {
        "total": len(t2a),
        "non_inferior_pass": t2a_pass,
        "non_inferior_fail": len(t2a) - t2a_pass,
        "mean_diff_pp": float(np.mean([float(r["difference_pp"]) for r in t2a])) if t2a else 0.0,
        "min_lower_90_pp": float(min(float(r["lower_90_pp"]) for r in t2a)) if t2a else 0.0,
    }
    t2b_st = _hst(t2b)
    t3_st = _hst(t3)

    if t2a_pass == 12 and t2b_st["sig_pos"] >= 6:
        t2_verdict = "подтверждён"
    elif t2a_pass >= 10 and t2b_st["sig_pos"] >= 3:
        t2_verdict = "частично"
    else:
        t2_verdict = "не подтверждён"

    summary = {"T1": t1_st, "T2a": t2a_st, "T2b": t2b_st, "T2_verdict": t2_verdict, "T3": t3_st}
    all_rows = t1 + t2a + t2b + t3 + desc
    if cache_path is not None:
        write_json_lf(cache_path, {"signature": sig, "rows": all_rows, "summary": summary})
    return all_rows, summary


def assert_v5_summary_matches_csv(tests_csv_path: Path, summary_v5: dict) -> None:
    """Read tests_v5.csv back with float casts and assert Holm counts strictly match summary_v5."""
    typed = read_csv_typed(
        tests_csv_path,
        float_cols=(
            "pg_or_tr_mean", "control_mean", "difference_pp",
            "lower_95_pp", "upper_95_pp", "lower_90_pp", "upper_90_pp",
            "p_value", "p_holm", "rel_loss_reduction",
        ),
        int_cols=("square_side_cells", "k", "budget_km", "trials", "seeds"),
        bool_cols=("significant_05", "non_inferior"),
    )
    for fam_name, st in summary_v5.get("part_s_families", {}).items():
        csv_sig = [r for r in typed if r["family"] == fam_name and r["p_holm"] is not None and r["p_holm"] < 0.05]
        if len(csv_sig) != int(st["sig_total"]):
            raise AssertionError(f"tests_v5.csv mismatch for {fam_name}: summary={st['sig_total']} csv={len(csv_sig)}")

    t_sec = summary_v5.get("part_t_families") or {}
    for fam_name in ("T1", "T2b", "T3"):
        if fam_name in t_sec:
            csv_sig = [r for r in typed if r["family"] == fam_name and r["p_holm"] is not None and r["p_holm"] < 0.05]
            expected = int(t_sec[fam_name]["sig_total"])
            if len(csv_sig) != expected:
                raise AssertionError(f"tests_v5.csv mismatch for {fam_name}: summary={expected} csv={len(csv_sig)}")
