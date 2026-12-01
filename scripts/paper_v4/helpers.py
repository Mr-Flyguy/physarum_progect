"""Domain-radius hazard fields, exposure/out-of-reach metrics, variant selection, bootstrap families, and CSV/JSON IO."""

from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from lunar.resilience import RoadGraph
from scripts.paper_v3.hazards import centre_pool_and_probs, hazard_hit_map
from scripts.paper_v3.stats import apply_holm, paired_bootstrap_compare, trial_metric_matrix

from .protocol_v4 import (
    AD_V4_PARAMS,
    CONTROLS,
    D5_RADIUS_M,
    D20_RADIUS_M,
    DEFAULT_BUDGETS,
    H2_MARGIN_PP,
    MODELS,
    OUT_OF_REACH_BUFFER_M,
    SQUARE_SIDE_CELLS,
    TIE_BAND_PP,
    V4_BOOTSTRAP_SEED,
    pg_v3_variant,
)
from scripts.paper_v3.protocol import default_pg_variant


def write_json_lf(path: Path, payload: dict) -> None:
    """Write JSON atomically with LF line endings matching .gitattributes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    tmp = path.with_name(f".{path.name}.tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    tmp.replace(path)


def write_csv_rows(path: Path, fieldnames: list[str], rows: list[dict], meta: dict | None = None) -> None:
    """Write CSV rows atomically, attaching provenance metadata columns when supplied."""
    path.parent.mkdir(parents=True, exist_ok=True)
    extra_cols = ["profile", "git_commit", "protocol_sha256"] if meta else []
    cols = list(fieldnames) + [c for c in extra_cols if c not in fieldnames]
    tmp = path.with_name(f".{path.name}.tmp")
    with tmp.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=cols)
        writer.writeheader()
        for r in rows:
            out = {k: r.get(k, "") for k in cols}
            if meta:
                for k in extra_cols:
                    out[k] = meta[k]
            writer.writerow(out)
    tmp.replace(path)


def read_csv_typed(
    path: Path,
    float_cols: tuple[str, ...] = (),
    int_cols: tuple[str, ...] = (),
    bool_cols: tuple[str, ...] = (),
) -> list[dict]:
    """Read CSV converting numeric and boolean fields explicitly (preventing string comparison bugs)."""
    if not path.is_file():
        return []
    fset, iset, bset = set(float_cols), set(int_cols), set(bool_cols)
    rows: list[dict] = []
    with path.open(newline="", encoding="utf-8") as fh:
        for raw in csv.DictReader(fh):
            row: dict = dict(raw)
            for k in iset:
                if k in row:
                    v = str(row[k]).strip()
                    row[k] = int(round(float(v))) if v not in ("", "None", "nan", "NaN") else None
            for k in fset:
                if k in row:
                    v = str(row[k]).strip()
                    row[k] = float(v) if v not in ("", "None") else None
            for k in bset:
                if k in row:
                    v = str(row[k]).strip().lower()
                    if v in ("true", "1", "yes"):
                        row[k] = True
                    elif v in ("false", "0", "no"):
                        row[k] = False
                    else:
                        row[k] = None
            rows.append(row)
    return rows


def centre_pool_and_probs_radius(
    surface,
    model: str,
    radius_m: float,
    hull_m: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return walkable centre indices within radius_m of station hull and normalized hazard weights."""
    from lunar.network import station_hull_distance

    if hull_m is None:
        hull_m = station_hull_distance(surface, surface.allowed)
    pool = np.flatnonzero(surface.allowed.ravel() & (hull_m.ravel() <= float(radius_m)))
    if not pool.size:
        raise ValueError(f"Empty hazard centre pool for radius_m={radius_m}")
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
        raise ValueError(f"Non-positive probability mass for model={model} at radius_m={radius_m}")
    return pool, weights / total


def hazard_hit_map_radius(
    surface,
    model: str,
    radius_m: float,
    square_side_cells: int = SQUARE_SIDE_CELLS,
    hull_m: np.ndarray | None = None,
) -> np.ndarray:
    """Exact cell hit probability map: 21x21 convolution of centre probability mass within radius_m."""
    if square_side_cells < 1 or square_side_cells % 2 == 0:
        raise ValueError("square_side_cells must be a positive odd integer")
    pool, probs = centre_pool_and_probs_radius(surface, model, radius_m, hull_m=hull_m)
    prob_map = np.zeros(surface.shape, dtype=np.float64)
    prob_map.ravel()[pool] = probs
    half = (square_side_cells - 1) // 2
    padded = np.pad(prob_map, ((half, half), (half, half)), mode="constant", constant_values=0.0)
    cs = np.pad(padded, ((1, 0), (1, 0)), mode="constant", constant_values=0.0).cumsum(axis=0).cumsum(axis=1)
    s = square_side_cells
    return cs[s:, s:] - cs[:-s, s:] - cs[s:, :-s] + cs[:-s, :-s]


def assert_radius5_matches_v3(surface, hull_m: np.ndarray | None = None) -> None:
    """Verify radius_m=5000 matches v3 centre_pool_and_probs and hazard_hit_map identically across U, T, R."""
    from lunar.network import station_hull_distance

    if hull_m is None:
        hull_m = station_hull_distance(surface, surface.allowed)
    for mod in MODELS:
        p3, pr3 = centre_pool_and_probs(surface, mod, hull_m=hull_m)
        p4, pr4 = centre_pool_and_probs_radius(surface, mod, D5_RADIUS_M, hull_m=hull_m)
        if not np.array_equal(p3, p4):
            raise AssertionError(f"Pool mismatch vs v3 at R=5000 for model {mod}")
        if not np.allclose(pr3, pr4, rtol=0.0, atol=1e-15):
            raise AssertionError(f"Probs mismatch vs v3 at R=5000 for model {mod}")
        h3 = hazard_hit_map(surface, mod, SQUARE_SIDE_CELLS, hull_m=hull_m)
        h4 = hazard_hit_map_radius(surface, mod, D5_RADIUS_M, SQUARE_SIDE_CELLS, hull_m=hull_m)
        if not np.allclose(h3, h4, rtol=0.0, atol=1e-15):
            raise AssertionError(f"Hit map mismatch vs v3 at R=5000 for model {mod}")


def out_of_reach_share(
    surface,
    edges,
    radius_m: float,
    buffer_m: float = OUT_OF_REACH_BUFFER_M,
    hull_flat: np.ndarray | None = None,
) -> float:
    """Fraction of road edge length whose endpoint max hull distance exceeds radius_m + buffer_m."""
    from lunar.network import station_hull_distance

    if hull_flat is None:
        hull_flat = station_hull_distance(surface, surface.allowed).ravel()
    edge_arr = np.asarray(sorted(edges) if not isinstance(edges, np.ndarray) else edges, dtype=np.int64)
    if edge_arr.size == 0:
        return 0.0
    edge_arr = edge_arr.reshape(-1, 2)
    thr = float(radius_m) + float(buffer_m)
    tot = 0.0
    out = 0.0
    for u, v in edge_arr.tolist():
        length_m = float(surface.length(u, v))
        tot += length_m
        if hull_flat[u] > thr or hull_flat[v] > thr:
            out += length_m
    return float(out / tot) if tot > 0.0 else 0.0


def compute_exposure_metrics(roads: RoadGraph, hit_map: np.ndarray) -> dict[str, float]:
    """Compute sum(hit_prob * cell_road_km) and normalized exposure per road length."""
    flat = hit_map.ravel()
    num = 0.0
    den = 0.0
    for cell_idx, exp_km in roads.cell_exposure.items():
        num += float(exp_km) * float(flat[cell_idx])
        den += float(exp_km)
    per_km = float(num / den) if den > 0.0 else 0.0
    return {
        "exposure": float(num),
        "total_km": float(den),
        "exposure_per_km": per_km,
        "exposure_norm_1000": float(1000.0 * per_km),
    }


def _select_by_metric(admissible: list[dict], metric_fn) -> tuple[str, str]:
    if not admissible:
        return default_pg_variant().variant_id, "fallback_no_admissible"
    best = max(metric_fn(r) for r in admissible)
    band = [r for r in admissible if metric_fn(r) >= best - TIE_BAND_PP - 1e-12]
    winner = min(
        band,
        key=lambda r: (float(r["mean_trip_km"]), -metric_fn(r), str(r["variant_id"])),
    )
    reason = "tiebreak_within_0.2pp_min_trip" if len(band) > 1 else "max_score_admissible"
    return str(winner["variant_id"]), reason


def select_v4_variants(exp_rows: list[dict]) -> dict:
    """Apply Stage A admissibility and select PG_sel (D20) and PG_bal (min(D5, D20))."""
    pg_rows = [r for r in exp_rows if r.get("arm_type") == "PG"]
    admissible = [r for r in pg_rows if bool(r.get("admissible"))]

    sel_id, sel_reason = _select_by_metric(admissible, lambda r: float(r["score20_pp"]))
    bal_id, bal_reason = _select_by_metric(
        admissible,
        lambda r: min(float(r["score5_pp"]), float(r["score20_pp"])),
    )

    v3_id = pg_v3_variant().variant_id
    def_id = default_pg_variant().variant_id
    role_to_variant = {
        "PG_sel": sel_id,
        "PG_bal": bal_id,
        "PG_v3": v3_id,
        "PG_default": def_id,
    }
    variant_to_roles: dict[str, list[str]] = {}
    for role, vid in role_to_variant.items():
        variant_to_roles.setdefault(vid, []).append(role)

    unique_variants = list(dict.fromkeys([sel_id, bal_id, v3_id, def_id]))
    coincidences = [roles for roles in variant_to_roles.values() if len(roles) > 1]

    by_id = {str(r["variant_id"]): r for r in pg_rows}
    return {
        "selected": {
            "PG_sel": {"variant_id": sel_id, "reason": sel_reason, "row": by_id.get(sel_id)},
            "PG_bal": {"variant_id": bal_id, "reason": bal_reason, "row": by_id.get(bal_id)},
            "PG_v3": {"variant_id": v3_id, "reason": "fixed_v3_winner", "row": by_id.get(v3_id)},
            "PG_default": {"variant_id": def_id, "reason": "fixed_default", "row": by_id.get(def_id)},
        },
        "role_to_variant": role_to_variant,
        "variant_to_roles": variant_to_roles,
        "unique_variant_ids": unique_variants,
        "coincident_arms": coincidences,
        "admissible_count": len(admissible),
        "total_pg_variants": len(pg_rows),
    }


def _bootstrap_signature(payload_spec: dict) -> str:
    raw = json.dumps(payload_spec, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _worker_bootstrap_task(job: tuple) -> tuple:
    """Top-level worker running chunked two-stage paired bootstrap from compact uint8 reachable counts."""
    key, pg_rc, ctrl_rc, n_pairs, draws, seed, chunk_sz = job
    pg_mat = np.asarray(pg_rc, dtype=np.float64) / float(n_pairs)
    ctrl_mat = np.asarray(ctrl_rc, dtype=np.float64) / float(n_pairs)
    return key, paired_bootstrap_compare(pg_mat, ctrl_mat, draws=draws, seed=seed, chunk_size=chunk_sz)


def run_paired_bootstrap_batch(
    jobs: list[tuple],
    pool=None,
) -> dict:
    """Execute bootstrap jobs either in parallel across pool workers or locally."""
    if not jobs:
        return {}
    results = list(pool.map(_worker_bootstrap_task, jobs)) if pool is not None else [_worker_bootstrap_task(j) for j in jobs]
    return {k: v for k, v in results}


def evaluate_stage_b_hypotheses(
    compact_by_key: dict[tuple[str, int, str, str, int, int], list[tuple[np.ndarray, np.ndarray, np.ndarray]]],
    role_to_variant: dict[str, str],
    k_eq_vals: tuple[int, int],
    draws: int,
    seed: int = V4_BOOTSTRAP_SEED,
    include_descriptive: bool = True,
    bootstrap_cache_path: Path | None = None,
    input_fingerprint: str = "",
    pool=None,
) -> tuple[list[dict], dict]:
    """Run two-stage paired bootstrap for F1, F2 (F2a/F2b), F3, F4, plus descriptive controls."""
    # Deduplicate actual bootstrap calculations over unique (variant_id, control, zone, model, k, budget_km)
    sig_obj = {
        "fingerprint": input_fingerprint,
        "role_to_variant": role_to_variant,
        "k_eq_vals": list(k_eq_vals),
        "draws": draws,
        "seed": seed,
        "include_descriptive": include_descriptive,
    }
    sig = _bootstrap_signature(sig_obj)
    if bootstrap_cache_path and bootstrap_cache_path.is_file():
        try:
            cached = json.loads(bootstrap_cache_path.read_text(encoding="utf-8"))
            if cached.get("signature") == sig:
                return cached["rows"], cached["summary"]
        except (OSError, json.JSONDecodeError, KeyError):
            pass

    unique_specs: list[tuple[str, str, str, str, int, int]] = []
    seen_specs: set[tuple[str, str, str, str, int, int]] = set()

    def _add_spec(vid: str, ctrl: str, zone: str, mod: str, k: int, b: int) -> None:
        key = (vid, ctrl, zone, mod, k, b)
        if key not in seen_specs:
            seen_specs.add(key)
            unique_specs.append(key)

    k3_eq, k10_eq = int(k_eq_vals[0]), int(k_eq_vals[1])

    for b in DEFAULT_BUDGETS:
        for mod in MODELS:
            for k in (3, 10):
                _add_spec(role_to_variant["PG_sel"], "AG", "D20", mod, k, b)
                _add_spec(role_to_variant["PG_bal"], "AG", "D20", mod, k, b)
                _add_spec(role_to_variant["PG_bal"], "AG", "D5", mod, k, b)
                _add_spec(role_to_variant["PG_v3"], "AG", "D5", mod, k, b)
                if include_descriptive:
                    for role in ("PG_sel", "PG_bal", "PG_v3", "PG_default"):
                        for ctrl in ("TO", "MG", "AD"):
                            _add_spec(role_to_variant[role], ctrl, "D5", mod, k, b)
                            _add_spec(role_to_variant[role], ctrl, "D20", mod, k, b)
            for k in (k3_eq, k10_eq):
                for role in ("PG_sel", "PG_bal", "PG_v3", "PG_default"):
                    _add_spec(role_to_variant[role], "AG", "D20", mod, k, b)
                    if include_descriptive:
                        for ctrl in ("TO", "MG", "AD"):
                            _add_spec(role_to_variant[role], ctrl, "D20", mod, k, b)

    # Chunk size stays well below 1 GB RAM across 8192 trials
    chunk_sz = 250
    jobs = []
    for idx_s, spec in enumerate(sorted(unique_specs)):
        vid, ctrl, zone, mod, k, b = spec
        pg_items = compact_by_key.get((vid, b, zone, mod, k))
        ctrl_items = compact_by_key.get((ctrl, b, zone, mod, k))
        if not pg_items or not ctrl_items:
            continue
        pg_rc = np.stack([np.asarray(x[0], dtype=np.uint8) for x in pg_items], axis=0)
        ctrl_rc = np.stack([np.asarray(x[0], dtype=np.uint8) for x in ctrl_items], axis=0)
        cell_seed = seed + idx_s * 17 + {"U": 1, "T": 2, "R": 3}[mod]
        jobs.append((spec, pg_rc, ctrl_rc, 15, draws, cell_seed, chunk_sz))

    boot_cache = run_paired_bootstrap_batch(jobs, pool=pool)

    all_rows: list[dict] = []

    def _make_row(family: str, arm_role: str, vid: str, ctrl: str, zone: str, mod: str, k: int, b: int) -> dict | None:
        st = boot_cache.get((vid, ctrl, zone, mod, k, b))
        if st is None:
            return None
        return {
            "family": family,
            "arm": arm_role,
            "variant_id": vid,
            "control": ctrl,
            "zone": zone,
            "model": mod,
            "k": int(k),
            "budget_km": int(b),
            "pg_mean": float(st["pg_mean"]),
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
            "pg_seeds": int(st["pg_seeds"]),
        }

    # F1 (12 cells, Holm)
    f1_rows = [
        r for b in DEFAULT_BUDGETS for mod in MODELS for k in (3, 10)
        if (r := _make_row("F1", "PG_sel", role_to_variant["PG_sel"], "AG", "D20", mod, k, b)) is not None
    ]
    apply_holm(f1_rows)

    # F2a (12 cells, L90 > -2 pp)
    f2a_rows = []
    for b in DEFAULT_BUDGETS:
        for mod in MODELS:
            for k in (3, 10):
                r = _make_row("F2a", "PG_bal", role_to_variant["PG_bal"], "AG", "D20", mod, k, b)
                if r is not None:
                    r["non_inferior"] = bool(r["lower_90_pp"] > H2_MARGIN_PP)
                    f2a_rows.append(r)

    # F2b (12 cells, Holm)
    f2b_rows = [
        r for b in DEFAULT_BUDGETS for mod in MODELS for k in (3, 10)
        if (r := _make_row("F2b", "PG_bal", role_to_variant["PG_bal"], "AG", "D5", mod, k, b)) is not None
    ]
    apply_holm(f2b_rows)

    # F3 (12 cells, Holm)
    f3_rows = [
        r for b in DEFAULT_BUDGETS for mod in MODELS for k in (3, 10)
        if (r := _make_row("F3", "PG_v3", role_to_variant["PG_v3"], "AG", "D5", mod, k, b)) is not None
    ]
    apply_holm(f3_rows)

    # F4 (12 cells per arm, Holm within each arm)
    f4_by_arm: dict[str, list[dict]] = {}
    f4_rows: list[dict] = []
    for role in ("PG_sel", "PG_bal", "PG_v3", "PG_default"):
        sub = [
            r for b in DEFAULT_BUDGETS for mod in MODELS for k in (k3_eq, k10_eq)
            if (r := _make_row("F4", role, role_to_variant[role], "AG", "D20", mod, k, b)) is not None
        ]
        apply_holm(sub)
        f4_by_arm[role] = sub
        f4_rows.extend(sub)

    # Descriptive vs TO, MG, AD (no Holm)
    desc_rows: list[dict] = []
    if include_descriptive:
        for role in ("PG_sel", "PG_bal", "PG_v3", "PG_default"):
            for ctrl in ("TO", "MG", "AD"):
                for zone, ks in (("D5", (3, 10)), ("D20", (3, 10, k3_eq, k10_eq))):
                    for b in DEFAULT_BUDGETS:
                        for mod in MODELS:
                            for k in ks:
                                r = _make_row("DESC", role, role_to_variant[role], ctrl, zone, mod, k, b)
                                if r is not None:
                                    desc_rows.append(r)

    all_rows = f1_rows + f2a_rows + f2b_rows + f3_rows + f4_rows + desc_rows

    def _holm_stats(rows: list[dict]) -> dict:
        pos = [r for r in rows if float(r["p_holm"]) < 0.05 and float(r["difference_pp"]) > 0]
        neg = [r for r in rows if float(r["p_holm"]) < 0.05 and float(r["difference_pp"]) < 0]
        ns = [r for r in rows if float(r["p_holm"]) >= 0.05]
        return {
            "total": len(rows),
            "sig_pos": len(pos),
            "sig_neg": len(neg),
            "sig_total": len(pos) + len(neg),
            "non_sig": len(ns),
            "mean_diff_pp": float(np.mean([float(r["difference_pp"]) for r in rows])) if rows else 0.0,
            "pos_cells": [f"{r['model']}-k{r['k']}({r['budget_km']})" for r in pos],
            "neg_cells": [f"{r['model']}-k{r['k']}({r['budget_km']})" for r in neg],
        }

    f1_st = _holm_stats(f1_rows)
    f2a_pass = sum(1 for r in f2a_rows if r["non_inferior"] is True)
    f2a_st = {
        "total": len(f2a_rows),
        "non_inferior_pass": f2a_pass,
        "non_inferior_fail": len(f2a_rows) - f2a_pass,
        "mean_diff_pp": float(np.mean([float(r["difference_pp"]) for r in f2a_rows])) if f2a_rows else 0.0,
        "min_lower_90_pp": float(min(float(r["lower_90_pp"]) for r in f2a_rows)) if f2a_rows else 0.0,
    }
    f2b_st = _holm_stats(f2b_rows)
    f3_st = _holm_stats(f3_rows)
    f4_st = {role: _holm_stats(rows) for role, rows in f4_by_arm.items()}

    if f2a_pass == 12 and f2b_st["sig_pos"] >= 6:
        f2_verdict = "подтверждён"
    elif f2a_pass >= 10 and f2b_st["sig_pos"] >= 3:
        f2_verdict = "частично"
    else:
        f2_verdict = "не подтверждён"

    summary = {
        "F1": f1_st,
        "F2a": f2a_st,
        "F2b": f2b_st,
        "F2_verdict": f2_verdict,
        "F3": f3_st,
        "F4": f4_st,
    }
    if bootstrap_cache_path is not None:
        write_json_lf(
            bootstrap_cache_path,
            {"signature": sig, "rows": all_rows, "summary": summary},
        )
    return all_rows, summary


def assert_test_summary_matches_csv(csv_path: Path, summary: dict) -> None:
    """Assert serialized confirm_v4_tests.csv Holm counts equal summary counts after strict float casting."""
    typed_rows = read_csv_typed(
        csv_path,
        float_cols=(
            "pg_mean", "control_mean", "difference_pp",
            "lower_95_pp", "upper_95_pp", "lower_90_pp", "upper_90_pp",
            "p_value", "p_holm", "rel_loss_reduction",
        ),
        int_cols=("k", "budget_km", "trials", "pg_seeds"),
        bool_cols=("significant_05", "non_inferior"),
    )
    for fam in ("F1", "F2b", "F3"):
        csv_sig = [r for r in typed_rows if r["family"] == fam and r["p_holm"] is not None and r["p_holm"] < 0.05]
        expected = int(summary[fam]["sig_total"])
        if len(csv_sig) != expected:
            raise AssertionError(f"Mismatch for {fam}: summary={expected}, csv={len(csv_sig)}")
    for role, st in summary["F4"].items():
        csv_sig = [
            r for r in typed_rows
            if r["family"] == "F4" and r["arm"] == role and r["p_holm"] is not None and r["p_holm"] < 0.05
        ]
        expected = int(st["sig_total"])
        if len(csv_sig) != expected:
            raise AssertionError(f"Mismatch for F4[{role}]: summary={expected}, csv={len(csv_sig)}")
