"""Resumable overnight execution pipeline, worker pool, manifest, and packing for paper_v3."""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import asdict
import json
import math
import multiprocessing
import os
from pathlib import Path
import platform
import shutil
import sys
from time import perf_counter
import traceback
import zipfile

import numpy as np

from lunar.budget import ring_separation_metrics
from lunar.cli import Experiment
from lunar.network import (
    Network,
    SlimeMoldSimulation,
    Surface,
    astar,
    baseline_edges,
    reference_paths,
    save_npz,
    station_hull_distance,
)
from lunar.surface import CLOSURE, Config, Prepared, terminal_issues, write_csv, write_json

from .figures import generate_all_figures
from .hazards import (
    MODELS,
    centre_pool_and_probs,
    compute_network_mechanism,
    evaluate_network_suite,
    hazard_hit_map,
    mission_weights,
    sample_centres,
    summarize_compact,
)
from .networks import (
    ad_pool_and_guide,
    build_design_with_pool_rule,
    run_d5_closure_adaptation,
    simulate_pg_skeleton,
    trim_native_skeleton,
)
from .protocol import (
    A1_TIME_LIMIT_S,
    BOOTSTRAP_DRAWS_FULL,
    BOOTSTRAP_DRAWS_SMOKE,
    BOOTSTRAP_SEED,
    C1_AREA_SEEDS,
    C1_D1_SEEDS,
    C1_D4_SEEDS,
    C1_D5_SEEDS,
    C1_FAILURE_SEED,
    C1_SEEDS,
    C2_AREA_SEEDS,
    C2_FAILURE_SEED,
    C2_SEEDS,
    CONSTRUCTION_RULES,
    D5_CLOSURE_SEED,
    DEFAULT_BUDGETS,
    OPTIONAL_BUDGETS,
    PGVariant,
    SEPARATION_GRID_M,
    SMOKE_CLOSURE_SEED,
    SMOKE_EVAL_AREA_SEEDS,
    SMOKE_EVAL_SEEDS,
    SMOKE_FAILURE_SEED,
    SMOKE_REPLICATION_AREA_SEEDS,
    SMOKE_REPLICATION_SEEDS,
    SMOKE_TUNING_SEEDS,
    TRIP_LIMIT_RATIO,
    TUNING_AREA_SEEDS,
    TUNING_SEEDS,
    ADVariant,
    build_a1_grid,
    build_a2_grid,
    default_pg_variant,
    load_protocol_for_mode,
    sha256_bytes,
    verify_seed_disjointness,
)
from .stats import (
    apply_holm,
    evaluate_hypothesis_families,
    paired_bootstrap_compare,
    select_exploration_variant,
    select_main_claim,
    summarize_c2_replication,
    trial_metric_matrix,
)
from .tables import generate_tables_and_text


_WORKER_CTX: dict = {}


def _log_msg(log_path: Path, message: str) -> None:
    line = message.rstrip()
    print(line, flush=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def warmup_numba(surface: Surface, config: Config) -> None:
    """Compile and disk-cache numba kernels in the main process prior to spawning workers."""
    settings = dict(config.settings["agents"], agents=32, exploration_steps=2, max_steps=2,
                    spawn_hull_margin_m=10000, territory_falloff_m=5000)
    sim = SlimeMoldSimulation(surface, settings, np.random.default_rng(1), settings["decay_rate"], food_cache={})
    sim.step()
    astar(surface, surface.nodes[0], surface.nodes[1])


def _init_worker(config_path: str, results_dir: str, centre_files: dict[str, str]) -> None:
    cfg = Config(Path(config_path))
    prep = Prepared(cfg)
    surf = Surface(prep)
    routes, ref = reference_paths(surf, cfg.file("prepared") / "path_cache")
    centres_loaded = {}
    for key, fpath in centre_files.items():
        with np.load(fpath, allow_pickle=False) as npz:
            centres_loaded[key] = {m: npz[m] for m in MODELS}
    _WORKER_CTX.clear()
    _WORKER_CTX.update(
        config=cfg,
        prepared=prep,
        surface=surf,
        routes=routes,
        reference=ref,
        results_dir=Path(results_dir),
        food_cache={},
        centres=centres_loaded,
    )


def _skeleton_cache_path(results_dir: Path, variant: PGVariant, seed: int) -> Path:
    g_hash = sha256_bytes(json.dumps(list(variant.growth_key())).encode())[:12]
    return results_dir / "cache" / "skeletons" / f"{g_hash}_s{seed}.npz"


def _get_or_grow_skeleton(
    variant: PGVariant,
    seed: int,
    need_trace: bool = False,
    save_ckpt: bool = False,
) -> tuple[Network, np.ndarray | None, float]:
    surf = _WORKER_CTX["surface"]
    cfg = _WORKER_CTX["config"]
    res_dir = _WORKER_CTX["results_dir"]
    skel_path = _skeleton_cache_path(res_dir, variant, seed)
    ckpt_path = res_dir / "cache" / "checkpoints" / f"{variant.variant_id}_s{seed}.npz"
    if not need_trace and skel_path.is_file() and (not save_ckpt or ckpt_path.is_file()):
        with np.load(skel_path, allow_pickle=False) as data:
            edges = set(map(tuple, data["edges"].tolist()))
            remote_share = float(data["remote_share"])
        return Network(edges, set(surf.nodes)), None, remote_share
    net, trace, remote_share = simulate_pg_skeleton(
        surf,
        cfg.settings["agents"],
        variant,
        seed,
        _WORKER_CTX["food_cache"],
        checkpoint_path=ckpt_path if save_ckpt else None,
        need_trace=need_trace,
    )
    skel_path.parent.mkdir(parents=True, exist_ok=True)
    save_npz(skel_path, compressed=True, edges=np.asarray(sorted(net.edges), dtype=np.int32).reshape(-1, 2), remote_share=np.array(remote_share))
    return net, trace, remote_share


def _serialize_compact_and_save(
    path: Path,
    meta: dict,
    compact_by_budget: dict[int, dict[tuple[str, int, int], tuple[np.ndarray, np.ndarray, np.ndarray]]],
    edges_by_budget: dict[int, np.ndarray],
    legs_by_budget: dict[int, list[list[list[int]]]],
) -> None:
    arrays: dict[str, np.ndarray] = {"meta_json": np.array(json.dumps(meta, ensure_ascii=False))}
    for b, arr in edges_by_budget.items():
        arrays[f"edges_b{b}"] = arr
    for b, legs in legs_by_budget.items():
        arrays[f"legs_b{b}"] = np.array(json.dumps(legs))
    for b, cdict in compact_by_budget.items():
        for (mod, side, k), (rc, tm, md) in cdict.items():
            prefix = f"b{b}_{mod}_s{side}_k{k}"
            arrays[f"{prefix}_rc"] = rc
            arrays[f"{prefix}_tm"] = tm
            arrays[f"{prefix}_md"] = md
    path.parent.mkdir(parents=True, exist_ok=True)
    save_npz(path, compressed=True, **arrays)


def _load_compact_unit(path: Path) -> dict | None:
    if not path.is_file():
        return None
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(str(data["meta_json"].item()))
        compact_by_budget: dict[int, dict[tuple[str, int, int], tuple[np.ndarray, np.ndarray, np.ndarray]]] = defaultdict(dict)
        edges_by_budget = {}
        legs_by_budget = {}
        for k in data.files:
            if k.startswith("edges_b"):
                b = int(k.split("_b", 1)[1])
                edges_by_budget[b] = data[k]
            elif k.startswith("legs_b"):
                b = int(k.split("_b", 1)[1])
                legs_by_budget[b] = json.loads(str(data[k].item()))
            elif k.endswith("_rc"):
                parts = k[:-3].split("_")
                b = int(parts[0][1:])
                mod = parts[1]
                side = int(parts[2][1:])
                cuts = int(parts[3][1:])
                prefix = f"b{b}_{mod}_s{side}_k{cuts}"
                compact_by_budget[b][(mod, side, cuts)] = (data[prefix + "_rc"], data[prefix + "_tm"], data[prefix + "_md"])
        return dict(
            meta=meta,
            compact_by_budget=dict(compact_by_budget),
            edges_by_budget=edges_by_budget,
            legs_by_budget=legs_by_budget,
        )


def _evaluate_built_unit(
    eval_path: Path,
    unit_meta: dict,
    method: str,
    seed: str | int,
    guide_edges: set | None,
    budgets: list[int],
    centres_by_model: dict[str, np.ndarray],
    size_counts: dict[int, list[int]],
    pool_mode: str = "own_guided",
    p_pool: float = 0.6,
    r_pool: float = 3000.0,
    ad_routes: dict | None = None,
    ring_separation_m: float = CONSTRUCTION_RULES["ring_separation_m"],
    random_trials: int = 0,
    failure_seed: int = 40221,
    include_own_site: bool = False,
    label: str | None = None,
) -> dict:
    cached = _load_compact_unit(eval_path)
    if cached is not None:
        return cached
    arm_label = label or method
    surf = _WORKER_CTX["surface"]
    cfg = _WORKER_CTX["config"]
    routes = _WORKER_CTX["routes"]
    ref = _WORKER_CTX["reference"]
    built = build_design_with_pool_rule(
        surf,
        method,
        ref,
        routes,
        guide_edges,
        budgets,
        pool_mode=pool_mode,
        p_pool=p_pool,
        r_pool=r_pool,
        ad_routes=ad_routes,
        ring_separation_m=ring_separation_m,
    )
    square_side_m = 21.0 * surf.cell
    net_records = {}
    summary_all = []
    compact_by_budget = {}
    edges_by_budget = {}
    legs_by_budget = {}

    for b in budgets:
        rec = built[b]
        design = rec["design"]
        if design is None:
            net_records[b] = {
                "method": arm_label,
                "seed": seed,
                "budget_km": b,
                "feasible": False,
                "own_pool_feasible": bool(rec["own_pool_feasible"]),
                "pool_fallback": bool(rec["pool_fallback"]),
                "length_km": None,
                "ring_km": None,
                "ring_share": None,
                "added_astar_km": None,
                "intact_mean_trip_km": None,
                "weighted_energy_kWh": None,
                "road_count": None,
                "ring_sep_median_m": None,
                "ring_vulnerable_share": None,
                "route_mask": None,
            }
            continue
        ev = evaluate_network_suite(
            surf,
            design.network,
            ref,
            cfg.settings["rover"],
            centres_by_model,
            size_counts,
            random_trials=random_trials,
            random_counts=(1, 2, 3),
            failure_seed=failure_seed,
            include_own_site=include_own_site,
        )
        sep = ring_separation_metrics(surf, design.ring_legs, square_side_m)
        ring_share = design.ring_km / design.length_km if design.length_km else None
        net_records[b] = {
            "method": arm_label,
            "seed": seed,
            "budget_km": b,
            "feasible": True,
            "own_pool_feasible": bool(rec["own_pool_feasible"]),
            "pool_fallback": bool(rec["pool_fallback"]),
            "TL_km": float(design.length_km),
            "length_km": float(design.length_km),
            "ring_km": float(design.ring_km),
            "ring_share": float(ring_share) if ring_share is not None else None,
            "added_astar_km": float(design.length_km - design.ring_km),
            "intact_mean_trip_km": float(ev["intact_mean_trip_km"]),
            "weighted_energy_kWh": float(ev["metrics"]["weighted_energy_kWh"]),
            "road_count": len(ev["roads"].chains),
            "ring_sep_median_m": sep.get("ring_sep_median_m"),
            "ring_vulnerable_share": sep.get("ring_vulnerable_share"),
            "route_mask": int(design.route_mask),
            "trace_remote_share": unit_meta.get("trace_remote_share"),
        }
        for row in ev["summary_rows"]:
            summary_all.append(dict(method=arm_label, seed=seed, budget_km=b, **row))
        compact_by_budget[b] = ev["compact_arrays"]
        edges_by_budget[b] = np.asarray(sorted(design.network.edges), dtype=np.int32).reshape(-1, 2)
        legs_by_budget[b] = [sorted(list(e) for e in leg) for leg in (design.ring_legs or [])]

    meta = dict(unit_meta, network_records={str(k): v for k, v in net_records.items()}, summary_rows=summary_all)
    _serialize_compact_and_save(eval_path, meta, compact_by_budget, edges_by_budget, legs_by_budget)
    return dict(meta=meta, compact_by_budget=compact_by_budget, edges_by_budget=edges_by_budget, legs_by_budget=legs_by_budget)


def _worker_a1_unit(job: tuple[dict, int]) -> dict:
    v_dict, seed = job
    variant = PGVariant(**v_dict)
    res_dir = _WORKER_CTX["results_dir"]
    eval_path = res_dir / "eval_trials" / f"A1__{variant.variant_id}__s{seed}.npz"
    if eval_path.is_file():
        return _load_compact_unit(eval_path)
    net, _, remote_share = _get_or_grow_skeleton(variant, seed, need_trace=False, save_ckpt=False)
    centres = _WORKER_CTX["centres"]["tuning"]
    return _evaluate_built_unit(
        eval_path,
        {"variant_id": variant.variant_id, "seed": seed, "trace_remote_share": remote_share},
        "PG",
        seed,
        net.edges,
        DEFAULT_BUDGETS,
        centres,
        {21: [3, 10]},
        pool_mode="own_guided",
        p_pool=variant.p_pool,
        r_pool=variant.r_pool,
    )


def _worker_network_unit(job: dict) -> dict:
    """Generic worker for Stage B, C, D1, D4, A2."""
    res_dir = _WORKER_CTX["results_dir"]
    surf = _WORKER_CTX["surface"]
    routes = _WORKER_CTX["routes"]
    ref = _WORKER_CTX["reference"]
    eval_path = Path(job["eval_path"])
    if eval_path.is_file():
        return _load_compact_unit(eval_path)

    method = job["method"]
    seed = job["seed"]
    guide_edges = None
    ad_routes = None
    remote_share = None

    if method == "AG":
        guide_edges = baseline_edges("astar", surf, routes, ref)
    elif method == "MG":
        guide_edges = baseline_edges("mst", surf, routes, ref)
    elif method == "KMB":
        guide_edges = baseline_edges("kmb", surf, routes, ref)
    elif method == "TO":
        guide_edges = None
    elif method == "AD":
        f_div = float(job["f_div"])
        r_div = int(job["r_div"])
        ad_routes, guide_edges = ad_pool_and_guide(surf, f_div, r_div, base_routes=routes)
    elif method == "PG":
        variant = PGVariant(**job["variant"])
        net, _, remote_share = _get_or_grow_skeleton(
            variant, int(seed), need_trace=False, save_ckpt=bool(job.get("save_ckpt", False))
        )
        guide_edges = net.edges
    else:
        raise ValueError(f"Unsupported worker method: {method}")

    return _evaluate_built_unit(
        eval_path,
        {"stage": job["stage"], "arm": job["arm"], "variant_id": job.get("variant_id", ""), "trace_remote_share": remote_share},
        method,
        seed,
        guide_edges,
        job["budgets"],
        _WORKER_CTX["centres"][job["centre_key"]],
        job["size_counts"],
        pool_mode=job.get("pool_mode", "own_guided"),
        p_pool=float(job.get("p_pool", 0.6)),
        r_pool=float(job.get("r_pool", 3000.0)),
        ad_routes=ad_routes,
        ring_separation_m=float(job.get("ring_separation_m", CONSTRUCTION_RULES["ring_separation_m"])),
        random_trials=int(job.get("random_trials", 0)),
        failure_seed=int(job.get("failure_seed", 40221)),
        include_own_site=bool(job.get("include_own_site", False)),
        label=job["arm"],
    )


def _worker_d3_native_unit(job: dict) -> list[dict]:
    """Worker computing D3 native full and trace-trimmed 500/550 km networks."""
    res_dir = _WORKER_CTX["results_dir"]
    surf = _WORKER_CTX["surface"]
    cfg = _WORKER_CTX["config"]
    ref = _WORKER_CTX["reference"]
    variant = PGVariant(**job["variant"])
    seed = int(job["seed"])
    cache_path = res_dir / "eval_trials" / f"D3__s{seed}.npz"
    if cache_path.is_file():
        with np.load(cache_path, allow_pickle=False) as data:
            return json.loads(str(data["rows_json"].item()))

    skel_net, trace, _ = simulate_pg_skeleton(surf, cfg.settings["agents"], variant, seed, _WORKER_CTX["food_cache"], need_trace=True)
    net_500 = trim_native_skeleton(surf, skel_net, trace, 500.0)
    net_550 = trim_native_skeleton(surf, skel_net, trace, 550.0)
    centres = _WORKER_CTX["centres"][job["centre_key"]]
    rows = []
    for label, b, net in (("native_full", 0, skel_net), ("native_500", 500, net_500), ("native_550", 550, net_550)):
        ev = evaluate_network_suite(surf, net, ref, cfg.settings["rover"], centres, {21: [3, 10]}, include_own_site=False)
        tl = float(ev["metrics"]["TL_km"])
        for row in ev["summary_rows"]:
            if row["damage"] == "shared_squares":
                rows.append(dict(method=label, seed=seed, budget_km=b, TL_km=tl, **row))
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    save_npz(cache_path, compressed=True, rows_json=np.array(json.dumps(rows)))
    return rows


def _worker_d5_closure_unit(job: dict) -> list[dict]:
    """Worker computing D5 post-closure adaptation for one (seed, closure_idx)."""
    res_dir = _WORKER_CTX["results_dir"]
    surf = _WORKER_CTX["surface"]
    cfg = _WORKER_CTX["config"]
    variant = PGVariant(**job["variant"])
    seed = int(job["seed"])
    c_idx = int(job["closure_idx"])
    cache_path = res_dir / "eval_trials" / f"D5__s{seed}__c{c_idx}.npz"
    if cache_path.is_file():
        with np.load(cache_path, allow_pickle=False) as data:
            return json.loads(str(data["rows_json"].item()))

    ckpt_path = res_dir / "cache" / "checkpoints" / f"{variant.variant_id}_s{seed}.npz"
    if not ckpt_path.is_file():
        _get_or_grow_skeleton(variant, seed, need_trace=False, save_ckpt=True)

    centre_cell = int(job["centre_cell"])
    r0, c0 = divmod(centre_cell, surf.w)
    blocked = surf.blocked.copy()
    blocked[max(0, r0 - 10) : min(surf.h, r0 + 11), max(0, c0 - 10) : min(surf.w, c0 + 11)] |= CLOSURE
    closed_surf = Surface(surf.prepared, blocked=blocked)
    orig_designs = {
        (m, "" if m != "PG" else seed, int(b)): Network(set(map(tuple, arr.tolist())), set(surf.nodes))
        for (m, b), arr in ((k, np.asarray(v)) for k, v in job["orig_edges"].items())
    }
    adapt_res = run_d5_closure_adaptation(
        surf,
        closed_surf,
        cfg.settings["agents"],
        variant,
        seed,
        ckpt_path,
        orig_designs,
        _WORKER_CTX["food_cache"],
        DEFAULT_BUDGETS,
        include_deterministic=bool(job["include_deterministic"]),
    )
    _, closed_ref = reference_paths(closed_surf, cache_dir=None)
    pool_u, probs_u = centre_pool_and_probs(closed_surf, "U")
    centres_u = sample_centres(pool_u, probs_u, int(job["eval_trials"]), 3, int(job["eval_seed"]))
    rows = []
    for rec in adapt_res:
        net = rec["adapted_net"]
        orig = rec["orig_net"]
        if net is None or not rec["feasible"]:
            rows.append(
                dict(
                    closure_idx=c_idx,
                    method=rec["method"],
                    seed=rec["seed"],
                    budget_km=rec["budget_km"],
                    feasible=False,
                    pool_fallback=rec["pool_fallback"],
                    retained_length_share=None,
                    new_km=None,
                    reachable_share=None,
                )
            )
            continue
        orig_len = sum(surf.length(*e) for e in orig.edges) / 1000.0
        shared_len = sum(surf.length(*e) for e in (net.edges & orig.edges)) / 1000.0
        new_len = sum(closed_surf.length(*e) for e in (net.edges - orig.edges)) / 1000.0
        ev = evaluate_network_suite(
            closed_surf, net, closed_ref, cfg.settings["rover"], {"U": centres_u}, {21: [3]}, include_own_site=False
        )
        sc = next(r for r in ev["summary_rows"] if r["damage"] == "shared_squares" and r["cuts"] == 3)
        rows.append(
            dict(
                closure_idx=c_idx,
                method=rec["method"],
                seed=rec["seed"],
                budget_km=rec["budget_km"],
                feasible=True,
                pool_fallback=rec["pool_fallback"],
                retained_length_share=float(shared_len / orig_len) if orig_len > 0 else 0.0,
                new_km=float(new_len),
                reachable_share=float(sc["reachable_share"]),
            )
        )
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    save_npz(cache_path, compressed=True, rows_json=np.array(json.dumps(rows)))
    return rows


def _map_jobs(pool, worker_fn, jobs: list, workers: int):
    if workers <= 1 or pool is None:
        return [worker_fn(j) for j in jobs]
    return list(pool.map(worker_fn, jobs))


def _ensure_centres_files(surface: Surface, results_dir: Path, spec: dict, smoke: bool) -> dict[str, str]:
    """Generate and persist shared centre arrays for tuning, C1, and C2."""
    c_dir = results_dir / "cache" / "centres"
    c_dir.mkdir(parents=True, exist_ok=True)
    hull_m = station_hull_distance(surface, surface.allowed)
    pools = {m: centre_pool_and_probs(surface, m, hull_m=hull_m) for m in MODELS}
    specs = {
        "tuning": (TUNING_AREA_SEEDS, 64 if smoke else 1024),
        "C1": (SMOKE_EVAL_AREA_SEEDS if smoke else C1_AREA_SEEDS, 64 if smoke else 8192),
        "C2": (SMOKE_REPLICATION_AREA_SEEDS if smoke else C2_AREA_SEEDS, 64 if smoke else 4096),
    }
    files = {}
    for key, (aseeds, trials) in specs.items():
        path = c_dir / f"{key}.npz"
        files[key] = str(path)
        if path.is_file():
            with np.load(path, allow_pickle=False) as existing:
                if all(m in existing and existing[m].shape == (trials, 10) for m in MODELS):
                    continue
        arrs = {m: sample_centres(pools[m][0], pools[m][1], trials, 10, int(aseeds[m])) for m in MODELS}
        save_npz(path, compressed=True, **arrs)
    return files


def _aggregate_exploration_row(variant_id: str, params: dict, units: list[dict], ag_unit: dict, budgets: list[int]) -> dict:
    """Compute 12-cell PG/AD - AG score (pp), admissibility, and mean intact trip across seeds."""
    ag_meta = ag_unit["meta"]
    ag_trips = {int(b): float(v["intact_mean_trip_km"]) for b, v in ag_meta["network_records"].items() if v["feasible"]}
    ag_cells = {
        (int(r["budget_km"]), r["hazard_model"], int(r["cuts"])): float(r["reachable_share"])
        for r in ag_meta["summary_rows"]
        if r["damage"] == "shared_squares"
    }
    cell_diffs = {}
    trips_by_b = defaultdict(list)
    own_feas_all = True
    fallback_count = 0
    for u in units:
        recs = u["meta"]["network_records"]
        for b in budgets:
            rec = recs[str(b)]
            if not rec.get("own_pool_feasible", False):
                own_feas_all = False
            if rec.get("pool_fallback", False):
                fallback_count += 1
            if rec.get("feasible") and rec.get("intact_mean_trip_km") is not None:
                trips_by_b[b].append(float(rec["intact_mean_trip_km"]))
        for row in u["meta"]["summary_rows"]:
            if row["damage"] == "shared_squares":
                key = (int(row["budget_km"]), row["hazard_model"], int(row["cuts"]))
                cell_diffs.setdefault(key, []).append(float(row["reachable_share"]))

    diffs_12 = []
    cell_cols = {}
    for b in budgets:
        for mod in MODELS:
            for k in (3, 10):
                vals = cell_diffs.get((b, mod, k), [])
                diff_pp = (100.0 * (float(np.mean(vals)) - ag_cells[(b, mod, k)])) if (vals and (b, mod, k) in ag_cells) else math.nan
                diffs_12.append(diff_pp)
                cell_cols[f"diff_{mod}_k{k}_b{b}_pp"] = diff_pp
    score_pp = float(np.mean(diffs_12)) if diffs_12 and all(math.isfinite(x) for x in diffs_12) else -math.inf
    mean_trips = {b: (float(np.mean(trips_by_b[b])) if trips_by_b[b] else math.inf) for b in budgets}
    trip_ok = all(
        b in ag_trips and math.isfinite(mean_trips[b]) and mean_trips[b] <= TRIP_LIMIT_RATIO * ag_trips[b] + 1e-9
        for b in budgets
    )
    overall_trip = float(np.mean(list(mean_trips.values()))) if all(math.isfinite(v) for v in mean_trips.values()) else math.inf
    return dict(
        variant_id=variant_id,
        **params,
        admissible=bool(own_feas_all and trip_ok),
        own_pool_all_feasible=bool(own_feas_all),
        pool_fallback_count=int(fallback_count),
        trip_within_1_10_ag=bool(trip_ok),
        score_pp=score_pp,
        mean_trip_km=overall_trip,
        mean_trip_500_km=mean_trips.get(500),
        mean_trip_550_km=mean_trips.get(550),
        **cell_cols,
    )


def _aggregate_comparison(units: list[dict], surface: Surface) -> tuple[list[dict], list[dict], list[dict], dict]:
    """Aggregate network_records, per-network summary, stage comparison.csv rows, and compact store."""
    m_weights = mission_weights(surface)
    n_pairs = len(surface.nodes) * (len(surface.nodes) - 1) // 2
    net_rows = []
    by_net_rows = []
    feas_rows = []
    groups = defaultdict(list)
    compact_groups = defaultdict(list)
    compact_store: dict[tuple, list] = defaultdict(list)

    for u in units:
        meta = u["meta"]
        for b_str, rec in meta["network_records"].items():
            net_rows.append(dict(rec))
            feas_rows.append(
                dict(
                    method=rec["method"],
                    seed=rec["seed"],
                    budget_km=rec["budget_km"],
                    feasible=rec["feasible"],
                    own_pool_feasible=rec["own_pool_feasible"],
                    pool_fallback=rec["pool_fallback"],
                    length_km=rec.get("length_km"),
                )
            )
        for srow in meta["summary_rows"]:
            by_net_rows.append(dict(srow))
            g_key = (srow["method"], int(srow["budget_km"]), srow["damage"], srow["hazard_model"], int(srow["square_side_cells"]), int(srow["cuts"]))
            groups[g_key].append(srow)
        for b, cdict in u["compact_by_budget"].items():
            arm = meta["network_records"][str(b)]["method"]
            for (mod, side, k), triple in cdict.items():
                compact_groups[(arm, int(b), mod, int(side), int(k))].append(triple)
                compact_store[(arm, int(b), mod, int(side), int(k))].append(triple)

    comp_rows = []
    for g_key, srows in sorted(groups.items()):
        arm, b, dmg, mod, side, k = g_key
        row = dict(
            method=arm,
            budget_km=b,
            damage=dmg,
            hazard_model=mod,
            square_side_cells=side,
            cuts=k,
            networks=len(srows),
        )
        c_items = compact_groups.get((arm, b, mod, side, k)) if dmg == "shared_squares" else None
        if c_items:
            sc = summarize_compact(
                [x[0] for x in c_items], [x[1] for x in c_items], m_weights, n_pairs, [x[2] for x in c_items]
            )
            row.update(sc)
        else:
            row["trials_total"] = int(sum(r["trials_total"] for r in srows))
            for col in ("reachable_share", "all_connected_share", "weighted_trip_share", "mean_detour_km"):
                vals = [float(r[col]) for r in srows if r.get(col) is not None]
                row[col] = float(np.mean(vals)) if vals else None
        shares = [float(r["reachable_share"]) for r in srows]
        row["reachable_share_sd"] = float(np.std(shares, ddof=1)) if len(shares) > 1 else None
        row["mean_roads_lost"] = float(np.mean([float(r["mean_roads_lost"]) for r in srows]))
        row["mean_failed_road_km"] = float(np.mean([float(r["mean_failed_road_km"]) for r in srows]))
        row["trials_hit"] = int(sum(int(r["trials_hit"]) for r in srows))
        comp_rows.append(row)

    return net_rows, feas_rows, comp_rows, by_net_rows, dict(compact_store)


def _valid_d5_closures(surface: Surface, count: int, seed: int) -> list[int]:
    """Sample count valid non-isolating 21x21 closure centres from the U hazard pool."""
    pool, probs = centre_pool_and_probs(surface, "U")
    rng = np.random.default_rng(seed)
    chosen: list[int] = []
    seen: set[int] = set()
    # Oversample without replacement via permutation over integer index draws
    while len(chosen) < count:
        cand = int(pool[int(rng.integers(0, len(pool)))])
        if cand in seen:
            continue
        seen.add(cand)
        r0, c0 = divmod(cand, surface.w)
        blocked = surface.blocked.copy()
        blocked[max(0, r0 - 10) : min(surface.h, r0 + 11), max(0, c0 - 10) : min(surface.w, c0 + 11)] |= CLOSURE
        if not terminal_issues(blocked, surface.terminals):
            chosen.append(cand)
    return chosen


def pack_results(repo_root: Path, results_dir: Path, paper_dir: Path, smoke: bool = False) -> Path:
    """Create paper_v3_results.zip containing paper/ and CSV/JSON files from results/budget_v3 without cache or eval_trials."""
    zip_name = "paper_v3_smoke_results.zip" if smoke else "paper_v3_results.zip"
    zip_path = repo_root / zip_name
    tmp_zip = zip_path.with_name(f".{zip_path.name}.tmp")
    skip_dirs = {"cache", "eval_trials", "errors"}
    with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        if paper_dir.is_dir():
            for p in sorted(paper_dir.rglob("*")):
                if p.is_file():
                    zf.write(p, (Path(paper_dir.name) / p.relative_to(paper_dir)).as_posix())
        if results_dir.is_dir():
            for p in sorted(results_dir.iterdir()):
                if p.is_file() and p.suffix.lower() in (".csv", ".json", ".txt", ".md"):
                    arc = Path("results") / results_dir.name / p.name
                    zf.write(p, arc.as_posix())
                elif p.is_dir() and p.name not in skip_dirs:
                    for sub in sorted(p.rglob("*")):
                        if sub.is_file() and sub.suffix.lower() in (".csv", ".json", ".txt", ".md", ".png", ".pdf"):
                            arc = Path("results") / results_dir.name / sub.relative_to(results_dir)
                            zf.write(sub, arc.as_posix())
    tmp_zip.replace(zip_path)
    return zip_path


def run_pipeline(
    config_path: Path,
    smoke: bool = False,
    stages: list[str] | None = None,
    skip_optional: bool = False,
    workers: int | None = None,
    fresh: bool = False,
    check_only: bool = False,
) -> int:
    repo_root = Path(__file__).resolve().parents[2]
    results_dir = repo_root / ("results/budget_v3_smoke" if smoke else "results/budget_v3")
    paper_dir = repo_root / ("paper_smoke" if smoke else "paper")
    requested = set(stages) if stages else ({"A1", "A2", "B", "C", "E"} if skip_optional else {"A1", "A2", "B", "C", "D", "E"})
    if skip_optional:
        requested.discard("D")

    proto_info = load_protocol_for_mode(repo_root, repo_root / "results/budget_v3", smoke=smoke)
    if check_only:
        print(
            f"Protocol check OK ({proto_info['protocol_path']}, sha256={proto_info['protocol_sha256'][:12]}, "
            f"commit={proto_info['git_commit'][:8]}, tag={proto_info['git_tag']}).",
            flush=True,
        )
        return 0

    if fresh:
        shutil.rmtree(results_dir / "cache", ignore_errors=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    paper_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "errors").mkdir(parents=True, exist_ok=True)
    log_path = results_dir / "run_log.txt"

    cfg = Config(config_path)
    exp = Experiment(cfg)
    surf = exp.base
    routes, ref = reference_paths(surf, cfg.file("prepared") / "path_cache")
    warmup_numba(surf, cfg)
    n_workers = workers if workers is not None else max(1, (os.cpu_count() or 2) - 1)
    centre_files = _ensure_centres_files(surf, results_dir, proto_info["protocol"], smoke=smoke)
    _init_worker(str(config_path), str(results_dir), centre_files)

    draws_boot = BOOTSTRAP_DRAWS_SMOKE if smoke else BOOTSTRAP_DRAWS_FULL
    stage_times: dict[str, float] = {}
    failed_stages: list[str] = []
    t_total_start = perf_counter()

    def _record_err(name: str, exc: BaseException) -> None:
        failed_stages.append(name)
        tb = traceback.format_exc()
        err_file = results_dir / "errors" / f"{name}.txt"
        err_file.write_text(tb, encoding="utf-8")
        _log_msg(log_path, f"[{name}] FAILED: {exc} (traceback saved to {err_file})")

    def _load_or_default_pg() -> tuple[PGVariant, dict]:
        sp = results_dir / "selection_PG.json"
        if sp.is_file():
            obj = json.loads(sp.read_text(encoding="utf-8"))
            return PGVariant(**obj["selected"]), obj
        v = default_pg_variant()
        return v, {"selected": asdict(v), "reason": "default_fallback", "sha256": ""}

    def _load_or_default_ad() -> tuple[ADVariant, dict]:
        sp = results_dir / "selection_AD.json"
        if sp.is_file():
            obj = json.loads(sp.read_text(encoding="utf-8"))
            return ADVariant(**obj["selected"]), obj
        v = ADVariant("AG", 1.0, 0)
        return v, {"selected": asdict(v), "reason": "fallback_AG", "sha256": ""}

    pool = (
        ProcessPoolExecutor(
            max_workers=n_workers,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=_init_worker,
            initargs=(str(config_path), str(results_dir), centre_files),
        )
        if n_workers > 1
        else None
    )

    try:
        a1_seeds = SMOKE_TUNING_SEEDS if smoke else TUNING_SEEDS
        b_seeds = SMOKE_EVAL_SEEDS if smoke else C1_SEEDS
        c_seeds = SMOKE_REPLICATION_SEEDS if smoke else C2_SEEDS
        b_rand_trials = 64 if smoke else 4096
        b_fail_seed = SMOKE_FAILURE_SEED if smoke else C1_FAILURE_SEED
        d1_seeds = SMOKE_EVAL_SEEDS if smoke else C1_D1_SEEDS
        d3_seeds = SMOKE_EVAL_SEEDS if smoke else C1_D1_SEEDS
        d4_seeds = SMOKE_EVAL_SEEDS if smoke else C1_D4_SEEDS
        d5_seeds = SMOKE_EVAL_SEEDS if smoke else C1_D5_SEEDS
        d5_closures_n = 2 if smoke else 6
        d5_closure_seed = SMOKE_CLOSURE_SEED if smoke else D5_CLOSURE_SEED
        d5_eval_trials = 64 if smoke else 1024

        _log_msg(log_path, f"=== paper_v3 start smoke={smoke} workers={n_workers} stages={sorted(requested)} ===")

        # Tuning AG baseline shared by Stage A1 and Stage A2
        ag_tun_unit = None
        if "A1" in requested or "A2" in requested:
            ag_tun_job = dict(
                eval_path=str(results_dir / "eval_trials" / "A1__AG.npz"),
                stage="A1", arm="AG", method="AG", seed="", budgets=DEFAULT_BUDGETS,
                centre_key="tuning", size_counts={21: [3, 10]}, include_own_site=False,
            )
            ag_tun_unit = _worker_network_unit(ag_tun_job)

        # STAGE A1
        if "A1" in requested:
            t0 = perf_counter()
            try:
                variants = build_a1_grid(smoke=smoke)
                exp_rows: list[dict] = []
                stopped_by_time = False
                for idx_v, var in enumerate(variants, 1):
                    elapsed = perf_counter() - t0
                    if not smoke and elapsed >= A1_TIME_LIMIT_S:
                        stopped_by_time = True
                        _log_msg(log_path, f"[A1] Reached 3h cap ({elapsed:.1f}s) after {idx_v - 1}/{len(variants)} variants.")
                        break
                    jobs = [(asdict(var), s) for s in a1_seeds]
                    units = _map_jobs(pool, _worker_a1_unit, jobs, n_workers)
                    params = {
                        "steps": var.steps, "spawn_hull_margin_m": var.spawn_hull_margin_m,
                        "territory_falloff_m": var.territory_falloff_m, "food_range_m": var.food_range_m,
                        "exploration_noise_rad": var.exploration_noise_rad, "p_pool": var.p_pool, "r_pool": var.r_pool,
                    }
                    row = _aggregate_exploration_row(var.variant_id, params, units, ag_tun_unit, DEFAULT_BUDGETS)
                    exp_rows.append(row)
                    write_csv(results_dir / "exploration_PG.csv", exp_rows)
                    el_tot = perf_counter() - t0
                    eta = (el_tot / idx_v) * (len(variants) - idx_v)
                    _log_msg(log_path, f"[A1] {idx_v}/{len(variants)} {var.variant_id} score={row['score_pp']:+.2f}pp adm={row['admissible']} elapsed={el_tot:.1f}s ETA={eta:.1f}s")

                winner_id, reason = select_exploration_variant(exp_rows, "pg_default", "fallback_no_admissible")
                if stopped_by_time:
                    reason = reason + "_after_3h_limit"
                winner_var = next((v for v in build_a1_grid(smoke=False) if v.variant_id == winner_id), default_pg_variant())
                sel_payload = {"selected": asdict(winner_var), "reason": reason, "evaluated_variants": len(exp_rows)}
                sel_bytes = json.dumps(sel_payload, sort_keys=True).encode("utf-8")
                sel_payload["sha256"] = sha256_bytes(sel_bytes)
                write_json(results_dir / "selection_PG.json", sel_payload)
                stage_times["A1"] = perf_counter() - t0
            except Exception as exc:
                stage_times["A1"] = perf_counter() - t0
                _record_err("A1", exc)

        # STAGE A2
        if "A2" in requested:
            t0 = perf_counter()
            try:
                ad_vars = build_a2_grid(smoke=smoke)
                ad_jobs = [
                    dict(
                        eval_path=str(results_dir / "eval_trials" / f"A2__{v.variant_id}.npz"),
                        stage="A2", arm=v.variant_id, method="AD", seed="", variant_id=v.variant_id,
                        f_div=v.f_div, r_div=v.r_div, budgets=DEFAULT_BUDGETS,
                        centre_key="tuning", size_counts={21: [3, 10]}, include_own_site=False,
                    )
                    for v in ad_vars
                ]
                ad_units = _map_jobs(pool, _worker_network_unit, ad_jobs, n_workers)
                ad_rows = []
                for v, u in zip(ad_vars, ad_units):
                    row = _aggregate_exploration_row(v.variant_id, {"f_div": v.f_div, "r_div": v.r_div}, [u], ag_tun_unit, DEFAULT_BUDGETS)
                    ad_rows.append(row)
                write_csv(results_dir / "exploration_AD.csv", ad_rows)
                win_ad_id, ad_reason = select_exploration_variant(ad_rows, "AG", "fallback_no_admissible_AD")
                win_ad = next((v for v in ad_vars if v.variant_id == win_ad_id), ADVariant("AG", 1.0, 0))
                sel_ad_payload = {"selected": asdict(win_ad), "reason": ad_reason, "evaluated_variants": len(ad_rows)}
                sel_ad_payload["sha256"] = sha256_bytes(json.dumps(sel_ad_payload, sort_keys=True).encode("utf-8"))
                write_json(results_dir / "selection_AD.json", sel_ad_payload)
                stage_times["A2"] = perf_counter() - t0
                _log_msg(log_path, f"[A2] complete: winner={win_ad_id} ({ad_reason}) elapsed={stage_times['A2']:.1f}s")
            except Exception as exc:
                stage_times["A2"] = perf_counter() - t0
                _record_err("A2", exc)

        pg_sel, _ = _load_or_default_pg()
        ad_sel, _ = _load_or_default_ad()

        b_units: list[dict] = []
        kmb_identical = True
        compact_b: dict = {}
        net_rows_b: list[dict] = []
        comp_rows_b: list[dict] = []
        by_net_b: list[dict] = []
        ablation_units: list[dict] = []

        # STAGE B (C1 Confirmation)
        if "B" in requested or "E" in requested:
            t0 = perf_counter()
            try:
                b_sizes = {21: list(range(1, 11)), 7: [1, 3, 5, 10], 3: [1, 3, 5, 10], 1: [1, 3, 5, 10]}
                jobs_b = [
                    dict(
                        eval_path=str(results_dir / "eval_trials" / f"B__{m}.npz"),
                        stage="B", arm=m, method=m, seed="", budgets=DEFAULT_BUDGETS,
                        centre_key="C1", size_counts=b_sizes, f_div=ad_sel.f_div, r_div=ad_sel.r_div,
                        random_trials=b_rand_trials, failure_seed=b_fail_seed, include_own_site=True,
                    )
                    for m in ("AG", "MG", "KMB", "TO", "AD")
                ] + [
                    dict(
                        eval_path=str(results_dir / "eval_trials" / f"B__PG__s{s}.npz"),
                        stage="B", arm="PG", method="PG", seed=s, variant=asdict(pg_sel),
                        variant_id=pg_sel.variant_id, p_pool=pg_sel.p_pool, r_pool=pg_sel.r_pool,
                        budgets=DEFAULT_BUDGETS, centre_key="C1", size_counts=b_sizes,
                        random_trials=b_rand_trials, failure_seed=b_fail_seed, include_own_site=True,
                        save_ckpt=(s in set(d5_seeds)),
                    )
                    for s in b_seeds
                ]
                b_units = _map_jobs(pool, _worker_network_unit, jobs_b, n_workers)
                # Detect MG == KMB bitwise across both budgets
                mg_u = next(u for u in b_units if u["meta"]["arm"] == "MG")
                kmb_u = next(u for u in b_units if u["meta"]["arm"] == "KMB")
                kmb_identical = all(
                    np.array_equal(mg_u["edges_by_budget"].get(b), kmb_u["edges_by_budget"].get(b))
                    for b in DEFAULT_BUDGETS
                )
                b_units_filtered = [u for u in b_units if not (kmb_identical and u["meta"]["arm"] == "KMB")]
                net_rows_b, feas_b, comp_rows_b, by_net_b, compact_b = _aggregate_comparison(b_units_filtered, surf)
                for r in net_rows_b:
                    r["dataset"] = "C1"

                # Pool ablation + PG_default
                pg_def = default_pg_variant()
                abl_jobs = [
                    dict(
                        eval_path=str(results_dir / "eval_trials" / f"B__PG_shared__s{s}.npz"),
                        stage="B", arm="PG_shared", method="PG", seed=s, variant=asdict(pg_sel),
                        variant_id=pg_sel.variant_id, pool_mode="shared",
                        budgets=DEFAULT_BUDGETS, centre_key="C1", size_counts={21: list(range(1, 11))},
                    )
                    for s in b_seeds
                ]
                if not pg_sel.is_default:
                    abl_jobs += [
                        dict(
                            eval_path=str(results_dir / "eval_trials" / f"B__PG_default__s{s}.npz"),
                            stage="B", arm="PG_default", method="PG", seed=s, variant=asdict(pg_def),
                            variant_id=pg_def.variant_id, pool_mode="own_guided",
                            p_pool=pg_def.p_pool, r_pool=pg_def.r_pool,
                            budgets=DEFAULT_BUDGETS, centre_key="C1", size_counts={21: list(range(1, 11))},
                        )
                        for s in b_seeds
                    ]
                ablation_units = _map_jobs(pool, _worker_network_unit, abl_jobs, n_workers)
                if pg_sel.is_default:
                    for u in b_units:
                        if u["meta"]["arm"] == "PG":
                            for b in DEFAULT_BUDGETS:
                                for (mod, side, k), triple in u["compact_by_budget"].get(b, {}).items():
                                    if side == 21:
                                        compact_b.setdefault(("PG_default", b, mod, 21, k), []).append(triple)
                # Build compact_b entries for PG_shared & non-default PG_default and ablation_pool.csv
                abl_rows = [
                    r for r in comp_rows_b
                    if r["method"] in ("PG", "AG", "TO") and r["damage"] == "shared_squares" and r["square_side_cells"] == 21
                ]
                _, _, abl_extra_comp, _, abl_extra_compact = _aggregate_comparison(ablation_units, surf)
                abl_rows.extend([r for r in abl_extra_comp if r["damage"] == "shared_squares"])
                if pg_sel.is_default:
                    for r in comp_rows_b:
                        if r["method"] == "PG" and r["damage"] == "shared_squares" and r["square_side_cells"] == 21:
                            abl_rows.append({**r, "method": "PG_default"})
                for key_c, items_c in abl_extra_compact.items():
                    compact_b[key_c] = items_c

                write_csv(results_dir / "networks.csv", net_rows_b)
                write_csv(results_dir / "feasibility.csv", feas_b)
                write_csv(results_dir / "comparison.csv", comp_rows_b)
                write_csv(results_dir / "by_network.csv", by_net_b)
                write_csv(results_dir / "h5_grid.csv", [r for r in comp_rows_b if r["damage"] == "shared_squares"])
                write_csv(results_dir / "ablation_pool.csv", abl_rows)
                packed_nets = {}
                for u in b_units_filtered:
                    for b, arr in u["edges_by_budget"].items():
                        rec = u["meta"]["network_records"][str(b)]
                        packed_nets[f"{rec['method']}_{rec['seed']}_{b}"] = arr
                save_npz(results_dir / "networks.npz", compressed=True, **packed_nets)
                stage_times["B"] = perf_counter() - t0
                _log_msg(log_path, f"[B] complete (kmb_identical={kmb_identical}) elapsed={stage_times['B']:.1f}s")
            except Exception as exc:
                stage_times["B"] = perf_counter() - t0
                _record_err("B", exc)

        # Helper to compute E (used both provisionally after B and finally after C & D)
        def _run_stage_e(provisional: bool) -> None:
            t_e = perf_counter()
            has_ad = True
            c1_fam = evaluate_hypothesis_families(
                compact_b, "PG", DEFAULT_BUDGETS, kmb_identical, has_ad=has_ad, draws=draws_boot, seed=BOOTSTRAP_SEED
            )
            for fam, rows in c1_fam.items():
                write_csv(results_dir / f"tests_{fam}_C1.csv", rows)

            pg_def_fam = evaluate_hypothesis_families(
                compact_b, "PG_default", DEFAULT_BUDGETS, kmb_identical, has_ad=has_ad, draws=draws_boot, seed=BOOTSTRAP_SEED + 100
            )
            for fam, rows in pg_def_fam.items():
                write_csv(results_dir / f"tests_{fam}_PGdefault_C1.csv", rows)

            c2_h3_path = results_dir / "tests_H3_C2.csv"
            c2_h3_rows = []
            if c2_h3_path.is_file() and not provisional:
                with c2_h3_path.open(newline="", encoding="utf-8") as fh:
                    c2_h3_rows = [{**r, "difference_pp": float(r["difference_pp"]), "p_holm": float(r["p_holm"])} for r in csv.DictReader(fh)]

            # Intact mean trip & energy diff vs AG (550 km primary reference)
            trip_cost_pct, energy_cost_pct = None, None
            pg_550 = [r for r in net_rows_b if r["method"] == "PG" and int(r["budget_km"]) == 550 and r.get("intact_mean_trip_km")]
            ag_550 = [r for r in net_rows_b if r["method"] == "AG" and int(r["budget_km"]) == 550 and r.get("intact_mean_trip_km")]
            if pg_550 and ag_550:
                pg_t = float(np.mean([float(r["intact_mean_trip_km"]) for r in pg_550]))
                ag_t = float(ag_550[0]["intact_mean_trip_km"])
                trip_cost_pct = 100.0 * (pg_t - ag_t) / ag_t if ag_t else None
                pg_en = float(np.mean([float(r["weighted_energy_kWh"]) for r in pg_550]))
                ag_en = float(ag_550[0]["weighted_energy_kWh"])
                energy_cost_pct = 100.0 * (pg_en - ag_en) / ag_en if ag_en else None

            claim = select_main_claim(
                c1_fam.get("H3", []), c1_fam.get("H2", []), c1_fam.get("H4", []), c1_fam.get("H6", []),
                h3_c2=None if provisional or not c2_h3_rows else c2_h3_rows,
                trip_cost_pct=trip_cost_pct, energy_cost_pct=energy_cost_pct,
            )

            # Compute 95% CIs on PG availability curves for fig4 / fig4b
            pg_ci = []
            for b in DEFAULT_BUDGETS:
                for mod in MODELS:
                    for k in range(1, 11):
                        items = compact_b.get(("PG", b, mod, 21, k))
                        if not items:
                            continue
                        mat = trial_metric_matrix(items, "reachable_share")
                        # One-sample bootstrap via difference against zero reference
                        zero_ref = np.zeros((1, mat.shape[1]), dtype=np.float64)
                        st = paired_bootstrap_compare(mat, zero_ref, draws=min(draws_boot, 2000), seed=BOOTSTRAP_SEED + k, chunk_size=250)
                        pg_ci.append(dict(budget_km=b, hazard_model=mod, cuts=k, lo_95_pct=st["lower_95_pp"], hi_95_pct=st["upper_95_pp"]))

            # Identify PG median seed on U-k3 at 550 km for fig2 & fig3
            pg_seed_scores = []
            for r in by_net_b:
                if r["method"] == "PG" and int(r["budget_km"]) == 550 and r["damage"] == "shared_squares" and r["hazard_model"] == "U" and int(r["square_side_cells"]) == 21 and int(r["cuts"]) == 3:
                    pg_seed_scores.append((float(r["reachable_share"]), int(r["seed"])))
            pg_med_seed = sorted(pg_seed_scores)[len(pg_seed_scores) // 2][1] if pg_seed_scores else b_seeds[0]

            map_designs_550 = {}
            pg_pipe_trace = None
            pg_pipe_skel = None
            pg_pipe_design_550 = None
            for u in b_units:
                for b, arr in u["edges_by_budget"].items():
                    if int(b) != 550:
                        continue
                    rec = u["meta"]["network_records"][str(b)]
                    if rec["method"] in ("AG", "AD", "MG", "TO") or (rec["method"] == "PG" and int(rec["seed"]) == pg_med_seed):
                        legs = [[tuple(e) for e in leg] for leg in u["legs_by_budget"].get(int(b), [])]
                        net = Network(set(map(tuple, arr.tolist())), set(surf.nodes))
                        dummy_design = type("D", (), {"network": net, "ring_legs": legs})()
                        map_designs_550[(rec["method"], rec["seed"], 550)] = {"design": dummy_design}
                        if rec["method"] == "PG":
                            pg_pipe_skel_net, pg_pipe_trace, _ = simulate_pg_skeleton(
                                surf, cfg.settings["agents"], pg_sel, pg_med_seed, _WORKER_CTX["food_cache"], need_trace=True
                            )
                            pg_pipe_skel = pg_pipe_skel_net.edges
                            pg_pipe_design_550 = dummy_design

            fig_meta = {
                "provisional": provisional,
                "pg_availability_ci": pg_ci,
                "pg_median_seed": pg_med_seed,
                "map_designs_550": map_designs_550,
                "pg_pipeline_trace": pg_pipe_trace,
                "pg_pipeline_skeleton": pg_pipe_skel,
                "pg_pipeline_design_550": pg_pipe_design_550,
                "t_hit_map": hazard_hit_map(surf, "T", 21),
            }
            generate_all_figures(surf, cfg, results_dir, paper_dir, fig_meta, kmb_identical)
            generate_tables_and_text(results_dir, paper_dir, proto_info, claim, fig_meta, kmb_identical, failed_stages)

            manifest = {
                "git_commit": proto_info["git_commit"],
                "git_tag": proto_info["git_tag"],
                "protocol_sha256": proto_info["protocol_sha256"],
                "config_sha256": cfg.sha256,
                "surface_signature": surf.signature(),
                "versions": exp.versions,
                "os": platform.platform(),
                "python": sys.version.split()[0],
                "workers": n_workers,
                "smoke": smoke,
                "provisional": provisional,
                "stage_times_s": stage_times,
                "failed_stages": failed_stages,
                "claim": claim,
            }
            write_json(results_dir / "run_manifest.json", manifest)
            stage_times["E"] = stage_times.get("E", 0.0) + (perf_counter() - t_e)
            _log_msg(log_path, f"[E{' provisional' if provisional else ''}] complete: claim={claim['code']} ({paper_dir / 'SUMMARY.md'})")

        # Intermediate Stage E after B
        if "E" in requested and "B" in requested:
            try:
                _run_stage_e(provisional=("C" in requested or "D" in requested))
            except Exception as exc:
                _record_err("E_provisional", exc)

        # STAGE C (C2 Replication)
        if "C" in requested:
            t0 = perf_counter()
            try:
                c_jobs = [
                    dict(
                        eval_path=str(results_dir / "eval_trials" / f"C__{m}.npz"),
                        stage="C", arm=m, method=m, seed="", budgets=DEFAULT_BUDGETS,
                        centre_key="C2", size_counts={21: [3, 10]}, f_div=ad_sel.f_div, r_div=ad_sel.r_div,
                    )
                    for m in (("AG", "MG", "TO", "AD") if kmb_identical else ("AG", "MG", "KMB", "TO", "AD"))
                ] + [
                    dict(
                        eval_path=str(results_dir / "eval_trials" / f"C__PG__s{s}.npz"),
                        stage="C", arm="PG", method="PG", seed=s, variant=asdict(pg_sel),
                        variant_id=pg_sel.variant_id, p_pool=pg_sel.p_pool, r_pool=pg_sel.r_pool,
                        budgets=DEFAULT_BUDGETS, centre_key="C2", size_counts={21: [3, 10]},
                    )
                    for s in c_seeds
                ]
                c_units = _map_jobs(pool, _worker_network_unit, c_jobs, n_workers)
                _, _, _, _, compact_c = _aggregate_comparison(c_units, surf)
                c2_fam = evaluate_hypothesis_families(
                    compact_c, "PG", DEFAULT_BUDGETS, kmb_identical,
                    has_ad=True, draws=draws_boot, seed=BOOTSTRAP_SEED + 500, include_h1_h2=False,
                )
                for fam in ("H3", "H4", "H6"):
                    write_csv(results_dir / f"tests_{fam}_C2.csv", c2_fam[fam])
                c1_h3 = _load_csv_floats(results_dir / "tests_H3_C1.csv")
                c1_h4 = _load_csv_floats(results_dir / "tests_H4_C1.csv")
                c1_h6 = _load_csv_floats(results_dir / "tests_H6_C1.csv")
                rep_rows = summarize_c2_replication({"H3": c1_h3, "H4": c1_h4, "H6": c1_h6}, c2_fam)
                write_csv(results_dir / "tests_C2_replication.csv", rep_rows)
                stage_times["C"] = perf_counter() - t0
                _log_msg(log_path, f"[C] complete elapsed={stage_times['C']:.1f}s")
            except Exception as exc:
                stage_times["C"] = perf_counter() - t0
                _record_err("C", exc)

        # STAGE D (Optional D1..D5)
        if "D" in requested:
            t_d = perf_counter()
            # D1: 450 and 600 km
            try:
                t1 = perf_counter()
                d1_jobs = [
                    dict(
                        eval_path=str(results_dir / "eval_trials" / f"D1__{m}.npz"),
                        stage="D1", arm=m, method=m, seed="", budgets=OPTIONAL_BUDGETS,
                        centre_key="C1", size_counts={21: [3, 10]}, f_div=ad_sel.f_div, r_div=ad_sel.r_div,
                    )
                    for m in (("AG", "MG", "TO", "AD") if kmb_identical else ("AG", "MG", "KMB", "TO", "AD"))
                ] + [
                    dict(
                        eval_path=str(results_dir / "eval_trials" / f"D1__PG__s{s}.npz"),
                        stage="D1", arm="PG", method="PG", seed=s, variant=asdict(pg_sel),
                        variant_id=pg_sel.variant_id, p_pool=pg_sel.p_pool, r_pool=pg_sel.r_pool,
                        budgets=OPTIONAL_BUDGETS, centre_key="C1", size_counts={21: [3, 10]},
                    )
                    for s in d1_seeds
                ]
                d1_units = _map_jobs(pool, _worker_network_unit, d1_jobs, n_workers)
                _, d1_feas, d1_comp, _, _ = _aggregate_comparison(d1_units, surf)
                feas_cnt = defaultdict(lambda: [0, 0])
                for r in d1_feas:
                    feas_cnt[(r["method"], int(r["budget_km"]))][1] += 1
                    feas_cnt[(r["method"], int(r["budget_km"]))][0] += int(bool(r["feasible"]))
                for r in d1_comp:
                    ok, tot = feas_cnt[(r["method"], int(r["budget_km"]))]
                    r["feasible_networks"] = ok
                    r["expected_networks"] = tot
                write_csv(results_dir / "budgets_450_600.csv", [r for r in d1_comp if r["damage"] == "shared_squares"])
                stage_times["D1"] = perf_counter() - t1
                _log_msg(log_path, f"[D1] complete elapsed={stage_times['D1']:.1f}s")
            except Exception as exc:
                _record_err("D1", exc)

            # D2: Mechanism on C1 networks
            try:
                t2 = perf_counter()
                hit_maps = {m: hazard_hit_map(surf, m, 21) for m in MODELS}
                mech_rows = []
                for u in [x for x in b_units if not (kmb_identical and x["meta"]["arm"] == "KMB")]:
                    for b, arr in u["edges_by_budget"].items():
                        rec = u["meta"]["network_records"][str(b)]
                        net = Network(set(map(tuple, arr.tolist())), set(surf.nodes))
                        from lunar.resilience import RoadGraph
                        rg = RoadGraph(surf, net)
                        legs = [[tuple(e) for e in leg] for leg in u["legs_by_budget"].get(int(b), [])]
                        srows_b = [sr for sr in u["meta"]["summary_rows"] if int(sr["budget_km"]) == int(b)]
                        mech = compute_network_mechanism(surf, net, rg, legs, hit_maps, srows_b, square_side_m=21 * surf.cell)
                        mech_rows.append(dict(method=rec["method"], seed=rec["seed"], budget_km=int(b), **mech))
                write_csv(results_dir / "mechanism.csv", mech_rows)
                stage_times["D2"] = perf_counter() - t2
                _log_msg(log_path, f"[D2] complete elapsed={stage_times['D2']:.1f}s")
            except Exception as exc:
                _record_err("D2", exc)

            # D3: Native skeleton & trace-trimmed 500/550
            try:
                t3 = perf_counter()
                d3_jobs = [dict(variant=asdict(pg_sel), seed=s, centre_key="C1") for s in d3_seeds]
                d3_raw = _map_jobs(pool, _worker_d3_native_unit, d3_jobs, n_workers)
                grouped = defaultdict(list)
                for chunk in d3_raw:
                    for r in chunk:
                        grouped[(r["method"], int(r["budget_km"]), r["hazard_model"], int(r["cuts"]))].append(r)
                nat_summary = []
                for (m, b, mod, k), srows in sorted(grouped.items()):
                    nat_summary.append(
                        dict(
                            method=m, budget_km=b, hazard_model=mod, square_side_cells=21, cuts=k,
                            networks=len(srows),
                            mean_tl_km=float(np.mean([float(x["TL_km"]) for x in srows])),
                            reachable_share=float(np.mean([float(x["reachable_share"]) for x in srows])),
                            all_connected_share=float(np.mean([float(x["all_connected_share"]) for x in srows])),
                        )
                    )
                write_csv(results_dir / "native.csv", nat_summary)
                stage_times["D3"] = perf_counter() - t3
                _log_msg(log_path, f"[D3] complete elapsed={stage_times['D3']:.1f}s")
            except Exception as exc:
                _record_err("D3", exc)

            # D4: ring_separation_m sensitivity
            try:
                t4 = perf_counter()
                d4_jobs = []
                for sep in SEPARATION_GRID_M:
                    for m in (("AG", "MG", "TO", "AD") if kmb_identical else ("AG", "MG", "KMB", "TO", "AD")):
                        d4_jobs.append(
                            dict(
                                eval_path=str(results_dir / "eval_trials" / f"D4__sep{sep}__{m}.npz"),
                                stage="D4", arm=m, method=m, seed="", budgets=DEFAULT_BUDGETS,
                                centre_key="C1", size_counts={21: [3]}, f_div=ad_sel.f_div, r_div=ad_sel.r_div,
                                ring_separation_m=sep,
                            )
                        )
                    for s in d4_seeds:
                        d4_jobs.append(
                            dict(
                                eval_path=str(results_dir / "eval_trials" / f"D4__sep{sep}__PG__s{s}.npz"),
                                stage="D4", arm="PG", method="PG", seed=s, variant=asdict(pg_sel),
                                variant_id=pg_sel.variant_id, p_pool=pg_sel.p_pool, r_pool=pg_sel.r_pool,
                                budgets=DEFAULT_BUDGETS, centre_key="C1", size_counts={21: [3]},
                                ring_separation_m=sep,
                            )
                        )
                d4_units = _map_jobs(pool, _worker_network_unit, d4_jobs, n_workers)
                sep_rows = []
                per_sep = len(d4_jobs) // len(SEPARATION_GRID_M)
                for i_sep, sep in enumerate(SEPARATION_GRID_M):
                    sub_u = d4_units[i_sep * per_sep : (i_sep + 1) * per_sep]
                    nr_sep, f_sep, comp_sep, _, _ = _aggregate_comparison(sub_u, surf)
                    v_lu = defaultdict(list)
                    for nr in nr_sep:
                        if nr.get("ring_vulnerable_share") is not None:
                            v_lu[(nr["method"], int(nr["budget_km"]))].append(float(nr["ring_vulnerable_share"]))
                    for r in comp_sep:
                        if r["damage"] == "shared_squares" and r["hazard_model"] in ("U", "T"):
                            vs = v_lu.get((r["method"], int(r["budget_km"])), [])
                            r["ring_separation_m"] = sep
                            r["ring_vulnerable_share"] = float(np.mean(vs)) if vs else None
                            sep_rows.append(r)
                write_csv(results_dir / "sensitivity_separation.csv", sep_rows)
                stage_times["D4"] = perf_counter() - t4
                _log_msg(log_path, f"[D4] complete elapsed={stage_times['D4']:.1f}s")
            except Exception as exc:
                _record_err("D4", exc)

            # D5: post-closure adaptation
            try:
                t5 = perf_counter()
                closure_centres = _valid_d5_closures(surf, d5_closures_n, d5_closure_seed)
                ctrl_orig = {}
                pg_orig = defaultdict(dict)
                for u in b_units:
                    for b, arr in u["edges_by_budget"].items():
                        rec = u["meta"]["network_records"][str(b)]
                        if rec["method"] in ("AG", "TO"):
                            ctrl_orig[(rec["method"], int(b))] = arr
                        elif rec["method"] == "PG":
                            pg_orig[int(rec["seed"])][(rec["method"], int(b))] = arr

                d5_jobs = []
                for c_idx, c_cell in enumerate(closure_centres):
                    for s_i, seed in enumerate(d5_seeds):
                        d5_jobs.append(
                            dict(
                                variant=asdict(pg_sel),
                                seed=seed,
                                closure_idx=c_idx,
                                centre_cell=c_cell,
                                include_deterministic=(s_i == 0),
                                orig_edges={**ctrl_orig, **pg_orig[seed]},
                                eval_trials=d5_eval_trials,
                                eval_seed=d5_closure_seed + 100 + c_idx,
                            )
                        )
                d5_raw = _map_jobs(pool, _worker_d5_closure_unit, d5_jobs, n_workers)
                d5_rows = [r for chunk in d5_raw for r in chunk]
                write_csv(results_dir / "adaptation.csv", d5_rows)
                stage_times["D5"] = perf_counter() - t5
                _log_msg(log_path, f"[D5] complete elapsed={stage_times['D5']:.1f}s")
            except Exception as exc:
                _record_err("D5", exc)
            stage_times["D"] = perf_counter() - t_d

        # Final Stage E assembly
        if "E" in requested:
            try:
                _run_stage_e(provisional=False)
            except Exception as exc:
                _record_err("E_final", exc)

        total_s = perf_counter() - t_total_start
        _log_msg(log_path, f"DONE total_s={total_s:.1f}s summary={paper_dir / 'SUMMARY.md'}")
        return 0
    finally:
        if pool is not None:
            pool.shutdown(wait=True)


def _load_csv_floats(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    out = []
    with path.open(newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            d = dict(r)
            for k in ("difference_pp", "lower_95_pp", "upper_95_pp", "lower_90_pp", "p_value", "p_holm"):
                if d.get(k) not in (None, ""):
                    d[k] = float(d[k])
            for k in ("budget_km", "cuts", "square_side_cells"):
                if d.get(k) not in (None, ""):
                    d[k] = int(float(d[k]))
            out.append(d)
    return out


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Overnight IEEE Paper v3 experiment runner")
    parser.add_argument("--config", type=Path, default=Path("config.yml"), help="Path to config.yml")
    parser.add_argument("--smoke", action="store_true", help="Fast smoke run using tuning seeds only")
    parser.add_argument("--stages", type=str, default=None, help="Comma-separated stages (A1,A2,B,C,D,E)")
    parser.add_argument("--skip-optional", action="store_true", help="Skip optional stage D")
    parser.add_argument("--workers", type=int, default=None, help="Parallel worker processes (default cpu_count-1)")
    parser.add_argument("--fresh", action="store_true", help="Clear cache directory before running (never touches protocol)")
    parser.add_argument("--pack", action="store_true", help="Create paper_v3_results.zip archive")
    parser.add_argument("--check-only", action="store_true", help="Verify preregistered protocol and git tag without running")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    verify_seed_disjointness(smoke=args.smoke)
    repo_root = Path(__file__).resolve().parents[2]
    results_dir = repo_root / ("results/budget_v3_smoke" if args.smoke else "results/budget_v3")
    paper_dir = repo_root / ("paper_smoke" if args.smoke else "paper")

    if args.pack and args.stages is None and not args.check_only and not args.fresh:
        zip_path = pack_results(repo_root, results_dir, paper_dir, smoke=args.smoke)
        print(f"Packed: {zip_path}", flush=True)
        return 0

    stages = [s.strip() for s in args.stages.split(",") if s.strip()] if args.stages else None
    rc = run_pipeline(
        config_path=args.config,
        smoke=args.smoke,
        stages=stages,
        skip_optional=args.skip_optional,
        workers=args.workers,
        fresh=args.fresh,
        check_only=args.check_only,
    )
    if rc == 0 and args.pack:
        zip_path = pack_results(repo_root, results_dir, paper_dir, smoke=args.smoke)
        print(f"Packed: {zip_path}", flush=True)
    return rc
