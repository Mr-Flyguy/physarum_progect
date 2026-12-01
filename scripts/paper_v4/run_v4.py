"""Single-command resumable pipeline for paper_v4 (Stages A -> B -> C -> report)."""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import hashlib
import json
import math
import multiprocessing
import os
from pathlib import Path
import shutil
import sys
from time import perf_counter

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np

from lunar.network import Network, SlimeMoldSimulation, Surface, astar, baseline_edges, reference_paths, save_npz, station_hull_distance
from lunar.resilience import RoadGraph
from lunar.surface import Config, Prepared

from scripts.paper_v3.hazards import evaluate_network_suite, sample_centres
from scripts.paper_v3.networks import ad_pool_and_guide, build_design_with_pool_rule, simulate_pg_skeleton
from scripts.paper_v3.protocol import (
    ADVariant,
    CONSTRUCTION_RULES,
    DEFAULT_BUDGETS,
    TRIP_LIMIT_RATIO,
    PGVariant,
    default_pg_variant,
    sha256_bytes,
)

from scripts.paper_v4.figures_tables import generate_v4_reports
from scripts.paper_v4.helpers import (
    assert_radius5_matches_v3,
    assert_test_summary_matches_csv,
    compute_exposure_metrics,
    evaluate_stage_b_hypotheses,
    hazard_hit_map_radius,
    out_of_reach_share,
    run_paired_bootstrap_batch,
    select_v4_variants,
    write_csv_rows,
    write_json_lf,
)
from scripts.paper_v4.protocol_v4 import (
    AD_V4_PARAMS,
    CONTROLS,
    D5_RADIUS_M,
    D20_RADIUS_M,
    MODELS,
    OUT_OF_REACH_MAX_PCT,
    PROFILES,
    SMOKE_A_SEEDS,
    SMOKE_B_D5_AREA_SEEDS,
    SMOKE_B_D20_AREA_SEEDS,
    SMOKE_B_SEEDS,
    SMOKE_C_AREA_SEEDS,
    SMOKE_STAGE_C_RADII_M,
    SQUARE_SIDE_CELLS,
    STAGE_A_D5_AREA_SEEDS,
    STAGE_A_D20_AREA_SEEDS,
    STAGE_A_K,
    STAGE_A_SEEDS,
    STAGE_B_D5_AREA_SEEDS,
    STAGE_B_D5_K,
    STAGE_B_D20_AREA_SEEDS,
    STAGE_C_AREA_SEEDS,
    STAGE_C_K,
    STAGE_C_RADII_M,
    V4_BOOTSTRAP_SEED,
    pg_v3_variant,
    stage_a_variants,
    verify_v4_protocol_lock,
)
from scripts.paper_v4.helpers import centre_pool_and_probs_radius


_WORKER_CTX: dict = {}


def _log(log_path: Path, message: str) -> None:
    line = message.rstrip()
    print(line, flush=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def _warmup_numba(surface: Surface, cfg: Config) -> None:
    settings = dict(
        cfg.settings["agents"],
        agents=32,
        exploration_steps=2,
        max_steps=2,
        spawn_hull_margin_m=10000,
        territory_falloff_m=5000,
    )
    sim = SlimeMoldSimulation(surface, settings, np.random.default_rng(1), settings["decay_rate"], food_cache={})
    sim.step()
    astar(surface, surface.nodes[0], surface.nodes[1])


def _ensure_centres_bundle(
    surface: Surface,
    hull_m: np.ndarray,
    results_dir: Path,
    proto: dict,
    profile_name: str,
    smoke: bool,
) -> dict[str, str]:
    centres_dir = results_dir / "cache" / "centres"
    centres_dir.mkdir(parents=True, exist_ok=True)

    prof = PROFILES[profile_name]
    k_eq_10 = int(proto["zones"]["k_eq"]["10"])
    d20_max_k = max(10, k_eq_10)

    specs: list[tuple[str, float, int, int, dict[str, int]]] = []
    if smoke:
        sm = proto["smoke"]
        trials_a = int(sm["trials"])
        trials_b = int(sm["trials"])
        trials_c = int(sm["trials"])
        specs.append(("a_D5", D5_RADIUS_M, trials_a, 10, STAGE_A_D5_AREA_SEEDS))
        specs.append(("a_D20", D20_RADIUS_M, trials_a, 10, STAGE_A_D20_AREA_SEEDS))
        specs.append(("b_D5", D5_RADIUS_M, trials_b, 10, SMOKE_B_D5_AREA_SEEDS))
        specs.append(("b_D20", D20_RADIUS_M, trials_b, d20_max_k, SMOKE_B_D20_AREA_SEEDS))
        for r_m in SMOKE_STAGE_C_RADII_M:
            specs.append((f"c_r{r_m}", float(r_m), trials_c, 10, SMOKE_C_AREA_SEEDS))
    else:
        trials_a = int(proto["stage_a"]["trials"])
        trials_b = int(prof["stage_b_trials"])
        trials_c = int(prof["stage_c_trials"])
        specs.append(("a_D5", D5_RADIUS_M, trials_a, 10, STAGE_A_D5_AREA_SEEDS))
        specs.append(("a_D20", D20_RADIUS_M, trials_a, 10, STAGE_A_D20_AREA_SEEDS))
        specs.append(("b_D5", D5_RADIUS_M, trials_b, 10, STAGE_B_D5_AREA_SEEDS))
        specs.append(("b_D20", D20_RADIUS_M, trials_b, d20_max_k, STAGE_B_D20_AREA_SEEDS))
        for r_m in STAGE_C_RADII_M:
            specs.append((f"c_r{r_m}", float(r_m), trials_c, 10, STAGE_C_AREA_SEEDS))

    files: dict[str, str] = {}
    for key, r_m, n_trials, max_k, seed_map in specs:
        fpath = centres_dir / f"{key}.npz"
        files[key] = str(fpath)
        if fpath.is_file():
            continue
        arrays = {}
        for mod in MODELS:
            pool, probs = centre_pool_and_probs_radius(surface, mod, r_m, hull_m=hull_m)
            arrays[mod] = sample_centres(pool, probs, trials=n_trials, max_k=max_k, seed=int(seed_map[mod]))
        save_npz(fpath, compressed=True, **arrays)
    return files


def _init_worker(config_path: str, results_dir: str, centre_files: dict[str, str], radii_m: list[float]) -> None:
    cfg = Config(Path(config_path))
    prep = Prepared(cfg)
    surf = Surface(prep)
    routes, ref = reference_paths(surf, cfg.file("prepared") / "path_cache")
    hull_m = station_hull_distance(surf, surf.allowed)

    centres_loaded: dict[str, dict[str, np.ndarray]] = {}
    for key, fpath in centre_files.items():
        with np.load(fpath, allow_pickle=False) as npz:
            centres_loaded[key] = {m: npz[m] for m in MODELS}

    hit_maps: dict[float, dict[str, np.ndarray]] = {}
    for r_m in sorted({D5_RADIUS_M, D20_RADIUS_M, *(float(x) for x in radii_m)}):
        hit_maps[float(r_m)] = {
            mod: hazard_hit_map_radius(surf, mod, float(r_m), SQUARE_SIDE_CELLS, hull_m=hull_m)
            for mod in MODELS
        }

    _WORKER_CTX.clear()
    _WORKER_CTX.update(
        config=cfg,
        prepared=prep,
        surface=surf,
        hull_m=hull_m,
        hull_flat=hull_m.ravel(),
        routes=routes,
        reference=ref,
        results_dir=Path(results_dir),
        food_cache={},
        centres=centres_loaded,
        hit_maps=hit_maps,
    )


def _skel_cache_path(results_dir: Path, growth_key: tuple, seed: int) -> Path:
    gh = sha256_bytes(json.dumps(list(growth_key)).encode("utf-8"))[:12]
    return results_dir / "cache" / "skeletons" / f"{gh}_s{seed}.npz"


def _design_cache_path(results_dir: Path, arm_or_vid: str, seed: int | str) -> Path:
    s_tag = "det" if seed == "" else f"s{seed}"
    return results_dir / "cache" / "designs" / f"{arm_or_vid}_{s_tag}.npz"


def _stage_unit_path(results_dir: Path, stage_dir: str, arm_or_vid: str, seed: int | str) -> Path:
    s_tag = "det" if seed == "" else f"s{seed}"
    return results_dir / "cache" / stage_dir / f"{arm_or_vid}_{s_tag}.npz"


def _worker_skeleton_task(job: tuple[dict, int]) -> str:
    v_dict, seed = job
    var = PGVariant(**v_dict)
    surf = _WORKER_CTX["surface"]
    cfg = _WORKER_CTX["config"]
    res_dir = _WORKER_CTX["results_dir"]
    sp = _skel_cache_path(res_dir, var.growth_key(), int(seed))
    if sp.is_file():
        return str(sp)
    net, _, _ = simulate_pg_skeleton(
        surf,
        cfg.settings["agents"],
        var,
        int(seed),
        _WORKER_CTX["food_cache"],
        need_trace=False,
    )
    sp.parent.mkdir(parents=True, exist_ok=True)
    save_npz(sp, compressed=True, edges=np.asarray(sorted(net.edges), dtype=np.int32).reshape(-1, 2))
    return str(sp)


def _load_or_build_designs(arm_method: str, arm_or_vid: str, seed: int | str, v_dict: dict | None) -> tuple[dict, dict]:
    """Load cached 500/550 km designs or build once via build_design_with_pool_rule / ad_pool_and_guide."""
    surf = _WORKER_CTX["surface"]
    cfg = _WORKER_CTX["config"]
    routes = _WORKER_CTX["routes"]
    ref = _WORKER_CTX["reference"]
    hull_flat = _WORKER_CTX["hull_flat"]
    res_dir = _WORKER_CTX["results_dir"]
    dpath = _design_cache_path(res_dir, arm_or_vid, seed)

    if dpath.is_file():
        with np.load(dpath, allow_pickle=False) as npz:
            meta = json.loads(str(npz["meta_json"].item()))
            edges_map = {int(b): npz[f"edges_b{b}"] for b in DEFAULT_BUDGETS if f"edges_b{b}" in npz.files}
            return meta, edges_map

    guide_edges = None
    ad_routes = None
    p_pool, r_pool = 0.6, 3000.0
    if arm_method == "AG":
        guide_edges = baseline_edges("astar", surf, routes, ref)
    elif arm_method == "MG":
        guide_edges = baseline_edges("mst", surf, routes, ref)
    elif arm_method == "TO":
        guide_edges = None
    elif arm_method == "AD":
        ad_routes, guide_edges = ad_pool_and_guide(surf, float(AD_V4_PARAMS["f_div"]), int(AD_V4_PARAMS["r_div"]), base_routes=routes)
    elif arm_method == "PG":
        assert v_dict is not None
        var = PGVariant(**v_dict)
        p_pool, r_pool = float(var.p_pool), float(var.r_pool)
        sp = _skel_cache_path(res_dir, var.growth_key(), int(seed))
        if sp.is_file():
            with np.load(sp, allow_pickle=False) as npz:
                guide_edges = set(map(tuple, npz["edges"].tolist()))
        else:
            net, _, _ = simulate_pg_skeleton(
                surf, cfg.settings["agents"], var, int(seed), _WORKER_CTX["food_cache"], need_trace=False
            )
            guide_edges = net.edges
            sp.parent.mkdir(parents=True, exist_ok=True)
            save_npz(sp, compressed=True, edges=np.asarray(sorted(guide_edges), dtype=np.int32).reshape(-1, 2))
    else:
        raise ValueError(f"Unsupported method: {arm_method}")

    built = build_design_with_pool_rule(
        surf,
        arm_method,
        ref,
        routes,
        guide_edges,
        DEFAULT_BUDGETS,
        pool_mode="own_guided",
        p_pool=p_pool,
        r_pool=r_pool,
        ad_routes=ad_routes,
        ring_separation_m=CONSTRUCTION_RULES["ring_separation_m"],
    )

    records: dict[str, dict] = {}
    edges_map: dict[int, np.ndarray] = {}
    arrays_save: dict[str, np.ndarray] = {}
    for b in DEFAULT_BUDGETS:
        rec = built[b]
        design = rec["design"]
        if design is None:
            records[str(b)] = {
                "feasible": False,
                "own_pool_feasible": bool(rec["own_pool_feasible"]),
                "pool_fallback": bool(rec["pool_fallback"]),
            }
            continue
        arr = np.asarray(sorted(design.network.edges), dtype=np.int32).reshape(-1, 2)
        edges_map[b] = arr
        arrays_save[f"edges_b{b}"] = arr
        records[str(b)] = {
            "feasible": True,
            "own_pool_feasible": bool(rec["own_pool_feasible"]),
            "pool_fallback": bool(rec["pool_fallback"]),
            "length_km": float(design.length_km),
            "ring_km": float(design.ring_km),
            "ring_share": float(design.ring_km / design.length_km) if design.length_km else None,
            "out_of_reach_d5": out_of_reach_share(surf, arr, D5_RADIUS_M, hull_flat=hull_flat),
            "out_of_reach_d20": out_of_reach_share(surf, arr, D20_RADIUS_M, hull_flat=hull_flat),
        }
    meta = {"arm_method": arm_method, "arm_or_vid": arm_or_vid, "seed": seed, "records": records}
    arrays_save["meta_json"] = np.array(json.dumps(meta, ensure_ascii=False))
    dpath.parent.mkdir(parents=True, exist_ok=True)
    save_npz(dpath, compressed=True, **arrays_save)
    return meta, edges_map


def _serialize_unit_npz(path: Path, meta: dict, compact_arrays: dict) -> None:
    arrays = {"meta_json": np.array(json.dumps(meta, ensure_ascii=False))}
    for key, (rc, tm, md) in compact_arrays.items():
        # key is tuple strings/ints joined cleanly
        k_str = "__".join(str(x) for x in key)
        arrays[f"c__{k_str}__rc"] = rc
        arrays[f"c__{k_str}__tm"] = tm
        arrays[f"c__{k_str}__md"] = md
    path.parent.mkdir(parents=True, exist_ok=True)
    save_npz(path, compressed=True, **arrays)


def _load_unit_npz(path: Path, parse_key_fn) -> dict:
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(str(data["meta_json"].item()))
        compact = {}
        for k in data.files:
            if k.startswith("c__") and k.endswith("__rc"):
                core = k[3:-4]
                parsed = parse_key_fn(core)
                prefix = f"c__{core}"
                compact[parsed] = (data[f"{prefix}__rc"], data[f"{prefix}__tm"], data[f"{prefix}__md"])
        return {"meta": meta, "compact": compact}


def _parse_zone_key(core: str) -> tuple[int, str, str, int]:
    # b__zone__mod__k
    parts = core.split("__")
    return int(parts[0]), parts[1], parts[2], int(parts[3])


def _parse_rad_key(core: str) -> tuple[int, int, str, int]:
    # b__rad__mod__k
    parts = core.split("__")
    return int(parts[0]), int(parts[1]), parts[2], int(parts[3])


def _worker_stage_a_unit(job: dict) -> dict:
    """Evaluate one Stage A (variant or control, seed) unit across D5 & D20 (1024 trials)."""
    res_dir = _WORKER_CTX["results_dir"]
    arm_type = job["arm_type"]
    arm_id = job["arm_id"]
    seed = job["seed"]
    upath = _stage_unit_path(res_dir, "stage_a", arm_id, seed)
    if upath.is_file():
        return _load_unit_npz(upath, _parse_zone_key)

    surf = _WORKER_CTX["surface"]
    cfg = _WORKER_CTX["config"]
    ref = _WORKER_CTX["reference"]
    rover = cfg.settings["rover"]
    centres_d5 = _WORKER_CTX["centres"]["a_D5"]
    centres_d20 = _WORKER_CTX["centres"]["a_D20"]
    hmaps_d5 = _WORKER_CTX["hit_maps"][D5_RADIUS_M]
    hmaps_d20 = _WORKER_CTX["hit_maps"][D20_RADIUS_M]

    d_meta, edges_map = _load_or_build_designs(arm_type, arm_id, seed, job.get("variant"))
    rec_out = {}
    compact = {}
    for b in DEFAULT_BUDGETS:
        drec = d_meta["records"][str(b)]
        if not drec.get("feasible") or b not in edges_map:
            rec_out[str(b)] = dict(drec)
            continue
        net = Network(set(map(tuple, edges_map[b].tolist())), set(surf.nodes))
        ev5 = evaluate_network_suite(
            surf, net, ref, rover, centres_d5, {21: STAGE_A_K}, random_trials=0, include_own_site=False
        )
        ev20 = evaluate_network_suite(
            surf, net, ref, rover, centres_d20, {21: STAGE_A_K}, random_trials=0, include_own_site=False
        )
        roads = ev5["roads"]
        exp5 = {m: compute_exposure_metrics(roads, hmaps_d5[m])["exposure"] for m in MODELS}
        exp20 = {m: compute_exposure_metrics(roads, hmaps_d20[m])["exposure"] for m in MODELS}
        cells5 = {}
        for r in ev5["summary_rows"]:
            if r["damage"] == "shared_squares":
                cells5[f"{r['hazard_model']}_k{r['cuts']}"] = float(r["reachable_share"])
        cells20 = {}
        for r in ev20["summary_rows"]:
            if r["damage"] == "shared_squares":
                cells20[f"{r['hazard_model']}_k{r['cuts']}"] = float(r["reachable_share"])

        rec_out[str(b)] = {
            **drec,
            "intact_mean_trip_km": float(ev5["intact_mean_trip_km"]),
            "weighted_energy_kWh": float(ev5["metrics"]["weighted_energy_kWh"]),
            "exposure_d5": exp5,
            "exposure_d20": exp20,
            "cells_d5": cells5,
            "cells_d20": cells20,
        }
        for (mod, _, k), triple in ev5["compact_arrays"].items():
            compact[(b, "D5", mod, k)] = triple
        for (mod, _, k), triple in ev20["compact_arrays"].items():
            compact[(b, "D20", mod, k)] = triple

    meta = {"arm_type": arm_type, "arm_id": arm_id, "seed": seed, "budgets": rec_out}
    _serialize_unit_npz(upath, meta, compact)
    return {"meta": meta, "compact": compact}


def _worker_stage_b_unit(job: dict) -> dict:
    """Evaluate one Stage B confirmation (variant or control, seed) unit across D5 (3,10) & D20 (3,10,k_eq)."""
    res_dir = _WORKER_CTX["results_dir"]
    arm_type = job["arm_type"]
    arm_id = job["arm_id"]
    seed = job["seed"]
    upath = _stage_unit_path(res_dir, "stage_b", arm_id, seed)
    if upath.is_file():
        return _load_unit_npz(upath, _parse_zone_key)

    surf = _WORKER_CTX["surface"]
    cfg = _WORKER_CTX["config"]
    ref = _WORKER_CTX["reference"]
    rover = cfg.settings["rover"]
    d20_ks = list(job["d20_k_values"])
    centres_d5 = _WORKER_CTX["centres"]["b_D5"]
    centres_d20 = _WORKER_CTX["centres"]["b_D20"]
    hmaps_d5 = _WORKER_CTX["hit_maps"][D5_RADIUS_M]
    hmaps_d20 = _WORKER_CTX["hit_maps"][D20_RADIUS_M]

    d_meta, edges_map = _load_or_build_designs(arm_type, arm_id, seed, job.get("variant"))
    rec_out = {}
    compact = {}
    for b in DEFAULT_BUDGETS:
        drec = d_meta["records"][str(b)]
        if not drec.get("feasible") or b not in edges_map:
            rec_out[str(b)] = dict(drec)
            continue
        net = Network(set(map(tuple, edges_map[b].tolist())), set(surf.nodes))
        ev5 = evaluate_network_suite(
            surf, net, ref, rover, centres_d5, {21: STAGE_B_D5_K}, random_trials=0, include_own_site=False
        )
        ev20 = evaluate_network_suite(
            surf, net, ref, rover, centres_d20, {21: d20_ks}, random_trials=0, include_own_site=False
        )
        roads = ev5["roads"]
        exp5 = {m: compute_exposure_metrics(roads, hmaps_d5[m]) for m in MODELS}
        exp20 = {m: compute_exposure_metrics(roads, hmaps_d20[m]) for m in MODELS}
        summary_d5 = {
            f"{r['hazard_model']}_k{r['cuts']}": {
                "reachable_share": float(r["reachable_share"]),
                "all_connected_share": float(r["all_connected_share"]),
                "mean_detour_km": r.get("mean_detour_km"),
            }
            for r in ev5["summary_rows"] if r["damage"] == "shared_squares"
        }
        summary_d20 = {
            f"{r['hazard_model']}_k{r['cuts']}": {
                "reachable_share": float(r["reachable_share"]),
                "all_connected_share": float(r["all_connected_share"]),
                "mean_detour_km": r.get("mean_detour_km"),
            }
            for r in ev20["summary_rows"] if r["damage"] == "shared_squares"
        }
        rec_out[str(b)] = {
            **drec,
            "intact_mean_trip_km": float(ev5["intact_mean_trip_km"]),
            "weighted_energy_kWh": float(ev5["metrics"]["weighted_energy_kWh"]),
            "exposure_d5": exp5,
            "exposure_d20": exp20,
            "summary_d5": summary_d5,
            "summary_d20": summary_d20,
        }
        for (mod, _, k), triple in ev5["compact_arrays"].items():
            compact[(b, "D5", mod, k)] = triple
        for (mod, _, k), triple in ev20["compact_arrays"].items():
            compact[(b, "D20", mod, k)] = triple

    meta = {"arm_type": arm_type, "arm_id": arm_id, "seed": seed, "budgets": rec_out}
    _serialize_unit_npz(upath, meta, compact)
    return {"meta": meta, "compact": compact}


def _worker_stage_c_unit(job: dict) -> dict:
    """Evaluate one Stage C sensitivity unit across all radii for one network seed."""
    res_dir = _WORKER_CTX["results_dir"]
    arm_type = job["arm_type"]
    arm_id = job["arm_id"]
    seed = job["seed"]
    radii = [int(r) for r in job["radii_m"]]
    upath = _stage_unit_path(res_dir, "stage_c", arm_id, seed)
    if upath.is_file():
        return _load_unit_npz(upath, _parse_rad_key)

    surf = _WORKER_CTX["surface"]
    cfg = _WORKER_CTX["config"]
    ref = _WORKER_CTX["reference"]
    hull_flat = _WORKER_CTX["hull_flat"]
    rover = cfg.settings["rover"]

    d_meta, edges_map = _load_or_build_designs(arm_type, arm_id, seed, job.get("variant"))
    rec_out = {}
    compact = {}
    for b in DEFAULT_BUDGETS:
        if b not in edges_map or not d_meta["records"][str(b)].get("feasible"):
            rec_out[str(b)] = {"feasible": False}
            continue
        arr = edges_map[b]
        net = Network(set(map(tuple, arr.tolist())), set(surf.nodes))
        roads = RoadGraph(surf, net)
        by_rad = {}
        for r_m in radii:
            centres_r = _WORKER_CTX["centres"][f"c_r{r_m}"]
            ev_r = evaluate_network_suite(
                surf, net, ref, rover, centres_r, {21: STAGE_C_K}, random_trials=0, include_own_site=False
            )
            hmap_r = _WORKER_CTX["hit_maps"][float(r_m)]
            exp_r = {m: compute_exposure_metrics(roads, hmap_r[m]) for m in MODELS}
            oor = out_of_reach_share(surf, arr, float(r_m), hull_flat=hull_flat)
            by_rad[str(r_m)] = {"out_of_reach_share": oor, "exposure": exp_r}
            for (mod, _, k), triple in ev_r["compact_arrays"].items():
                compact[(b, int(r_m), mod, k)] = triple
        rec_out[str(b)] = {"feasible": True, "by_radius": by_rad}

    meta = {"arm_type": arm_type, "arm_id": arm_id, "seed": seed, "budgets": rec_out}
    _serialize_unit_npz(upath, meta, compact)
    return {"meta": meta, "compact": compact}


def _run_pool_with_eta(pool, worker_fn, jobs: list, label: str, log_path: Path) -> list:
    if not jobs:
        return []
    t0 = perf_counter()
    results = []
    if pool is None:
        it = (worker_fn(j) for j in jobs)
    else:
        it = pool.map(worker_fn, jobs)
    step_report = max(1, len(jobs) // 10)
    for idx, res in enumerate(it, 1):
        results.append(res)
        if idx == 1 or idx % step_report == 0 or idx == len(jobs):
            el = perf_counter() - t0
            eta = (el / idx) * (len(jobs) - idx)
            _log(log_path, f"[{label}] {idx}/{len(jobs)} elapsed={el:.1f}s ETA={eta:.1f}s")
    return results


def _aggregate_stage_a(a_units: list[dict], variants: list[PGVariant]) -> tuple[list[dict], dict]:
    by_arm_seed: dict[str, list[dict]] = defaultdict(list)
    for u in a_units:
        by_arm_seed[u["meta"]["arm_id"]].append(u)

    ag_u = by_arm_seed["AG"][0]
    ag_trips = {b: ag_u["meta"]["budgets"][str(b)]["intact_mean_trip_km"] for b in DEFAULT_BUDGETS}
    ag_c5 = {b: ag_u["meta"]["budgets"][str(b)]["cells_d5"] for b in DEFAULT_BUDGETS}
    ag_c20 = {b: ag_u["meta"]["budgets"][str(b)]["cells_d20"] for b in DEFAULT_BUDGETS}

    v_map = {v.variant_id: v for v in variants}
    rows: list[dict] = []

    ordered_ids = [v.variant_id for v in variants] + list(CONTROLS)
    for aid in ordered_ids:
        units = by_arm_seed.get(aid, [])
        if not units:
            continue
        is_pg = aid in v_map
        var = v_map.get(aid)
        own_ok_all = True
        trips_b = defaultdict(list)
        max_oor_20 = 0.0
        oor_5_vals = []
        oor_20_vals = []
        exp5_vals = []
        exp20_vals = []
        d5_diffs = []
        d20_diffs = []

        for u in units:
            for b in DEFAULT_BUDGETS:
                b_rec = u["meta"]["budgets"].get(str(b), {})
                if not b_rec.get("feasible", False) or not b_rec.get("own_pool_feasible", False):
                    own_ok_all = False
                    continue
                trips_b[b].append(float(b_rec["intact_mean_trip_km"]))
                oor5 = float(b_rec["out_of_reach_d5"]) * 100.0
                oor20 = float(b_rec["out_of_reach_d20"]) * 100.0
                oor_5_vals.append(oor5)
                oor_20_vals.append(oor20)
                max_oor_20 = max(max_oor_20, oor20)
                exp5_vals.append(float(np.mean(list(b_rec["exposure_d5"].values()))))
                exp20_vals.append(float(np.mean(list(b_rec["exposure_d20"].values()))))

        for b in DEFAULT_BUDGETS:
            for mod in MODELS:
                for k in STAGE_A_K:
                    ck = f"{mod}_k{k}"
                    vals5 = [
                        float(u["meta"]["budgets"][str(b)]["cells_d5"][ck])
                        for u in units
                        if str(b) in u["meta"]["budgets"] and u["meta"]["budgets"][str(b)].get("feasible")
                    ]
                    vals20 = [
                        float(u["meta"]["budgets"][str(b)]["cells_d20"][ck])
                        for u in units
                        if str(b) in u["meta"]["budgets"] and u["meta"]["budgets"][str(b)].get("feasible")
                    ]
                    if vals5:
                        d5_diffs.append(100.0 * (float(np.mean(vals5)) - float(ag_c5[b][ck])))
                    if vals20:
                        d20_diffs.append(100.0 * (float(np.mean(vals20)) - float(ag_c20[b][ck])))

        mean_trips = {b: (float(np.mean(trips_b[b])) if len(trips_b[b]) == len(units) else math.inf) for b in DEFAULT_BUDGETS}
        trip_ok = all(mean_trips[b] <= TRIP_LIMIT_RATIO * float(ag_trips[b]) + 1e-9 for b in DEFAULT_BUDGETS)
        oor20_ok = max_oor_20 <= OUT_OF_REACH_MAX_PCT + 1e-9
        admissible = bool(own_ok_all and trip_ok and oor20_ok)
        score5 = float(np.mean(d5_diffs)) if len(d5_diffs) == 12 else -math.inf
        score20 = float(np.mean(d20_diffs)) if len(d20_diffs) == 12 else -math.inf
        min_score = min(score5, score20)
        mean_trip_all = float(np.mean(list(mean_trips.values()))) if all(math.isfinite(v) for v in mean_trips.values()) else math.inf

        rows.append({
            "arm_type": "PG" if is_pg else aid,
            "variant_id": aid,
            "steps": var.steps if var else "",
            "spawn_hull_margin_m": var.spawn_hull_margin_m if var else "",
            "territory_falloff_m": var.territory_falloff_m if var else "",
            "food_range_m": var.food_range_m if var else "",
            "exploration_noise_rad": var.exploration_noise_rad if var else "",
            "p_pool": var.p_pool if var else "",
            "r_pool": var.r_pool if var else "",
            "score5_pp": score5,
            "score20_pp": score20,
            "min_score_pp": min_score,
            "admissible": admissible,
            "own_pool_all_feasible": own_ok_all,
            "trip_within_1_10_ag": trip_ok,
            "out_of_reach_d20_all_le_1pct": oor20_ok,
            "max_out_of_reach_d20_pct": max_oor_20,
            "mean_out_of_reach_d5_pct": float(np.mean(oor_5_vals)) if oor_5_vals else math.nan,
            "mean_out_of_reach_d20_pct": float(np.mean(oor_20_vals)) if oor_20_vals else math.nan,
            "mean_trip_km": mean_trip_all,
            "mean_trip_500_km": mean_trips[500],
            "mean_trip_550_km": mean_trips[550],
            "mean_exposure_d5": float(np.mean(exp5_vals)) if exp5_vals else math.nan,
            "mean_exposure_d20": float(np.mean(exp20_vals)) if exp20_vals else math.nan,
        })

    sel = select_v4_variants(rows)
    return rows, sel


def _aggregate_stage_b(
    b_units: list[dict],
    selection_info: dict,
    k_eq_vals: tuple[int, int],
    draws: int,
    results_dir: Path,
    pool,
) -> tuple[list[dict], dict, list[dict], list[dict]]:
    role_to_vid = selection_info["role_to_variant"]
    by_id: dict[str, list[dict]] = defaultdict(list)
    compact_by_key: dict[tuple[str, int, str, str, int], list] = defaultdict(list)

    fp_parts = []
    for u in b_units:
        aid = str(u["meta"]["arm_id"])
        by_id[aid].append(u)
        fp_parts.append(f"{aid}:{u['meta']['seed']}")
        for (b, zone, mod, k), triple in u["compact"].items():
            compact_by_key[(aid, int(b), zone, mod, int(k))].append(triple)
    fp = hashlib.sha256(",".join(sorted(fp_parts)).encode()).hexdigest()

    test_rows, test_summary = evaluate_stage_b_hypotheses(
        compact_by_key,
        role_to_vid,
        k_eq_vals,
        draws=draws,
        seed=V4_BOOTSTRAP_SEED,
        include_descriptive=True,
        bootstrap_cache_path=results_dir / "cache" / "bootstrap_stage_b.json",
        input_fingerprint=fp,
        pool=pool,
    )

    arm_sequence = [
        ("PG_sel", role_to_vid["PG_sel"]),
        ("PG_bal", role_to_vid["PG_bal"]),
        ("PG_v3", role_to_vid["PG_v3"]),
        ("PG_default", role_to_vid["PG_default"]),
        ("AG", "AG"),
        ("AD", "AD"),
        ("MG", "MG"),
        ("TO", "TO"),
    ]

    # Reference AG trip and energy per budget
    ag_unit = by_id["AG"][0]
    ag_ref = {
        b: (
            float(ag_unit["meta"]["budgets"][str(b)]["intact_mean_trip_km"]),
            float(ag_unit["meta"]["budgets"][str(b)]["weighted_energy_kWh"]),
        )
        for b in DEFAULT_BUDGETS
    }

    cost_rows: list[dict] = []
    for b in DEFAULT_BUDGETS:
        ag_t, ag_e = ag_ref[b]
        for arm_role, vid in arm_sequence:
            units = by_id.get(vid, [])
            if not units:
                continue
            brecs = [u["meta"]["budgets"][str(b)] for u in units if u["meta"]["budgets"].get(str(b), {}).get("feasible")]
            if not brecs:
                continue
            trip = float(np.mean([float(r["intact_mean_trip_km"]) for r in brecs]))
            eng = float(np.mean([float(r["weighted_energy_kWh"]) for r in brecs]))

            def _avg_detour(zone_key: str, ck: str) -> float | None:
                vals = [
                    float(r[zone_key][ck]["mean_detour_km"])
                    for r in brecs
                    if r.get(zone_key, {}).get(ck, {}).get("mean_detour_km") is not None
                ]
                return float(np.mean(vals)) if vals else None

            det5_k3 = [x for m in MODELS if (x := _avg_detour("summary_d5", f"{m}_k3")) is not None]
            det5_k10 = [x for m in MODELS if (x := _avg_detour("summary_d5", f"{m}_k10")) is not None]
            det20_k3 = [x for m in MODELS if (x := _avg_detour("summary_d20", f"{m}_k3")) is not None]
            det20_k10 = [x for m in MODELS if (x := _avg_detour("summary_d20", f"{m}_k10")) is not None]

            cost_rows.append({
                "budget_km": b,
                "arm": arm_role,
                "variant_id": vid,
                "n_seeds": len(brecs),
                "mean_tl_km": float(np.mean([float(r["length_km"]) for r in brecs])),
                "ring_share_pct": 100.0 * float(np.mean([float(r["ring_share"]) for r in brecs if r.get("ring_share") is not None])),
                "intact_mean_trip_km": trip,
                "trip_diff_vs_ag_pct": 100.0 * (trip - ag_t) / ag_t if ag_t else 0.0,
                "weighted_energy_kWh": eng,
                "energy_diff_vs_ag_pct": 100.0 * (eng - ag_e) / ag_e if ag_e else 0.0,
                "out_of_reach_d5_pct": 100.0 * float(np.mean([float(r["out_of_reach_d5"]) for r in brecs])),
                "out_of_reach_d20_pct": 100.0 * float(np.mean([float(r["out_of_reach_d20"]) for r in brecs])),
                "mean_detour_d5_k3_km": float(np.mean(det5_k3)) if det5_k3 else None,
                "mean_detour_d5_k10_km": float(np.mean(det5_k10)) if det5_k10 else None,
                "mean_detour_d20_k3_km": float(np.mean(det20_k3)) if det20_k3 else None,
                "mean_detour_d20_k10_km": float(np.mean(det20_k10)) if det20_k10 else None,
            })

    # exposure_v4.csv
    exp_mech_rows: list[dict] = []
    zone_ks = [("D5", (3, 10), "exposure_d5", "summary_d5", "out_of_reach_d5"),
               ("D20", sorted({3, 10, k_eq_vals[0], k_eq_vals[1]}), "exposure_d20", "summary_d20", "out_of_reach_d20")]
    for b in DEFAULT_BUDGETS:
        for arm_role, vid in arm_sequence:
            units = by_id.get(vid, [])
            brecs = [u["meta"]["budgets"][str(b)] for u in units if u["meta"]["budgets"].get(str(b), {}).get("feasible")]
            if not brecs:
                continue
            for zone, ks, exp_k, sum_k, oor_k in zone_ks:
                oor_pct = 100.0 * float(np.mean([float(r[oor_k]) for r in brecs]))
                for mod in MODELS:
                    exp_val = float(np.mean([float(r[exp_k][mod]["exposure"]) for r in brecs]))
                    exp_pkm = float(np.mean([float(r[exp_k][mod]["exposure_per_km"]) for r in brecs]))
                    exp_1k = float(np.mean([float(r[exp_k][mod]["exposure_norm_1000"]) for r in brecs]))
                    for k in ks:
                        ck = f"{mod}_k{k}"
                        cells = [r[sum_k][ck] for r in brecs if ck in r.get(sum_k, {})]
                        if not cells:
                            continue
                        det_vals = [float(c["mean_detour_km"]) for c in cells if c.get("mean_detour_km") is not None]
                        exp_mech_rows.append({
                            "arm": arm_role,
                            "variant_id": vid,
                            "zone": zone,
                            "model": mod,
                            "k": int(k),
                            "budget_km": int(b),
                            "exposure": exp_val,
                            "exposure_per_km": exp_pkm,
                            "exposure_norm_1000": exp_1k,
                            "out_of_reach_pct": oor_pct,
                            "reachable_share": float(np.mean([float(c["reachable_share"]) for c in cells])),
                            "all_connected_share": float(np.mean([float(c["all_connected_share"]) for c in cells])),
                            "mean_detour_km": float(np.mean(det_vals)) if det_vals else None,
                        })

    return test_rows, test_summary, cost_rows, exp_mech_rows


def _aggregate_stage_c(
    c_units: list[dict],
    selection_info: dict,
    radii_m: list[int],
    draws: int,
    results_dir: Path,
    pool,
) -> list[dict]:
    role_to_vid = selection_info["role_to_variant"]
    by_id: dict[str, list[dict]] = defaultdict(list)
    compact_by_key: dict[tuple[str, int, int, str, int], list] = defaultdict(list)
    fp_parts = []
    for u in c_units:
        aid = str(u["meta"]["arm_id"])
        by_id[aid].append(u)
        fp_parts.append(f"{aid}:{u['meta']['seed']}")
        for (b, rad, mod, k), triple in u["compact"].items():
            compact_by_key[(aid, int(b), int(rad), mod, int(k))].append(triple)
    fp = hashlib.sha256(",".join(sorted(fp_parts)).encode()).hexdigest()

    boot_cache_path = results_dir / "cache" / "bootstrap_stage_c.json"
    sig = hashlib.sha256(
        json.dumps({"fp": fp, "radii": radii_m, "draws": draws}, sort_keys=True).encode()
    ).hexdigest()
    cached_stats: dict | None = None
    if boot_cache_path.is_file():
        try:
            obj = json.loads(boot_cache_path.read_text(encoding="utf-8"))
            if obj.get("signature") == sig:
                cached_stats = obj["stats"]
        except (OSError, json.JSONDecodeError, KeyError):
            pass

    if cached_stats is None:
        unique_ids = list(dict.fromkeys(list(role_to_vid.values()) + ["AD", "MG", "TO"]))
        jobs = []
        idx_j = 0
        for aid in unique_ids:
            for rad in radii_m:
                for b in DEFAULT_BUDGETS:
                    for mod in MODELS:
                        for k in STAGE_C_K:
                            pg_items = compact_by_key.get((aid, int(b), int(rad), mod, int(k)))
                            ag_items = compact_by_key.get(("AG", int(b), int(rad), mod, int(k)))
                            if not pg_items or not ag_items:
                                continue
                            pg_rc = np.stack([np.asarray(x[0], dtype=np.uint8) for x in pg_items], axis=0)
                            ag_rc = np.stack([np.asarray(x[0], dtype=np.uint8) for x in ag_items], axis=0)
                            c_seed = V4_BOOTSTRAP_SEED + 50000 + idx_j * 13
                            idx_j += 1
                            jobs.append(((aid, int(b), int(rad), mod, int(k)), pg_rc, ag_rc, 15, draws, c_seed, 250))
        res_map = run_paired_bootstrap_batch(jobs, pool=pool)
        cached_stats = {f"{k[0]}|{k[1]}|{k[2]}|{k[3]}|{k[4]}": v for k, v in res_map.items()}
        write_json_lf(boot_cache_path, {"signature": sig, "stats": cached_stats})

    arm_sequence = [
        ("PG_sel", role_to_vid["PG_sel"]),
        ("PG_bal", role_to_vid["PG_bal"]),
        ("PG_v3", role_to_vid["PG_v3"]),
        ("PG_default", role_to_vid["PG_default"]),
        ("AD", "AD"),
        ("MG", "MG"),
        ("TO", "TO"),
    ]
    rows: list[dict] = []
    for arm_role, vid in arm_sequence:
        units = by_id.get(vid, [])
        if not units:
            continue
        for rad in radii_m:
            for b in DEFAULT_BUDGETS:
                oor_vals = [
                    100.0 * float(u["meta"]["budgets"][str(b)]["by_radius"][str(rad)]["out_of_reach_share"])
                    for u in units
                    if u["meta"]["budgets"].get(str(b), {}).get("feasible")
                ]
                oor_pct = float(np.mean(oor_vals)) if oor_vals else None
                for mod in MODELS:
                    exp_vals = [
                        float(u["meta"]["budgets"][str(b)]["by_radius"][str(rad)]["exposure"][mod]["exposure"])
                        for u in units
                        if u["meta"]["budgets"].get(str(b), {}).get("feasible")
                    ]
                    exp_km = float(np.mean(exp_vals)) if exp_vals else None
                    for k in STAGE_C_K:
                        sk = f"{vid}|{b}|{rad}|{mod}|{k}"
                        st = cached_stats.get(sk)
                        if st is None:
                            continue
                        rows.append({
                            "arm": arm_role,
                            "variant_id": vid,
                            "control": "AG",
                            "radius_m": int(rad),
                            "hazard_model": mod,
                            "cuts": int(k),
                            "budget_km": int(b),
                            "arm_mean": float(st["pg_mean"]),
                            "ag_mean": float(st["ref_mean"]),
                            "difference_pp": float(st["difference_pp"]),
                            "lower_95_pp": float(st["lower_95_pp"]),
                            "upper_95_pp": float(st["upper_95_pp"]),
                            "ci_95": f"[{st['lower_95_pp']:+.2f}, {st['upper_95_pp']:+.2f}]",
                            "p_value": float(st["p_value"]),
                            "out_of_reach_pct": oor_pct,
                            "exposure": exp_km,
                        })
    return rows


def run_v4(
    config_path: Path,
    stage: str = "all",
    profile: str = "full",
    workers: int | None = None,
    smoke: bool = False,
    check_only: bool = False,
    report_only: bool = False,
    fresh: bool = False,
) -> int:
    repo_root = _REPO_ROOT
    proto_info = verify_v4_protocol_lock(repo_root, smoke=smoke)
    if check_only:
        print(
            f"v4 protocol check OK: {proto_info['protocol_path']} "
            f"sha256={proto_info['protocol_sha256']} commit={proto_info['git_commit']} tag={proto_info['git_tag']}",
            flush=True,
        )
        return 0

    if report_only and fresh:
        raise ValueError("--report-only cannot be combined with --fresh")

    results_dir = repo_root / ("results/v4_smoke" if smoke else "results/v4")
    paper_dir = (results_dir / "paper") if smoke else (repo_root / "paper")
    if fresh:
        shutil.rmtree(results_dir / "cache", ignore_errors=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    log_path = results_dir / "run_v4.log"

    cfg = Config(config_path)
    prep = Prepared(cfg)
    surf = Surface(prep)
    hull_m = station_hull_distance(surf, surf.allowed)
    assert_radius5_matches_v3(surf, hull_m=hull_m)

    proto = proto_info["protocol"]
    k_eq_vals = (int(proto["zones"]["k_eq"]["3"]), int(proto["zones"]["k_eq"]["10"]))
    d20_k_values = list(proto["zones"]["d20_k_values"])
    c_radii = list(SMOKE_STAGE_C_RADII_M if smoke else STAGE_C_RADII_M)
    draws = int(proto["smoke"]["bootstrap_draws"] if smoke else PROFILES[profile]["bootstrap_draws"])
    a_seeds = list(SMOKE_A_SEEDS if smoke else STAGE_A_SEEDS)
    b_seeds = list(SMOKE_B_SEEDS if smoke else PROFILES[profile]["stage_b_seeds"])
    a_variants = stage_a_variants(smoke=smoke)

    provenance = {
        "profile": "smoke" if smoke else profile,
        "git_commit": proto_info["git_commit"],
        "protocol_sha256": proto_info["protocol_sha256"],
    }

    run_stages = {"report"} if (report_only or stage == "report") else ({"A", "B", "C", "report"} if stage == "all" else {stage})
    n_workers = workers if workers is not None else max(1, (os.cpu_count() or 2) - 1)
    centre_files = _ensure_centres_bundle(surf, hull_m, results_dir, proto, profile, smoke=smoke)

    _log(log_path, f"=== paper_v4 start profile={provenance['profile']} stage={stage} report_only={report_only} smoke={smoke} workers={n_workers} sha={provenance['protocol_sha256'][:12]} ===")
    t_total = perf_counter()

    _warmup_numba(surf, cfg)
    _init_worker(str(config_path), str(results_dir), centre_files, c_radii)

    pool = (
        ProcessPoolExecutor(
            max_workers=n_workers,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=_init_worker,
            initargs=(str(config_path), str(results_dir), centre_files, c_radii),
        )
        if n_workers > 1
        else None
    )

    try:
        # STAGE A (or reload in B/C/report)
        exp_rows: list[dict] = []
        selection_info: dict = {}

        if "A" in run_stages:
            t_a = perf_counter()
            # Pre-grow unique (growth_key, seed) skeletons in parallel before Stage A evaluation
            seen_g: dict[tuple, dict] = {}
            for v in a_variants:
                gk = v.growth_key()
                if gk not in seen_g:
                    seen_g[gk] = asdict(v)
            skel_jobs = [(vd, s) for vd in seen_g.values() for s in a_seeds]
            _run_pool_with_eta(pool, _worker_skeleton_task, skel_jobs, "Stage A skeletons", log_path)

            a_jobs = [
                {"arm_type": m, "arm_id": m, "seed": ""} for m in CONTROLS
            ] + [
                {"arm_type": "PG", "arm_id": v.variant_id, "seed": s, "variant": asdict(v)}
                for v in a_variants
                for s in a_seeds
            ]
            a_units = _run_pool_with_eta(pool, _worker_stage_a_unit, a_jobs, "Stage A eval", log_path)
            exp_rows, selection_info = _aggregate_stage_a(a_units, a_variants)
            write_csv_rows(
                results_dir / "exploration_v4.csv",
                [
                    "arm_type", "variant_id", "steps", "spawn_hull_margin_m", "territory_falloff_m",
                    "food_range_m", "exploration_noise_rad", "p_pool", "r_pool",
                    "score5_pp", "score20_pp", "min_score_pp", "admissible",
                    "own_pool_all_feasible", "trip_within_1_10_ag", "out_of_reach_d20_all_le_1pct",
                    "max_out_of_reach_d20_pct", "mean_out_of_reach_d5_pct", "mean_out_of_reach_d20_pct",
                    "mean_trip_km", "mean_trip_500_km", "mean_trip_550_km",
                    "mean_exposure_d5", "mean_exposure_d20",
                ],
                exp_rows,
                provenance,
            )
            write_json_lf(results_dir / "selection_v4.json", {**provenance, **selection_info})
            _log(
                log_path,
                f"[Stage A] complete in {perf_counter() - t_a:.1f}s: "
                f"PG_sel={selection_info['role_to_variant']['PG_sel']} PG_bal={selection_info['role_to_variant']['PG_bal']} "
                f"admissible={selection_info['admissible_count']}/{selection_info['total_pg_variants']}",
            )
        else:
            # Reload Stage A units from cache cleanly
            a_units = []
            for m in CONTROLS:
                up = _stage_unit_path(results_dir, "stage_a", m, "")
                if up.is_file():
                    a_units.append(_load_unit_npz(up, _parse_zone_key))
            for v in a_variants:
                for s in a_seeds:
                    up = _stage_unit_path(results_dir, "stage_a", v.variant_id, s)
                    if up.is_file():
                        a_units.append(_load_unit_npz(up, _parse_zone_key))
            sel_path = results_dir / "selection_v4.json"
            if report_only or "report" in run_stages:
                if len(a_units) < len(CONTROLS) + len(a_variants) * len(a_seeds):
                    raise RuntimeError("Missing cached Stage A units for --report-only")
                exp_rows, selection_info = _aggregate_stage_a(a_units, a_variants)
                write_csv_rows(
                    results_dir / "exploration_v4.csv",
                    [
                        "arm_type", "variant_id", "steps", "spawn_hull_margin_m", "territory_falloff_m",
                        "food_range_m", "exploration_noise_rad", "p_pool", "r_pool",
                        "score5_pp", "score20_pp", "min_score_pp", "admissible",
                        "own_pool_all_feasible", "trip_within_1_10_ag", "out_of_reach_d20_all_le_1pct",
                        "max_out_of_reach_d20_pct", "mean_out_of_reach_d5_pct", "mean_out_of_reach_d20_pct",
                        "mean_trip_km", "mean_trip_500_km", "mean_trip_550_km",
                        "mean_exposure_d5", "mean_exposure_d20",
                    ],
                    exp_rows,
                    provenance,
                )
                write_json_lf(results_dir / "selection_v4.json", {**provenance, **selection_info})
            elif sel_path.is_file():
                selection_info = json.loads(sel_path.read_text(encoding="utf-8"))
            else:
                raise RuntimeError(f"Missing {sel_path}; run Stage A first.")

        # Build PG variant lookup for Stage B / C (with deduplication across role aliases)
        var_lookup = {v.variant_id: v for v in stage_a_variants(smoke=False)}
        unique_vids = list(selection_info["unique_variant_ids"])

        # STAGE B
        b_units: list[dict] = []
        test_rows: list[dict] = []
        test_summary: dict = {}
        cost_rows: list[dict] = []
        exp_mech_rows: list[dict] = []

        if "B" in run_stages:
            t_b = perf_counter()
            b_skel_jobs = [(asdict(var_lookup[vid]), s) for vid in unique_vids for s in b_seeds]
            _run_pool_with_eta(pool, _worker_skeleton_task, b_skel_jobs, "Stage B skeletons", log_path)

            b_jobs = [
                {"arm_type": m, "arm_id": m, "seed": "", "d20_k_values": d20_k_values}
                for m in CONTROLS
            ] + [
                {"arm_type": "PG", "arm_id": vid, "seed": s, "variant": asdict(var_lookup[vid]), "d20_k_values": d20_k_values}
                for vid in unique_vids
                for s in b_seeds
            ]
            b_units = _run_pool_with_eta(pool, _worker_stage_b_unit, b_jobs, "Stage B eval", log_path)
            test_rows, test_summary, cost_rows, exp_mech_rows = _aggregate_stage_b(
                b_units, selection_info, k_eq_vals, draws=draws, results_dir=results_dir, pool=pool
            )
            _write_stage_b_outputs(results_dir, provenance, test_rows, test_summary, cost_rows, exp_mech_rows)
            _log(
                log_path,
                f"[Stage B] complete in {perf_counter() - t_b:.1f}s: "
                f"F1={test_summary['F1']['sig_pos']}+/{test_summary['F1']['sig_neg']}- "
                f"F2={test_summary['F2_verdict']} F3={test_summary['F3']['sig_pos']}+/{test_summary['F3']['sig_neg']}-",
            )
        elif "report" in run_stages or "C" in run_stages:
            for m in CONTROLS:
                up = _stage_unit_path(results_dir, "stage_b", m, "")
                if up.is_file():
                    b_units.append(_load_unit_npz(up, _parse_zone_key))
            for vid in unique_vids:
                for s in b_seeds:
                    up = _stage_unit_path(results_dir, "stage_b", vid, s)
                    if up.is_file():
                        b_units.append(_load_unit_npz(up, _parse_zone_key))
            if "report" in run_stages:
                expected_b = len(CONTROLS) + len(unique_vids) * len(b_seeds)
                if len(b_units) < expected_b:
                    raise RuntimeError(f"Missing cached Stage B units ({len(b_units)}/{expected_b}); run Stage B first.")
                test_rows, test_summary, cost_rows, exp_mech_rows = _aggregate_stage_b(
                    b_units, selection_info, k_eq_vals, draws=draws, results_dir=results_dir, pool=pool
                )
                _write_stage_b_outputs(results_dir, provenance, test_rows, test_summary, cost_rows, exp_mech_rows)

        # STAGE C
        c_units: list[dict] = []
        sweep_rows: list[dict] = []
        if "C" in run_stages:
            t_c = perf_counter()
            c_jobs = [
                {"arm_type": m, "arm_id": m, "seed": "", "radii_m": c_radii}
                for m in CONTROLS
            ] + [
                {"arm_type": "PG", "arm_id": vid, "seed": s, "variant": asdict(var_lookup[vid]), "radii_m": c_radii}
                for vid in unique_vids
                for s in b_seeds
            ]
            c_units = _run_pool_with_eta(pool, _worker_stage_c_unit, c_jobs, "Stage C sweep", log_path)
            sweep_rows = _aggregate_stage_c(c_units, selection_info, c_radii, draws=draws, results_dir=results_dir, pool=pool)
            _write_stage_c_outputs(results_dir, provenance, sweep_rows)
            _log(log_path, f"[Stage C] complete in {perf_counter() - t_c:.1f}s ({len(sweep_rows)} rows)")
        elif "report" in run_stages:
            for m in CONTROLS:
                up = _stage_unit_path(results_dir, "stage_c", m, "")
                if up.is_file():
                    c_units.append(_load_unit_npz(up, _parse_rad_key))
            for vid in unique_vids:
                for s in b_seeds:
                    up = _stage_unit_path(results_dir, "stage_c", vid, s)
                    if up.is_file():
                        c_units.append(_load_unit_npz(up, _parse_rad_key))
            expected_c = len(CONTROLS) + len(unique_vids) * len(b_seeds)
            if len(c_units) < expected_c:
                raise RuntimeError(f"Missing cached Stage C units ({len(c_units)}/{expected_c}); run Stage C first.")
            sweep_rows = _aggregate_stage_c(c_units, selection_info, c_radii, draws=draws, results_dir=results_dir, pool=pool)
            _write_stage_c_outputs(results_dir, provenance, sweep_rows)

        # STAGE REPORT
        if "report" in run_stages:
            t_r = perf_counter()
            generate_v4_reports(
                results_dir=results_dir,
                paper_dir=paper_dir,
                protocol_info=proto_info,
                profile_name=provenance["profile"],
                selection_info=selection_info,
                test_rows=test_rows,
                test_summary=test_summary,
                cost_rows=cost_rows,
                exp_mech_rows=exp_mech_rows,
                sweep_rows=sweep_rows,
                exp_rows=exp_rows,
                repo_root=repo_root,
            )
            _log(log_path, f"[Report] complete in {perf_counter() - t_r:.1f}s ({paper_dir})")

        _log(log_path, f"=== paper_v4 DONE total_s={perf_counter() - t_total:.1f}s ===")
        return 0
    finally:
        if pool is not None:
            pool.shutdown(wait=True)


def _write_stage_b_outputs(
    results_dir: Path,
    provenance: dict,
    test_rows: list[dict],
    test_summary: dict,
    cost_rows: list[dict],
    exp_mech_rows: list[dict],
) -> None:
    tests_path = results_dir / "confirm_v4_tests.csv"
    write_csv_rows(
        tests_path,
        [
            "family", "arm", "variant_id", "control", "zone", "model", "k", "budget_km",
            "pg_mean", "control_mean", "difference_pp", "lower_95_pp", "upper_95_pp",
            "lower_90_pp", "upper_90_pp", "ci_95", "p_value", "p_holm",
            "significant_05", "non_inferior", "rel_loss_reduction", "trials", "pg_seeds",
        ],
        test_rows,
        provenance,
    )
    assert_test_summary_matches_csv(tests_path, test_summary)
    write_json_lf(results_dir / "confirm_v4_summary.json", {**provenance, **test_summary})
    write_csv_rows(
        results_dir / "costs_v4.csv",
        [
            "budget_km", "arm", "variant_id", "n_seeds", "mean_tl_km", "ring_share_pct",
            "intact_mean_trip_km", "trip_diff_vs_ag_pct", "weighted_energy_kWh", "energy_diff_vs_ag_pct",
            "out_of_reach_d5_pct", "out_of_reach_d20_pct",
            "mean_detour_d5_k3_km", "mean_detour_d5_k10_km", "mean_detour_d20_k3_km", "mean_detour_d20_k10_km",
        ],
        cost_rows,
        provenance,
    )
    write_csv_rows(
        results_dir / "exposure_v4.csv",
        [
            "arm", "variant_id", "zone", "model", "k", "budget_km",
            "exposure", "exposure_per_km", "exposure_norm_1000",
            "out_of_reach_pct", "reachable_share", "all_connected_share", "mean_detour_km",
        ],
        exp_mech_rows,
        provenance,
    )


def _write_stage_c_outputs(results_dir: Path, provenance: dict, sweep_rows: list[dict]) -> None:
    write_csv_rows(
        results_dir / "domain_sweep_v4.csv",
        [
            "arm", "variant_id", "control", "radius_m", "hazard_model", "cuts", "budget_km",
            "arm_mean", "ag_mean", "difference_pp", "lower_95_pp", "upper_95_pp", "ci_95",
            "p_value", "out_of_reach_pct", "exposure",
        ],
        sweep_rows,
        provenance,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run or verify paper_v4 overnight hazard-domain sensitivity pipeline.")
    parser.add_argument("--config", default="config.yml")
    parser.add_argument("--stage", choices=["A", "B", "C", "report", "all"], default="all")
    parser.add_argument("--profile", choices=["full", "fast"], default="full")
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--fresh", action="store_true")
    args = parser.parse_args(argv)
    return run_v4(
        config_path=Path(args.config),
        stage=args.stage,
        profile=args.profile,
        workers=args.workers,
        smoke=args.smoke,
        check_only=args.check_only,
        report_only=args.report_only,
        fresh=args.fresh,
    )


if __name__ == "__main__":
    multiprocessing.freeze_support()
    raise SystemExit(main())
