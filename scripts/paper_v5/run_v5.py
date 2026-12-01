"""Single-command resumable pipeline for paper_v5 (S -> TA -> TB -> S_TR -> report)."""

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
import traceback

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np

from lunar.network import Network, Surface, astar, baseline_edges, reference_paths, save_npz, station_hull_distance
from lunar.resilience import RoadGraph
from lunar.surface import Config, Prepared

from scripts.paper_v3.hazards import evaluate_network_suite, sample_centres
from scripts.paper_v3.networks import ad_pool_and_guide, build_design_with_pool_rule, simulate_pg_skeleton
from scripts.paper_v3.protocol import CONSTRUCTION_RULES, DEFAULT_BUDGETS, PGVariant, TRIP_LIMIT_RATIO, build_a1_grid, default_pg_variant
from scripts.paper_v4.helpers import (
    centre_pool_and_probs_radius,
    compute_exposure_metrics,
    hazard_hit_map_radius,
    out_of_reach_share,
    read_csv_typed,
    write_csv_rows,
    write_json_lf,
)
from scripts.paper_v4.protocol_v4 import (
    AD_V4_PARAMS,
    D5_RADIUS_M,
    D20_RADIUS_M,
    MODELS,
    OUT_OF_REACH_MAX_PCT,
    SQUARE_SIDE_CELLS,
    STAGE_A_D5_AREA_SEEDS,
    STAGE_A_D20_AREA_SEEDS,
    STAGE_B_D5_AREA_SEEDS,
    STAGE_B_D20_AREA_SEEDS,
    STAGE_B_SEEDS_FULL,
)

from scripts.paper_v5.figures_tables import generate_v5_reports
from scripts.paper_v5.helpers import (
    assert_v5_summary_matches_csv,
    compute_geometry_v5,
    evaluate_part_s_bootstrap,
    evaluate_part_t_bootstrap,
    sample_s1_near_station_centres,
    sample_s2_clustered_centres,
    sample_s3_elongated_centres,
    select_tero_variants,
    station_distance_map,
)
from scripts.paper_v5.protocol_v5 import (
    CONTROLS_V5,
    PG_ARMS_V5,
    PROFILES_V5,
    S1_AREA_SEEDS,
    S1_K,
    S1_LAMBDAS_M,
    S1_SQUARES,
    S2_AREA_SEEDS,
    S2_EVENTS,
    S2_SQUARES,
    S3_AREA_SEEDS,
    S3_EVENTS,
    S3_SEG_SQUARES,
    S3_SQUARE_SIDE,
    SMOKE_S1_AREA_SEEDS,
    SMOKE_S2_AREA_SEEDS,
    SMOKE_S3_AREA_SEEDS,
    SMOKE_S_NETWORK_SEEDS,
    SMOKE_TA_NETWORK_SEEDS,
    SMOKE_TB_D5_AREA_SEEDS,
    SMOKE_TB_D20_AREA_SEEDS,
    TERO_CONVERGE_TOL,
    TERO_DT,
    TERO_STEPS,
    TERO_STRIDE_CELLS,
    build_tero_grid,
    verify_v5_protocol_lock,
)
from scripts.paper_v5.tero import (
    analyze_tero_guide_subgraph,
    build_tero_coarse_graph,
    extract_tero_guide_edges,
    run_tero_dynamics,
)


_WORKER_CTX: dict = {}


def _log(log_path: Path, message: str) -> None:
    line = message.rstrip()
    print(line, flush=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def _warmup(surface: Surface) -> None:
    astar(surface, surface.nodes[0], surface.nodes[1])


def _seed_tag(seed: int | str) -> str:
    return "det" if seed == "" else f"s{seed}"


def _centres_paths(results_dir: Path) -> dict[str, Path]:
    cdir = results_dir / "cache" / "centres"
    return {
        "s1_s7": cdir / "s1_side7.npz",
        "s1_s21": cdir / "s1_side21.npz",
        "s2": cdir / "s2.npz",
        "s3": cdir / "s3.npz",
        "ta_D5": cdir / "ta_D5.npz",
        "ta_D20": cdir / "ta_D20.npz",
        "tb_D5": cdir / "tb_D5.npz",
        "tb_D20": cdir / "tb_D20.npz",
    }


def _ensure_all_centres(
    surface: Surface,
    hull_m: np.ndarray,
    results_dir: Path,
    v4_dir: Path,
    proto: dict,
    profile_name: str,
    smoke: bool,
) -> dict[str, str]:
    cdir = results_dir / "cache" / "centres"
    cdir.mkdir(parents=True, exist_ok=True)
    paths = _centres_paths(results_dir)
    d_st = station_distance_map(surface)

    s_trials = int(proto["smoke"]["trials"] if smoke else PROFILES_V5[profile_name]["s_trials"])
    ta_trials = int(proto["smoke"]["trials"] if smoke else PROFILES_V5[profile_name]["ta_trials"])
    tb_trials = int(proto["smoke"]["trials"] if smoke else PROFILES_V5[profile_name]["tb_trials"])
    k_eq_10 = int(proto["part_t"]["stage_tb"]["k_eq"]["10"])
    tb_d20_max_k = max(10, k_eq_10)

    s1_seeds = SMOKE_S1_AREA_SEEDS if smoke else S1_AREA_SEEDS
    s2_seeds = SMOKE_S2_AREA_SEEDS if smoke else S2_AREA_SEEDS
    s3_seeds = SMOKE_S3_AREA_SEEDS if smoke else S3_AREA_SEEDS
    tb_d5_seeds = SMOKE_TB_D5_AREA_SEEDS if smoke else STAGE_B_D5_AREA_SEEDS
    tb_d20_seeds = SMOKE_TB_D20_AREA_SEEDS if smoke else STAGE_B_D20_AREA_SEEDS

    if not paths["s1_s7"].is_file():
        save_npz(
            paths["s1_s7"], compressed=True,
            **{f"L{lam}": sample_s1_near_station_centres(surface, lam, 7, s_trials, max(S1_K), s1_seeds[lam], d_st_m=d_st) for lam in S1_LAMBDAS_M},
        )
    if not paths["s1_s21"].is_file():
        save_npz(
            paths["s1_s21"], compressed=True,
            **{f"L{lam}": sample_s1_near_station_centres(surface, lam, 21, s_trials, max(S1_K), s1_seeds[lam], d_st_m=d_st) for lam in S1_LAMBDAS_M},
        )
    if not paths["s2"].is_file():
        save_npz(
            paths["s2"], compressed=True,
            **{m: sample_s2_clustered_centres(surface, m, s_trials, max(S2_EVENTS), s2_seeds[m], hull_m=hull_m) for m in MODELS},
        )
    if not paths["s3"].is_file():
        save_npz(
            paths["s3"], compressed=True,
            **{m: sample_s3_elongated_centres(surface, m, s_trials, max(S3_EVENTS), s3_seeds[m], hull_m=hull_m) for m in MODELS},
        )

    def _load_v4_or_build(v4_name: str, dst: Path, rad: float, n_tr: int, max_k: int, seed_map: dict[str, int]) -> None:
        if dst.is_file():
            return
        v4_c = v4_dir / "cache" / "centres" / v4_name
        if v4_c.is_file():
            with np.load(v4_c, allow_pickle=False) as src_npz:
                if src_npz[MODELS[0]].shape[0] >= n_tr and src_npz[MODELS[0]].shape[1] >= max_k:
                    save_npz(dst, compressed=True, **{m: src_npz[m][:n_tr, :max_k] for m in MODELS})
                    return
        arrs = {}
        for m in MODELS:
            pool, probs = centre_pool_and_probs_radius(surface, m, rad, hull_m=hull_m)
            arrs[m] = sample_centres(pool, probs, trials=n_tr, max_k=max_k, seed=int(seed_map[m]))
        save_npz(dst, compressed=True, **arrs)

    if smoke:
        _load_v4_or_build("nonexistent", paths["ta_D5"], D5_RADIUS_M, ta_trials, 10, STAGE_A_D5_AREA_SEEDS)
        _load_v4_or_build("nonexistent", paths["ta_D20"], D20_RADIUS_M, ta_trials, 10, STAGE_A_D20_AREA_SEEDS)
        _load_v4_or_build("nonexistent", paths["tb_D5"], D5_RADIUS_M, tb_trials, 10, tb_d5_seeds)
        _load_v4_or_build("nonexistent", paths["tb_D20"], D20_RADIUS_M, tb_trials, tb_d20_max_k, tb_d20_seeds)
    else:
        _load_v4_or_build("a_D5.npz", paths["ta_D5"], D5_RADIUS_M, ta_trials, 10, STAGE_A_D5_AREA_SEEDS)
        _load_v4_or_build("a_D20.npz", paths["ta_D20"], D20_RADIUS_M, ta_trials, 10, STAGE_A_D20_AREA_SEEDS)
        _load_v4_or_build("b_D5.npz", paths["tb_D5"], D5_RADIUS_M, tb_trials, 10, tb_d5_seeds)
        _load_v4_or_build("b_D20.npz", paths["tb_D20"], D20_RADIUS_M, tb_trials, tb_d20_max_k, tb_d20_seeds)

    return {k: str(v) for k, v in paths.items()}


def _init_worker(config_path: str, results_dir: str, v4_dir: str, centre_files: dict[str, str]) -> None:
    cfg = Config(Path(config_path))
    prep = Prepared(cfg)
    surf = Surface(prep)
    routes, ref = reference_paths(surf, cfg.file("prepared") / "path_cache")
    hull_m = station_hull_distance(surf, surf.allowed)
    centres = {}
    for k, fp in centre_files.items():
        with np.load(fp, allow_pickle=False) as npz:
            centres[k] = {arr_k: npz[arr_k] for arr_k in npz.files}
    hmaps = {
        D5_RADIUS_M: {m: hazard_hit_map_radius(surf, m, D5_RADIUS_M, SQUARE_SIDE_CELLS, hull_m=hull_m) for m in MODELS},
        D20_RADIUS_M: {m: hazard_hit_map_radius(surf, m, D20_RADIUS_M, SQUARE_SIDE_CELLS, hull_m=hull_m) for m in MODELS},
    }
    _WORKER_CTX.clear()
    _WORKER_CTX.update(
        config=cfg,
        surface=surf,
        routes=routes,
        reference=ref,
        hull_m=hull_m,
        hull_flat=hull_m.ravel(),
        results_dir=Path(results_dir),
        v4_dir=Path(v4_dir),
        centres=centres,
        hit_maps=hmaps,
        tero_graph=None,
        food_cache={},
    )


def _get_worker_tero_graph():
    if _WORKER_CTX["tero_graph"] is None:
        _WORKER_CTX["tero_graph"] = build_tero_coarse_graph(_WORKER_CTX["surface"], stride=TERO_STRIDE_CELLS)
    return _WORKER_CTX["tero_graph"]


def _tero_sim_path(results_dir: Path, mu: float, I0: float, seed: int) -> Path:
    return results_dir / "cache" / "tero" / f"tr_mu{mu:g}_i{I0:g}_s{seed}.npz"


def _design_paths_ro_and_rw(results_dir: Path, v4_dir: Path, vid: str, seed: int | str, allow_v4_ro: bool = True) -> tuple[Path | None, Path]:
    name = f"{vid}_{_seed_tag(seed)}.npz"
    ro = v4_dir / "cache" / "designs" / name
    rw = results_dir / "cache" / "designs" / name
    if allow_v4_ro and ro.is_file():
        return ro, rw
    return None, rw


def _build_or_load_design(
    arm_method: str,
    vid: str,
    seed: int | str,
    allow_v4_ro: bool = True,
    pg_variant: PGVariant | None = None,
    tero_params: dict | None = None,
    rebuilt_log: list[str] | None = None,
) -> tuple[dict, dict[int, np.ndarray]]:
    """Read cached design (preferring read-only v4 designs for PG/controls) or rebuild into results_dir."""
    res_dir = _WORKER_CTX["results_dir"]
    v4_dir = _WORKER_CTX["v4_dir"]
    ro_path, rw_path = _design_paths_ro_and_rw(res_dir, v4_dir, vid, seed, allow_v4_ro=allow_v4_ro)

    for cand in (ro_path, rw_path):
        if cand is not None and cand.is_file():
            with np.load(cand, allow_pickle=False) as npz:
                meta = json.loads(str(npz["meta_json"].item()))
                edges_map = {int(b): npz[f"edges_b{b}"] for b in DEFAULT_BUDGETS if f"edges_b{b}" in npz.files}
                return meta, edges_map

    if allow_v4_ro and arm_method != "TR" and rebuilt_log is not None:
        rebuilt_log.append(f"Rebuilt missing v4 design in results/v5/cache/designs: {vid}_{_seed_tag(seed)}.npz")

    surf = _WORKER_CTX["surface"]
    routes = _WORKER_CTX["routes"]
    ref = _WORKER_CTX["reference"]
    hull_flat = _WORKER_CTX["hull_flat"]
    cfg = _WORKER_CTX["config"]

    guide_edges = None
    ad_routes = None
    p_pool, r_pool = 0.6, 3000.0
    build_method = arm_method
    tero_guide_meta = None

    if arm_method == "AG":
        guide_edges = baseline_edges("astar", surf, routes, ref)
    elif arm_method == "MG":
        guide_edges = baseline_edges("mst", surf, routes, ref)
    elif arm_method == "TO":
        guide_edges = None
    elif arm_method == "AD":
        ad_routes, guide_edges = ad_pool_and_guide(surf, float(AD_V4_PARAMS["f_div"]), int(AD_V4_PARAMS["r_div"]), base_routes=routes)
    elif arm_method == "PG":
        assert pg_variant is not None
        p_pool, r_pool = float(pg_variant.p_pool), float(pg_variant.r_pool)
        net, _, _ = simulate_pg_skeleton(surf, cfg.settings["agents"], pg_variant, int(seed), _WORKER_CTX["food_cache"], need_trace=False)
        guide_edges = net.edges
    elif arm_method == "TR":
        assert tero_params is not None
        mu, i0, alpha = float(tero_params["mu"]), float(tero_params["I0"]), float(tero_params["alpha"])
        sim_p = _tero_sim_path(res_dir, mu, i0, int(seed))
        graph = _get_worker_tero_graph()
        D_bar = None
        if sim_p.is_file():
            with np.load(sim_p, allow_pickle=False) as dnpz:
                if "D_bar" in dnpz.files:
                    D_bar = dnpz["D_bar"]
        if D_bar is None:
            D_bar, steps_run, conv, _ = run_tero_dynamics(graph, mu=mu, I0=i0, seed=int(seed), steps=TERO_STEPS, dt=TERO_DT, tol=TERO_CONVERGE_TOL)
            sim_p.parent.mkdir(parents=True, exist_ok=True)
            save_npz(sim_p, compressed=True, D_bar=D_bar, steps_run=np.array(steps_run), converged=np.array(conv))
        guide_edges = extract_tero_guide_edges(graph, D_bar, alpha)
        tero_guide_meta = analyze_tero_guide_subgraph(graph, D_bar, alpha)
        build_method = "PG"  # exact same PG own-guided construction rule (T.0)
    else:
        raise ValueError(f"Unknown method: {arm_method}")

    built = build_design_with_pool_rule(
        surf,
        build_method,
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
    records = {}
    edges_map = {}
    save_arrs = {}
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
        save_arrs[f"edges_b{b}"] = arr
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
    meta = {"arm_method": arm_method, "variant_id": vid, "seed": seed, "records": records}
    if tero_guide_meta is not None:
        meta["tero_guide"] = tero_guide_meta
    save_arrs["meta_json"] = np.array(json.dumps(meta, ensure_ascii=False))
    rw_path.parent.mkdir(parents=True, exist_ok=True)
    save_npz(rw_path, compressed=True, **save_arrs)
    return meta, edges_map


def _serialize_unit(path: Path, meta: dict, compact: dict) -> None:
    arrs = {"meta_json": np.array(json.dumps(meta, ensure_ascii=False))}
    for key, (rc, tm, md) in compact.items():
        kstr = "__".join(str(x) for x in key)
        arrs[f"c__{kstr}__rc"] = rc
        arrs[f"c__{kstr}__tm"] = tm
        arrs[f"c__{kstr}__md"] = md
    path.parent.mkdir(parents=True, exist_ok=True)
    save_npz(path, compressed=True, **arrs)


def _load_unit(path: Path, parse_fn) -> dict:
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(str(data["meta_json"].item()))
        compact = {}
        for k in data.files:
            if k.startswith("c__") and k.endswith("__rc"):
                core = k[3:-4]
                p = f"c__{core}"
                compact[parse_fn(core)] = (data[f"{p}__rc"], data[f"{p}__tm"], data[f"{p}__md"])
        return {"meta": meta, "compact": compact}


def _parse_s_key(core: str) -> tuple[int, str, str, int, int]:
    b, scen, mp, side, cuts = core.split("__")
    return int(b), scen, mp, int(side), int(cuts)


def _parse_t_key(core: str) -> tuple[int, str, str, int]:
    b, zone, mod, cuts = core.split("__")
    return int(b), zone, mod, int(cuts)


def _worker_tero_sim(job: tuple[float, float, int]) -> str:
    mu, i0, seed = job
    res_dir = _WORKER_CTX["results_dir"]
    p = _tero_sim_path(res_dir, mu, i0, seed)
    if p.is_file():
        with np.load(p, allow_pickle=False) as dnpz:
            if "D_bar" in dnpz.files:
                return str(p)
    graph = _get_worker_tero_graph()
    D_bar, steps_run, conv, _ = run_tero_dynamics(graph, mu=mu, I0=i0, seed=seed, steps=TERO_STEPS, dt=TERO_DT, tol=TERO_CONVERGE_TOL)
    p.parent.mkdir(parents=True, exist_ok=True)
    save_npz(p, compressed=True, D_bar=D_bar, steps_run=np.array(steps_run), converged=np.array(conv))
    return str(p)


def _worker_part_s_unit(job: dict) -> dict:
    """Evaluate one network (v4 arm, control, or Tero arm) across S1, S2, S3."""
    res_dir = _WORKER_CTX["results_dir"]
    arm_method = job["arm_method"]
    vid = job["variant_id"]
    seed = job["seed"]
    upath = res_dir / "cache" / "stage_s" / f"{vid}_{_seed_tag(seed)}.npz"
    if upath.is_file():
        return _load_unit(upath, _parse_s_key)

    surf = _WORKER_CTX["surface"]
    cfg = _WORKER_CTX["config"]
    ref = _WORKER_CTX["reference"]
    rover = cfg.settings["rover"]
    c_s1_7 = _WORKER_CTX["centres"]["s1_s7"]
    c_s1_21 = _WORKER_CTX["centres"]["s1_s21"]
    c_s2 = _WORKER_CTX["centres"]["s2"]
    c_s3 = _WORKER_CTX["centres"]["s3"]
    hmaps_d5 = _WORKER_CTX["hit_maps"][D5_RADIUS_M]
    hmaps_d20 = _WORKER_CTX["hit_maps"][D20_RADIUS_M]

    rebuilt_msgs: list[str] = []
    d_meta, edges_map = _build_or_load_design(
        arm_method,
        vid,
        seed,
        allow_v4_ro=bool(job.get("allow_v4_ro", True)),
        pg_variant=PGVariant(**job["pg_variant"]) if job.get("pg_variant") else None,
        tero_params=job.get("tero_params"),
        rebuilt_log=rebuilt_msgs,
    )

    rec_out = {}
    compact = {}
    summary_s = []
    for b in DEFAULT_BUDGETS:
        drec = d_meta["records"][str(b)]
        if not drec.get("feasible") or b not in edges_map:
            rec_out[str(b)] = dict(drec)
            continue
        net = Network(set(map(tuple, edges_map[b].tolist())), set(surf.nodes))
        ev_s1_7 = evaluate_network_suite(surf, net, ref, rover, c_s1_7, {7: S1_K}, random_trials=0, include_own_site=False)
        ev_s1_21 = evaluate_network_suite(surf, net, ref, rover, c_s1_21, {21: S1_K}, random_trials=0, include_own_site=False)
        ev_s2 = evaluate_network_suite(surf, net, ref, rover, c_s2, {7: [3 * e for e in S2_EVENTS], 21: [3 * e for e in S2_EVENTS]}, random_trials=0, include_own_site=False)
        ev_s3 = evaluate_network_suite(surf, net, ref, rover, c_s3, {S3_SQUARE_SIDE: [S3_SEG_SQUARES * e for e in S3_EVENTS]}, random_trials=0, include_own_site=False)

        roads = ev_s1_7["roads"]
        exp5 = float(np.mean([compute_exposure_metrics(roads, hmaps_d5[m])["exposure"] for m in MODELS]))
        exp20 = float(np.mean([compute_exposure_metrics(roads, hmaps_d20[m])["exposure"] for m in MODELS]))
        intact_trip = float(ev_s1_7["intact_mean_trip_km"])
        w_eng = float(ev_s1_7["metrics"]["weighted_energy_kWh"])

        rec_out[str(b)] = {
            **drec,
            "intact_mean_trip_km": intact_trip,
            "weighted_energy_kWh": w_eng,
            "exposure_d5": exp5,
            "exposure_d20": exp20,
        }
        for scen, ev in (("S1", ev_s1_7), ("S1", ev_s1_21), ("S2", ev_s2), ("S3", ev_s3)):
            for (mp, side, cuts), triple in ev["compact_arrays"].items():
                compact[(int(b), scen, mp, int(side), int(cuts))] = triple
            for r in ev["summary_rows"]:
                if r["damage"] == "shared_squares":
                    summary_s.append({
                        "budget_km": int(b),
                        "scenario": scen,
                        "model_or_param": r["hazard_model"],
                        "square_side_cells": int(r["square_side_cells"]),
                        "k": int(r["cuts"]),
                        "reachable_share": float(r["reachable_share"]),
                        "all_connected_share": float(r["all_connected_share"]),
                        "mean_detour_km": r.get("mean_detour_km"),
                    })

    meta = {
        "arm_method": arm_method,
        "variant_id": vid,
        "seed": seed,
        "rebuilt": rebuilt_msgs,
        "budgets": rec_out,
        "summary_s": summary_s,
    }
    _serialize_unit(upath, meta, compact)
    return {"meta": meta, "compact": compact}


def _worker_ta_eval_unit(job: dict) -> dict:
    """Evaluate one Stage TA Tero (variant or AG, seed) unit across v4 ta_D5 and ta_D20."""
    res_dir = _WORKER_CTX["results_dir"]
    arm_type = job["arm_type"]
    vid = job["variant_id"]
    seed = job["seed"]
    upath = res_dir / "cache" / "stage_ta" / f"{vid}_{_seed_tag(seed)}.npz"
    if upath.is_file():
        return _load_unit(upath, _parse_t_key)

    surf = _WORKER_CTX["surface"]
    cfg = _WORKER_CTX["config"]
    ref = _WORKER_CTX["reference"]
    rover = cfg.settings["rover"]
    centres_d5 = _WORKER_CTX["centres"]["ta_D5"]
    centres_d20 = _WORKER_CTX["centres"]["ta_D20"]
    hmaps_d5 = _WORKER_CTX["hit_maps"][D5_RADIUS_M]
    hmaps_d20 = _WORKER_CTX["hit_maps"][D20_RADIUS_M]

    d_meta, edges_map = _build_or_load_design(
        arm_type,
        vid,
        seed,
        allow_v4_ro=bool(job.get("allow_v4_ro", False)),
        tero_params=job.get("tero_params"),
    )

    steps_run, conv, n_act, g_len_km, g_cyc, st_conn = None, None, None, None, None, None
    if arm_type == "TR":
        tp = job["tero_params"]
        alpha = float(tp["alpha"])
        sim_p = _tero_sim_path(res_dir, float(tp["mu"]), float(tp["I0"]), int(seed))
        if sim_p.is_file():
            graph = _get_worker_tero_graph()
            with np.load(sim_p, allow_pickle=False) as dnpz:
                d_vec = dnpz["D_bar"] if "D_bar" in dnpz.files else dnpz["D"]
                steps_run = int(dnpz["steps_run"])
                conv = bool(dnpz["converged"])
                g_info = analyze_tero_guide_subgraph(graph, d_vec, alpha)
                n_act = int(g_info["active_edges"])
                g_len_km = float(g_info["guide_length_km"])
                g_cyc = int(g_info["cycles"])
                st_conn = bool(g_info["stations_connected"])
        elif isinstance(d_meta.get("tero_guide"), dict):
            g_info = d_meta["tero_guide"]
            n_act = int(g_info["active_edges"])
            g_len_km = float(g_info["guide_length_km"])
            g_cyc = int(g_info["cycles"])
            st_conn = bool(g_info["stations_connected"])

    rec_out = {}
    compact = {}
    for b in DEFAULT_BUDGETS:
        drec = d_meta["records"][str(b)]
        if not drec.get("feasible") or b not in edges_map:
            rec_out[str(b)] = dict(drec)
            continue
        net = Network(set(map(tuple, edges_map[b].tolist())), set(surf.nodes))
        ev5 = evaluate_network_suite(surf, net, ref, rover, centres_d5, {21: [3, 10]}, random_trials=0, include_own_site=False)
        ev20 = evaluate_network_suite(surf, net, ref, rover, centres_d20, {21: [3, 10]}, random_trials=0, include_own_site=False)
        roads = ev5["roads"]
        exp5 = float(np.mean([compute_exposure_metrics(roads, hmaps_d5[m])["exposure"] for m in MODELS]))
        exp20 = float(np.mean([compute_exposure_metrics(roads, hmaps_d20[m])["exposure"] for m in MODELS]))
        c5 = {f"{r['hazard_model']}_k{r['cuts']}": float(r["reachable_share"]) for r in ev5["summary_rows"] if r["damage"] == "shared_squares"}
        c20 = {f"{r['hazard_model']}_k{r['cuts']}": float(r["reachable_share"]) for r in ev20["summary_rows"] if r["damage"] == "shared_squares"}
        rec_out[str(b)] = {
            **drec,
            "intact_mean_trip_km": float(ev5["intact_mean_trip_km"]),
            "weighted_energy_kWh": float(ev5["metrics"]["weighted_energy_kWh"]),
            "exposure_d5": exp5,
            "exposure_d20": exp20,
            "cells_d5": c5,
            "cells_d20": c20,
        }
        for (mod, _, k), triple in ev5["compact_arrays"].items():
            compact[(int(b), "D5", mod, int(k))] = triple
        for (mod, _, k), triple in ev20["compact_arrays"].items():
            compact[(int(b), "D20", mod, int(k))] = triple

    meta = {
        "arm_type": arm_type,
        "variant_id": vid,
        "seed": seed,
        "steps_run": steps_run,
        "converged": conv,
        "active_coarse_edges": n_act,
        "guide_length_km": g_len_km,
        "guide_cycles": g_cyc,
        "stations_connected": st_conn,
        "budgets": rec_out,
    }
    _serialize_unit(upath, meta, compact)
    return {"meta": meta, "compact": compact}


def _worker_tb_eval_unit(job: dict) -> dict:
    """Evaluate one Stage TB Tero (or smoke v4 arm) unit across tb_D5 and tb_D20 (with k_eq)."""
    res_dir = _WORKER_CTX["results_dir"]
    arm_type = job["arm_type"]
    vid = job["variant_id"]
    seed = job["seed"]
    upath = res_dir / "cache" / "stage_tb" / f"{vid}_{_seed_tag(seed)}.npz"
    if upath.is_file():
        return _load_unit(upath, _parse_t_key)

    surf = _WORKER_CTX["surface"]
    cfg = _WORKER_CTX["config"]
    ref = _WORKER_CTX["reference"]
    rover = cfg.settings["rover"]
    d20_ks = list(job["d20_k_values"])
    centres_d5 = _WORKER_CTX["centres"]["tb_D5"]
    centres_d20 = _WORKER_CTX["centres"]["tb_D20"]
    hmaps_d5 = _WORKER_CTX["hit_maps"][D5_RADIUS_M]
    hmaps_d20 = _WORKER_CTX["hit_maps"][D20_RADIUS_M]

    d_meta, edges_map = _build_or_load_design(
        arm_type,
        vid,
        seed,
        allow_v4_ro=bool(job.get("allow_v4_ro", False)),
        pg_variant=PGVariant(**job["pg_variant"]) if job.get("pg_variant") else None,
        tero_params=job.get("tero_params"),
    )

    rec_out = {}
    compact = {}
    for b in DEFAULT_BUDGETS:
        drec = d_meta["records"][str(b)]
        if not drec.get("feasible") or b not in edges_map:
            rec_out[str(b)] = dict(drec)
            continue
        net = Network(set(map(tuple, edges_map[b].tolist())), set(surf.nodes))
        ev5 = evaluate_network_suite(surf, net, ref, rover, centres_d5, {21: [3, 10]}, random_trials=0, include_own_site=False)
        ev20 = evaluate_network_suite(surf, net, ref, rover, centres_d20, {21: d20_ks}, random_trials=0, include_own_site=False)
        roads = ev5["roads"]
        exp5 = float(np.mean([compute_exposure_metrics(roads, hmaps_d5[m])["exposure"] for m in MODELS]))
        exp20 = float(np.mean([compute_exposure_metrics(roads, hmaps_d20[m])["exposure"] for m in MODELS]))
        s5 = {
            f"{r['hazard_model']}_k{r['cuts']}": {
                "reachable_share": float(r["reachable_share"]),
                "all_connected_share": float(r["all_connected_share"]),
                "mean_detour_km": r.get("mean_detour_km"),
            }
            for r in ev5["summary_rows"] if r["damage"] == "shared_squares"
        }
        s20 = {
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
            "summary_d5": s5,
            "summary_d20": s20,
        }
        for (mod, _, k), triple in ev5["compact_arrays"].items():
            compact[(int(b), "D5", mod, int(k))] = triple
        for (mod, _, k), triple in ev20["compact_arrays"].items():
            compact[(int(b), "D20", mod, int(k))] = triple

    meta = {"arm_type": arm_type, "variant_id": vid, "seed": seed, "budgets": rec_out}
    if arm_type == "TR":
        tg = d_meta.get("tero_guide")
        if tg is None and job.get("tero_params"):
            tp = job["tero_params"]
            sp = _tero_sim_path(res_dir, float(tp["mu"]), float(tp["I0"]), int(seed))
            if sp.is_file():
                with np.load(sp, allow_pickle=False) as dnpz:
                    d_vec = dnpz["D_bar"] if "D_bar" in dnpz.files else dnpz["D"]
                    tg = analyze_tero_guide_subgraph(_get_worker_tero_graph(), d_vec, float(tp["alpha"]))
        if tg is not None:
            meta["tero_guide"] = tg
    _serialize_unit(upath, meta, compact)
    return {"meta": meta, "compact": compact}


def _run_pool_eta(pool, worker_fn, jobs: list, label: str, log_path: Path) -> list:
    if not jobs:
        return []
    t0 = perf_counter()
    results = []
    it = pool.map(worker_fn, jobs) if pool is not None else (worker_fn(j) for j in jobs)
    step = max(1, len(jobs) // 10)
    for idx, res in enumerate(it, 1):
        results.append(res)
        if idx == 1 or idx % step == 0 or idx == len(jobs):
            el = perf_counter() - t0
            eta = (el / idx) * (len(jobs) - idx)
            _log(log_path, f"[{label}] {idx}/{len(jobs)} elapsed={el:.1f}s ETA={eta:.1f}s")
    return results


def _verify_s0_against_v4_costs(repo_root: Path, surf: Surface, log_path: Path) -> None:
    """Verify read-only v4 designs match results/v4/costs_v4.csv within 1e-6 on mean length and mean trip."""
    costs_path = repo_root / "results/v4/costs_v4.csv"
    if not costs_path.is_file():
        raise RuntimeError(f"Missing v4 reference {costs_path} required for S.0 verification")
    rows = read_csv_typed(costs_path, float_cols=("mean_tl_km", "intact_mean_trip_km"), int_cols=("budget_km", "n_seeds"))
    ref_map = {(r["budget_km"], r["arm"]): r for r in rows}

    arms_check = [
        ("PG_sel", PG_ARMS_V5["PG_sel"], False),
        ("PG_v3", PG_ARMS_V5["PG_v3"], False),
        ("PG_default", PG_ARMS_V5["PG_default"], False),
        ("AG", "AG", True),
        ("AD", "AD", True),
        ("MG", "MG", True),
        ("TO", "TO", True),
    ]
    rebuilt_cnt = 0
    for arm, vid, is_det in arms_check:
        seeds = [""] if is_det else STAGE_B_SEEDS_FULL
        by_b_lens = defaultdict(list)
        by_b_trips = defaultdict(list)
        for sd in seeds:
            rlog: list[str] = []
            # Determine PGVariant only if rebuild needed
            var_obj = next((v for v in build_a1_grid(smoke=False) if v.variant_id == vid), None) if arm.startswith("PG") else None
            d_meta, edges_map = _build_or_load_design(
                "PG" if arm.startswith("PG") else arm, vid, sd, allow_v4_ro=True, pg_variant=var_obj, rebuilt_log=rlog
            )
            for msg in rlog:
                rebuilt_cnt += 1
                _log(log_path, f"[S.0] {msg}")
            for b in DEFAULT_BUDGETS:
                arr = edges_map.get(b)
                if arr is None:
                    raise RuntimeError(f"S.0 missing {arm} seed={sd} b={b}")
                net = Network(set(map(tuple, arr.tolist())), set(surf.nodes))
                by_b_lens[b].append(sum(surf.length(*e) for e in net.edges) / 1000.0)
                by_b_trips[b].append(float(RoadGraph(surf, net).distances().mean()))
        for b in DEFAULT_BUDGETS:
            ref_r = ref_map.get((b, arm))
            if ref_r is None:
                raise RuntimeError(f"S.0 missing reference row for ({b}, {arm}) in costs_v4.csv")
            ml = float(np.mean(by_b_lens[b]))
            mt = float(np.mean(by_b_trips[b]))
            dl = abs(ml - float(ref_r["mean_tl_km"]))
            dt = abs(mt - float(ref_r["intact_mean_trip_km"]))
            if dl > 1e-6 or dt > 1e-6:
                raise RuntimeError(
                    f"S.0 parity FAILED for ({b}, {arm}): dl={dl:.3e}, dt={dt:.3e} (> 1e-6)"
                )
    _log(log_path, f"[S.0] Verified all 7 v4 arms x 2 budgets match costs_v4.csv within 1e-6 (rebuilt={rebuilt_cnt})")


def _load_v4_tb_units_ro(v4_dir: Path, res_dir: Path, surf: Surface, arm_to_vid: dict[str, str], b_seeds: list[int], n_trials: int, d20_ks: list[int], smoke: bool, log_path: Path, pool) -> list[dict]:
    """Load Stage TB v4 arms and controls strictly read-only from results/v4/cache/stage_b (or rebuild in smoke/missing)."""
    units: list[dict] = []
    missing_jobs: list[dict] = []
    var_lu = {v.variant_id: v for v in build_a1_grid(smoke=False)}

    def _slice_triple(triple: tuple[np.ndarray, np.ndarray, np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        rc, tm, md = triple
        return rc[:n_trials], tm[:n_trials], md[:n_trials]

    specs = [("AG", "AG", "")] + [("AD", "AD", ""), ("MG", "MG", ""), ("TO", "TO", "")]
    for role in ("PG_v3", "PG_sel", "PG_default"):
        vid = arm_to_vid[role]
        for s in b_seeds:
            specs.append(("PG", vid, s))

    seen_u = set()
    for arm_t, vid, sd in specs:
        if (vid, sd) in seen_u:
            continue
        seen_u.add((vid, sd))
        fname = f"{vid}_{_seed_tag(sd)}.npz"
        v4_p = (v4_dir / "cache" / "stage_b" / fname) if not smoke else Path("nonexistent")
        if v4_p.is_file():
            with np.load(v4_p, allow_pickle=False) as data:
                meta = json.loads(str(data["meta_json"].item()))
                compact = {}
                for k in data.files:
                    if k.startswith("c__") and k.endswith("__rc"):
                        core = k[3:-4]
                        b_s, zone, mod, cuts_s = core.split("__")
                        pref = f"c__{core}"
                        triple = (data[f"{pref}__rc"], data[f"{pref}__tm"], data[f"{pref}__md"])
                        compact[(int(b_s), zone, mod, int(cuts_s))] = _slice_triple(triple)
                # Normalize v4 dict keys ('arm_id' vs 'variant_id', scalar exposure vs dict exposure)
                meta["variant_id"] = meta.get("variant_id") or meta.get("arm_id")
                for b_s, rec in meta.get("budgets", {}).items():
                    for ek in ("exposure_d5", "exposure_d20"):
                        if isinstance(rec.get(ek), dict):
                            rec[ek] = float(np.mean([v["exposure"] for v in rec[ek].values()]))
                    for zk, sk in (("summary_d5", "summary_d5"), ("summary_d20", "summary_d20")):
                        if zk in rec and isinstance(rec[zk], dict):
                            # Recompute cell scalars on first n_trials when sliced (fast mode)
                            for ck, cell_dict in rec[zk].items():
                                mod, ks = ck.split("_k")
                                zone_n = "D5" if zk == "summary_d5" else "D20"
                                tr = compact.get((int(b_s), zone_n, mod, int(ks)))
                                if tr is not None:
                                    sc = summarize_compact([tr[0]], [tr[1]], mission_weights(surf), 15, [tr[2]])
                                    cell_dict["reachable_share"] = sc["reachable_share"]
                                    cell_dict["all_connected_share"] = sc["all_connected_share"]
                                    cell_dict["mean_detour_km"] = sc["mean_detour_km"]
                units.append({"meta": meta, "compact": compact})
        else:
            missing_jobs.append({
                "arm_type": arm_t,
                "variant_id": vid,
                "seed": sd,
                "d20_k_values": d20_ks,
                "allow_v4_ro": not smoke,
                "pg_variant": asdict(var_lu[vid]) if arm_t == "PG" and vid in var_lu else None,
            })

    if missing_jobs:
        _log(log_path, f"[TB] Evaluating {len(missing_jobs)} v4-reference units into results/v5/cache/stage_tb (smoke={smoke})")
        units.extend(_run_pool_eta(pool, _worker_tb_eval_unit, missing_jobs, "TB v4 refs", log_path))
    return units


def _aggregate_ta(a_units: list[dict], variants: list[dict], v4_dir: Path, ta_trials: int, smoke: bool) -> tuple[list[dict], dict]:
    by_vid = defaultdict(list)
    for u in a_units:
        by_vid[u["meta"]["variant_id"]].append(u)

    ag_u = None
    v4_ag = v4_dir / "cache" / "stage_a" / "AG_det.npz"
    if not smoke and v4_ag.is_file():
        ag_u = _load_unit(v4_ag, _parse_t_key)
    else:
        ag_u = by_vid["AG"][0]

    ag_trips = {b: float(ag_u["meta"]["budgets"][str(b)]["intact_mean_trip_km"]) for b in DEFAULT_BUDGETS}
    ag_c5 = {b: ag_u["meta"]["budgets"][str(b)]["cells_d5"] for b in DEFAULT_BUDGETS}
    ag_c20 = {b: ag_u["meta"]["budgets"][str(b)]["cells_d20"] for b in DEFAULT_BUDGETS}

    rows = []
    for var in variants:
        vid = var["variant_id"]
        units = by_vid.get(vid, [])
        own_ok = True
        trips_b = defaultdict(list)
        max_oor20 = 0.0
        oor5_v, oor20_v, e5_v, e20_v = [], [], [], []
        d5_diffs, d20_diffs = [], []
        steps_v, conv_cnt, act_v = [], 0, []
        glen_v, cyc_v, st_conn_v = [], [], []

        for u in units:
            if u["meta"].get("steps_run") is not None:
                steps_v.append(int(u["meta"]["steps_run"]))
            if u["meta"].get("converged"):
                conv_cnt += 1
            if u["meta"].get("active_coarse_edges") is not None:
                act_v.append(int(u["meta"]["active_coarse_edges"]))
            if u["meta"].get("guide_length_km") is not None:
                glen_v.append(float(u["meta"]["guide_length_km"]))
            if u["meta"].get("guide_cycles") is not None:
                cyc_v.append(int(u["meta"]["guide_cycles"]))
            if u["meta"].get("stations_connected") is not None:
                st_conn_v.append(bool(u["meta"]["stations_connected"]))
            for b in DEFAULT_BUDGETS:
                br = u["meta"]["budgets"].get(str(b), {})
                if not br.get("feasible") or not br.get("own_pool_feasible"):
                    own_ok = False
                    continue
                trips_b[b].append(float(br["intact_mean_trip_km"]))
                max_oor20 = max(max_oor20, float(br["out_of_reach_d20"]) * 100.0)
                oor5_v.append(float(br["out_of_reach_d5"]) * 100.0)
                oor20_v.append(float(br["out_of_reach_d20"]) * 100.0)
                e5_v.append(float(br["exposure_d5"]))
                e20_v.append(float(br["exposure_d20"]))

        for b in DEFAULT_BUDGETS:
            for mod in MODELS:
                for k in (3, 10):
                    ck = f"{mod}_k{k}"
                    v5 = [float(u["meta"]["budgets"][str(b)]["cells_d5"][ck]) for u in units if u["meta"]["budgets"].get(str(b), {}).get("feasible")]
                    v20 = [float(u["meta"]["budgets"][str(b)]["cells_d20"][ck]) for u in units if u["meta"]["budgets"].get(str(b), {}).get("feasible")]
                    if v5:
                        d5_diffs.append(100.0 * (float(np.mean(v5)) - float(ag_c5[b][ck])))
                    if v20:
                        d20_diffs.append(100.0 * (float(np.mean(v20)) - float(ag_c20[b][ck])))

        mt = {b: (float(np.mean(trips_b[b])) if len(trips_b[b]) == len(units) and units else math.inf) for b in DEFAULT_BUDGETS}
        trip_ok = all(mt[b] <= TRIP_LIMIT_RATIO * ag_trips[b] + 1e-9 for b in DEFAULT_BUDGETS)
        oor20_ok = max_oor20 <= OUT_OF_REACH_MAX_PCT + 1e-9
        all_st_conn = bool(st_conn_v) and (len(st_conn_v) == len(units)) and all(st_conn_v)
        st_conn_share = float(np.mean([1.0 if x else 0.0 for x in st_conn_v])) if st_conn_v else 0.0
        admissible = bool(own_ok and trip_ok and oor20_ok and all_st_conn)
        s5 = float(np.mean(d5_diffs)) if len(d5_diffs) == 12 else -math.inf
        s20 = float(np.mean(d20_diffs)) if len(d20_diffs) == 12 else -math.inf
        rows.append({
            "arm_type": "TR",
            "variant_id": vid,
            "mu": var["mu"],
            "I0": var["I0"],
            "alpha": var["alpha"],
            "score5_pp": s5,
            "score20_pp": s20,
            "min_score_pp": min(s5, s20),
            "admissible": admissible,
            "own_pool_all_feasible": own_ok,
            "trip_within_1_10_ag": trip_ok,
            "out_of_reach_d20_all_le_1pct": oor20_ok,
            "stations_all_connected": all_st_conn,
            "stations_connected_share": st_conn_share,
            "max_out_of_reach_d20_pct": max_oor20,
            "mean_out_of_reach_d5_pct": float(np.mean(oor5_v)) if oor5_v else math.nan,
            "mean_out_of_reach_d20_pct": float(np.mean(oor20_v)) if oor20_v else math.nan,
            "mean_trip_km": float(np.mean(list(mt.values()))) if all(math.isfinite(x) for x in mt.values()) else math.inf,
            "mean_exposure_d5": float(np.mean(e5_v)) if e5_v else math.nan,
            "mean_exposure_d20": float(np.mean(e20_v)) if e20_v else math.nan,
            "guide_length_km": float(np.mean(glen_v)) if glen_v else 0.0,
            "mean_steps": float(np.mean(steps_v)) if steps_v else 0.0,
            "converged_runs": int(conv_cnt),
            "mean_active_edges": float(np.mean(act_v)) if act_v else 0.0,
            "mean_cycles": float(np.mean(cyc_v)) if cyc_v else 0.0,
        })

    sel = select_tero_variants(rows)
    return rows, sel


def _collect_costs_and_all_connected(
    s_units: list[dict],
    tb_units: list[dict],
    arm_sequence: list[tuple[str, str]],
) -> tuple[list[dict], list[dict]]:
    by_s = defaultdict(list)
    for u in s_units:
        by_s[u["meta"]["variant_id"]].append(u)
    by_tb = defaultdict(list)
    for u in tb_units:
        by_tb[u["meta"]["variant_id"]].append(u)

    # AG intact baseline per budget
    ag_src = by_s.get("AG", []) or by_tb.get("AG", [])
    ag_ref = {}
    if ag_src:
        for b in DEFAULT_BUDGETS:
            br = ag_src[0]["meta"]["budgets"][str(b)]
            ag_ref[b] = (float(br["intact_mean_trip_km"]), float(br["weighted_energy_kWh"]))

    cost_rows = []
    for b in DEFAULT_BUDGETS:
        ag_t, ag_e = ag_ref.get(b, (1.0, 1.0))
        for arm_r, vid in arm_sequence:
            units = by_tb.get(vid) or by_s.get(vid)
            if not units:
                continue
            brecs = [u["meta"]["budgets"][str(b)] for u in units if u["meta"]["budgets"].get(str(b), {}).get("feasible")]
            if not brecs:
                continue
            tl = float(np.mean([float(r["length_km"]) for r in brecs]))
            rs_v = [float(r["ring_share"]) for r in brecs if r.get("ring_share") is not None]
            trip = float(np.mean([float(r["intact_mean_trip_km"]) for r in brecs]))
            eng = float(np.mean([float(r["weighted_energy_kWh"]) for r in brecs]))
            oor5 = 100.0 * float(np.mean([float(r["out_of_reach_d5"]) for r in brecs]))
            oor20 = 100.0 * float(np.mean([float(r["out_of_reach_d20"]) for r in brecs]))
            e5 = [float(r["exposure_d5"]) for r in brecs if r.get("exposure_d5") is not None]
            e20 = [float(r["exposure_d20"]) for r in brecs if r.get("exposure_d20") is not None]
            tg_list = [u["meta"]["tero_guide"] for u in units if isinstance(u["meta"].get("tero_guide"), dict)]
            cost_rows.append({
                "budget_km": int(b),
                "arm": arm_r,
                "variant_id": vid,
                "n_seeds": len(brecs),
                "mean_tl_km": tl,
                "ring_share_pct": 100.0 * float(np.mean(rs_v)) if rs_v else math.nan,
                "intact_mean_trip_km": trip,
                "trip_diff_vs_ag_pct": 100.0 * (trip - ag_t) / ag_t if ag_t else 0.0,
                "weighted_energy_kWh": eng,
                "energy_diff_vs_ag_pct": 100.0 * (eng - ag_e) / ag_e if ag_e else 0.0,
                "out_of_reach_d5_pct": oor5,
                "out_of_reach_d20_pct": oor20,
                "exposure_d5": float(np.mean(e5)) if e5 else math.nan,
                "exposure_d20": float(np.mean(e20)) if e20 else math.nan,
                "guide_length_km": float(np.mean([float(tg["guide_length_km"]) for tg in tg_list])) if tg_list else None,
                "active_edges": float(np.mean([float(tg["active_edges"]) for tg in tg_list])) if tg_list else None,
                "cycles": float(np.mean([float(tg["cycles"]) for tg in tg_list])) if tg_list else None,
                "stations_connected_share": float(np.mean([1.0 if tg["stations_connected"] else 0.0 for tg in tg_list])) if tg_list else None,
            })

    # Secondary all_connected_share + mean_detour_km table across S1..S3 and D5..D20
    all_conn_rows = []
    # Part S
    for arm_r, vid in arm_sequence:
        units = by_s.get(vid, [])
        if units:
            grouped = defaultdict(list)
            for u in units:
                for row in u["meta"].get("summary_s", []):
                    grouped[(row["scenario"], row["model_or_param"], int(row["square_side_cells"]), int(row["k"]), int(row["budget_km"]))].append(row)
            for (scen, mp, side, k, b), items in sorted(grouped.items()):
                det = [float(it["mean_detour_km"]) for it in items if it.get("mean_detour_km") is not None]
                all_conn_rows.append({
                    "part": "S",
                    "arm": arm_r,
                    "variant_id": vid,
                    "scenario_or_zone": scen,
                    "model_or_param": mp,
                    "square_side_cells": side,
                    "k": k,
                    "budget_km": b,
                    "reachable_share": float(np.mean([float(it["reachable_share"]) for it in items])),
                    "all_connected_share": float(np.mean([float(it["all_connected_share"]) for it in items])),
                    "mean_detour_km": float(np.mean(det)) if det else None,
                })
        # Part T (D5, D20)
        tb_list = by_tb.get(vid, [])
        if tb_list:
            for b in DEFAULT_BUDGETS:
                for zone_lbl, skey in (("D5", "summary_d5"), ("D20", "summary_d20")):
                    g_tb = defaultdict(list)
                    for u in tb_list:
                        br = u["meta"]["budgets"].get(str(b), {})
                        for ck, cval in br.get(skey, {}).items():
                            mod, ks = ck.split("_k")
                            g_tb[(mod, int(ks))].append(cval)
                    for (mod, k), items in sorted(g_tb.items()):
                        det = [float(it["mean_detour_km"]) for it in items if it.get("mean_detour_km") is not None]
                        all_conn_rows.append({
                            "part": "T",
                            "arm": arm_r,
                            "variant_id": vid,
                            "scenario_or_zone": zone_lbl,
                            "model_or_param": mod,
                            "square_side_cells": 21,
                            "k": k,
                            "budget_km": int(b),
                            "reachable_share": float(np.mean([float(it["reachable_share"]) for it in items])),
                            "all_connected_share": float(np.mean([float(it["all_connected_share"]) for it in items])),
                            "mean_detour_km": float(np.mean(det)) if det else None,
                        })
    return cost_rows, all_conn_rows


def _load_cached_units(folder: Path, arm_vids: list[tuple[str, int | str]], parse_fn) -> list[dict]:
    out = []
    seen = set()
    for vid, sd in arm_vids:
        if (vid, sd) in seen:
            continue
        seen.add((vid, sd))
        p = folder / f"{vid}_{_seed_tag(sd)}.npz"
        if not p.is_file():
            raise RuntimeError(f"Missing required cached unit for --report-only: {p}")
        out.append(_load_unit(p, parse_fn))
    return out


def _choose_informative_trial(surface: Surface, ag_edges: set, centres_mat: np.ndarray, side: int) -> dict:
    """Pick first trial index hitting >= 1 AG chain (for illustrative fig20)."""
    roads = RoadGraph(surface, Network(set(ag_edges), set(surface.nodes)))
    half = (side - 1) // 2
    for t in range(min(centres_mat.shape[0], 200)):
        row = centres_mat[t]
        hit = False
        for c in row:
            r0, c0 = divmod(int(c), surface.w)
            for rr in range(max(0, r0 - half), min(surface.h, r0 + half + 1)):
                for cc in range(max(0, c0 - half), min(surface.w, c0 + half + 1)):
                    if roads.cell_roads.get(rr * surface.w + cc):
                        hit = True
                        break
                if hit:
                    break
            if hit:
                break
        if hit:
            return {"centres": row.tolist(), "square_side": side}
    return {"centres": centres_mat[0].tolist(), "square_side": side}


def run_v5(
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
    proto_info = verify_v5_protocol_lock(repo_root, smoke=smoke)
    if check_only:
        print(
            f"v5 protocol check OK: {proto_info['protocol_path']} "
            f"sha256={proto_info['protocol_sha256']} commit={proto_info['git_commit']} tag={proto_info['git_tag']}",
            flush=True,
        )
        return 0

    if report_only and fresh:
        raise ValueError("--report-only cannot be combined with --fresh")

    results_dir = repo_root / ("results/v5_smoke" if smoke else "results/v5")
    v4_dir = repo_root / "results/v4"
    paper_dir = (results_dir / "paper") if smoke else (repo_root / "paper")
    if fresh:
        shutil.rmtree(results_dir / "cache", ignore_errors=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "errors").mkdir(parents=True, exist_ok=True)
    log_path = results_dir / "run_v5.log"

    cfg = Config(config_path)
    prep = Prepared(cfg)
    surf = Surface(prep)
    _, ref = reference_paths(surf, cfg.file("prepared") / "path_cache")
    hull_m = station_hull_distance(surf, surf.allowed)

    proto = proto_info["protocol"]
    provenance = {
        "profile": "smoke" if smoke else profile,
        "git_commit": proto_info["git_commit"],
        "protocol_sha256": proto_info["protocol_sha256"],
    }
    draws = int(proto["smoke"]["bootstrap_draws"] if smoke else PROFILES_V5[profile]["bootstrap_draws"])
    b_seeds = list(SMOKE_S_NETWORK_SEEDS if smoke else PROFILES_V5[profile]["network_seeds"])
    ta_seeds = list(SMOKE_TA_NETWORK_SEEDS if smoke else PROFILES_V5[profile]["ta_seeds"])
    tb_trials = int(proto["smoke"]["trials"] if smoke else PROFILES_V5[profile]["tb_trials"])
    k_eq_vals = (int(proto["part_t"]["stage_tb"]["k_eq"]["3"]), int(proto["part_t"]["stage_tb"]["k_eq"]["10"]))
    d20_k_values = list(proto["part_t"]["stage_tb"]["d20_k_values"])
    tero_variants = build_tero_grid(smoke=smoke)
    all_tero_variants = build_tero_grid(smoke=False)
    tero_by_id = {v["variant_id"]: v for v in all_tero_variants}
    v4_var_lu = {v.variant_id: v for v in build_a1_grid(smoke=False)}

    n_workers = workers if workers is not None else max(1, (os.cpu_count() or 2) - 1)
    centre_files = _ensure_all_centres(surf, hull_m, results_dir, v4_dir, proto, profile, smoke=smoke)
    run_stages = {"report"} if (report_only or stage == "report") else ({"S", "TA", "TB", "STR", "report"} if stage == "all" else {stage})

    _log(log_path, f"=== paper_v5 start profile={provenance['profile']} stage={stage} report_only={report_only} smoke={smoke} workers={n_workers} sha={provenance['protocol_sha256'][:12]} ===")
    t_all = perf_counter()

    _warmup(surf)
    _init_worker(str(config_path), str(results_dir), str(v4_dir), centre_files)

    geometry_info = compute_geometry_v5(surf, ref_matrix=ref)
    write_json_lf(results_dir / "geometry_v5.json", {**provenance, **geometry_info})

    # Verify S.0 v4 design parity before running Part S (skipped in 2-seed smoke)
    if ("S" in run_stages) and not smoke:
        _verify_s0_against_v4_costs(repo_root, surf, log_path)

    pool = (
        ProcessPoolExecutor(
            max_workers=n_workers,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=_init_worker,
            initargs=(str(config_path), str(results_dir), str(v4_dir), centre_files),
        )
        if n_workers > 1
        else None
    )

    t_completed = True
    t_error_msg = ""

    try:
        arm_to_vid = {**PG_ARMS_V5, **{c: c for c in CONTROLS_V5}}
        s_v4_specs: list[tuple[str, str, int | str]] = [(c, c, "") for c in CONTROLS_V5] + [
            ("PG", PG_ARMS_V5[role], sd)
            for role in ("PG_sel", "PG_v3", "PG_default")
            for sd in b_seeds
        ]

        # ------------------------------------------------------------------
        # STAGE S (existing v4 networks on scenarios S1-S3)
        # ------------------------------------------------------------------
        s_units: list[dict] = []
        s_folder = results_dir / "cache" / "stage_s"
        if "S" in run_stages:
            t_s = perf_counter()
            s_jobs = [
                {
                    "arm_method": am,
                    "variant_id": vid,
                    "seed": sd,
                    "allow_v4_ro": not smoke,
                    "pg_variant": asdict(v4_var_lu[vid]) if am == "PG" and vid in v4_var_lu else None,
                }
                for am, vid, sd in s_v4_specs
            ]
            s_units = _run_pool_eta(pool, _worker_part_s_unit, s_jobs, "Part S eval", log_path)
            for u in s_units:
                for msg in u["meta"].get("rebuilt", []):
                    _log(log_path, f"[Part S] {msg}")
            _log(log_path, f"[Part S] unit evaluation finished in {perf_counter() - t_s:.1f}s")
        elif report_only or ("report" in run_stages) or all((s_folder / f"{vid}_{_seed_tag(sd)}.npz").is_file() for _, vid, sd in s_v4_specs):
            s_units = _load_cached_units(s_folder, [(v, s) for _, v, s in s_v4_specs], _parse_s_key)

        # Save initial Part S artifacts immediately so Part S is never lost even if Part T fails
        def _build_compact_s(u_list: list[dict]) -> tuple[dict, str]:
            cm: dict = defaultdict(list)
            fp_items = []
            for u in u_list:
                vid = u["meta"]["variant_id"]
                fp_items.append(f"{vid}:{u['meta']['seed']}")
                for (b, scen, mp, side, cuts), tr in u["compact"].items():
                    cm[(vid, int(b), scen, mp, int(side), int(cuts))].append(tr)
            return cm, hashlib.sha256(",".join(sorted(fp_items)).encode()).hexdigest()

        base_arm_seq = [("PG_sel", PG_ARMS_V5["PG_sel"]), ("PG_v3", PG_ARMS_V5["PG_v3"]), ("PG_default", PG_ARMS_V5["PG_default"]), ("AG", "AG"), ("AD", "AD"), ("MG", "MG"), ("TO", "TO")]
        s_rows, s_fam_summary, cost_rows, all_conn_rows = [], {}, [], []
        if s_units:
            compact_s, fp_s = _build_compact_s(s_units)
            s_rows, s_fam_summary = evaluate_part_s_bootstrap(
                compact_s, arm_to_vid, include_tr_arms=[], draws=draws,
                cache_path=results_dir / "cache" / "bootstrap_part_s_initial.json", fingerprint=fp_s, pool=pool,
            )
            cost_rows, all_conn_rows = _collect_costs_and_all_connected(s_units, [], base_arm_seq)
            summary_v5 = {"part_s_families": s_fam_summary, "part_t_families": {}, "t_completed": False}
            _persist_tables_partial(results_dir, provenance, s_rows, summary_v5, cost_rows, all_conn_rows)

        # ------------------------------------------------------------------
        # STAGE TA (Tero tuning 12 variants x 10 seeds)
        # ------------------------------------------------------------------
        exp_tero_rows: list[dict] = []
        selection_tero: dict | None = None
        if "TA" in run_stages:
            t_ta = perf_counter()
            try:
                # Run unique (mu, I0, seed) trajectories once across workers
                uniq_traj = sorted({(v["mu"], v["I0"], int(sd)) for v in tero_variants for sd in ta_seeds})
                _run_pool_eta(pool, _worker_tero_sim, uniq_traj, "Stage TA Tero sims", log_path)

                ta_jobs = []
                if smoke or not (v4_dir / "cache" / "stage_a" / "AG_det.npz").is_file():
                    ta_jobs.append({"arm_type": "AG", "variant_id": "AG", "seed": "", "allow_v4_ro": False})
                for var in tero_variants:
                    for sd in ta_seeds:
                        ta_jobs.append({"arm_type": "TR", "variant_id": var["variant_id"], "seed": sd, "tero_params": var, "allow_v4_ro": False})
                ta_units = _run_pool_eta(pool, _worker_ta_eval_unit, ta_jobs, "Stage TA eval", log_path)
                exp_tero_rows, selection_tero = _aggregate_ta(ta_units, tero_variants, v4_dir, len(ta_seeds), smoke=smoke)
                write_csv_rows(
                    results_dir / "exploration_tero.csv",
                    [
                        "arm_type", "variant_id", "mu", "I0", "alpha", "score5_pp", "score20_pp", "min_score_pp",
                        "admissible", "own_pool_all_feasible", "trip_within_1_10_ag", "out_of_reach_d20_all_le_1pct",
                        "stations_all_connected", "stations_connected_share", "max_out_of_reach_d20_pct",
                        "mean_out_of_reach_d5_pct", "mean_out_of_reach_d20_pct", "mean_trip_km",
                        "mean_exposure_d5", "mean_exposure_d20", "guide_length_km",
                        "mean_steps", "converged_runs", "mean_active_edges", "mean_cycles",
                    ],
                    exp_tero_rows,
                    provenance,
                )
                write_json_lf(results_dir / "selection_tero.json", {**provenance, **selection_tero})
                _log(
                    log_path,
                    f"[Stage TA] complete in {perf_counter() - t_ta:.1f}s: "
                    f"TR_sel={selection_tero['role_to_variant']['TR_sel']} TR_bal={selection_tero['role_to_variant']['TR_bal']} "
                    f"admissible={selection_tero['admissible_count']}/{selection_tero['total_tero_variants']}",
                )
            except Exception as exc:
                t_completed = False
                t_error_msg = f"Stage TA failed: {exc}"
                tb = traceback.format_exc()
                (results_dir / "errors" / "TA.txt").write_text(tb, encoding="utf-8")
                _log(log_path, f"[Stage TA] FAILED:\n{tb}")
        elif any(x in run_stages for x in ("TB", "STR", "report")):
            sel_p = results_dir / "selection_tero.json"
            if report_only and sel_p.is_file():
                selection_tero = json.loads(sel_p.read_text(encoding="utf-8"))
                exp_tero_rows = read_csv_typed(
                    results_dir / "exploration_tero.csv",
                    float_cols=(
                        "mu", "I0", "alpha", "score5_pp", "score20_pp", "min_score_pp",
                        "stations_connected_share", "mean_trip_km", "guide_length_km",
                        "mean_active_edges", "mean_cycles",
                    ),
                    bool_cols=("admissible", "stations_all_connected"),
                )
            elif sel_p.is_file():
                selection_tero = json.loads(sel_p.read_text(encoding="utf-8"))
            else:
                ta_specs = ([] if (not smoke and (v4_dir / "cache" / "stage_a" / "AG_det.npz").is_file()) else [("AG", "")]) + [
                    (v["variant_id"], sd) for v in tero_variants for sd in ta_seeds
                ]
                try:
                    ta_units = _load_cached_units(results_dir / "cache" / "stage_ta", ta_specs, _parse_t_key)
                    exp_tero_rows, selection_tero = _aggregate_ta(ta_units, tero_variants, v4_dir, len(ta_seeds), smoke=smoke)
                except Exception as exc:
                    if stage == "report" or report_only:
                        t_completed = False
                        t_error_msg = f"Stage TA data unavailable: {exc}"
                    else:
                        raise

        # ------------------------------------------------------------------
        # STAGE TB (Tero confirmation D5 & D20)
        # ------------------------------------------------------------------
        tb_units: list[dict] = []
        t_rows: list[dict] = []
        t_fam_summary: dict = {}
        t_t2_verdict = "--"
        if selection_tero is not None and ("TB" in run_stages):
            t_tb = perf_counter()
            try:
                uniq_tr = list(selection_tero["unique_variant_ids"])
                uniq_tb_traj = sorted({(tero_by_id[vid]["mu"], tero_by_id[vid]["I0"], int(sd)) for vid in uniq_tr for sd in b_seeds})
                _run_pool_eta(pool, _worker_tero_sim, uniq_tb_traj, "Stage TB Tero sims", log_path)

                tb_tr_jobs = [
                    {
                        "arm_type": "TR",
                        "variant_id": vid,
                        "seed": sd,
                        "d20_k_values": d20_k_values,
                        "tero_params": tero_by_id[vid],
                        "allow_v4_ro": False,
                    }
                    for vid in uniq_tr
                    for sd in b_seeds
                ]
                tb_tr_units = _run_pool_eta(pool, _worker_tb_eval_unit, tb_tr_jobs, "Stage TB Tero eval", log_path)
                v4_tb_units = _load_v4_tb_units_ro(v4_dir, results_dir, surf, arm_to_vid, b_seeds, tb_trials, d20_k_values, smoke, log_path, pool)
                tb_units = tb_tr_units + v4_tb_units
                _log(log_path, f"[Stage TB] eval complete in {perf_counter() - t_tb:.1f}s")
            except Exception as exc:
                t_completed = False
                t_error_msg = f"Stage TB failed: {exc}"
                tb = traceback.format_exc()
                (results_dir / "errors" / "TB.txt").write_text(tb, encoding="utf-8")
                _log(log_path, f"[Stage TB] FAILED:\n{tb}")
        elif selection_tero is not None and t_completed and any(x in run_stages for x in ("STR", "report")):
            uniq_tr = list(selection_tero["unique_variant_ids"])
            try:
                tb_tr_units = _load_cached_units(results_dir / "cache" / "stage_tb", [(vid, sd) for vid in uniq_tr for sd in b_seeds], _parse_t_key)
                v4_tb_units = _load_v4_tb_units_ro(v4_dir, results_dir, surf, arm_to_vid, b_seeds, tb_trials, d20_k_values, smoke, log_path, pool)
                tb_units = tb_tr_units + v4_tb_units
            except Exception as exc:
                if stage == "report" or report_only:
                    t_completed = False
                    t_error_msg = f"Stage TB cache missing: {exc}"
                else:
                    raise

        if tb_units and selection_tero is not None and t_completed:
            cm_tb = defaultdict(list)
            fp_tb_items = []
            for u in tb_units:
                vid = u["meta"]["variant_id"]
                fp_tb_items.append(f"{vid}:{u['meta']['seed']}")
                for (b, zone, mod, cuts), tr in u["compact"].items():
                    cm_tb[(vid, int(b), zone, mod, int(cuts))].append(tr)
            fp_tb = hashlib.sha256(",".join(sorted(fp_tb_items)).encode()).hexdigest()
            t_rows, t_full_sum = evaluate_part_t_bootstrap(
                cm_tb,
                selection_tero["role_to_variant"],
                PG_ARMS_V5,
                k_eq_vals,
                draws=draws,
                cache_path=results_dir / "cache" / "bootstrap_tb.json",
                fingerprint=fp_tb,
                pool=pool,
            )
            t_fam_summary = {k: v for k, v in t_full_sum.items() if k != "T2_verdict"}
            t_t2_verdict = t_full_sum["T2_verdict"]

        # ------------------------------------------------------------------
        # STAGE S_TR (run TR_sel & TR_bal on Part S scenarios S1-S3)
        # ------------------------------------------------------------------
        s_tr_units: list[dict] = []
        include_tr_s: list[str] = []
        if selection_tero is not None and t_completed and ("STR" in run_stages):
            t_str = perf_counter()
            try:
                uniq_tr = list(selection_tero["unique_variant_ids"])
                str_jobs = [
                    {
                        "arm_method": "TR",
                        "variant_id": vid,
                        "seed": sd,
                        "allow_v4_ro": False,
                        "tero_params": tero_by_id[vid],
                    }
                    for vid in uniq_tr
                    for sd in b_seeds
                ]
                s_tr_units = _run_pool_eta(pool, _worker_part_s_unit, str_jobs, "Stage S_TR eval", log_path)
                include_tr_s = ["TR_sel", "TR_bal"]
                arm_to_vid.update(selection_tero["role_to_variant"])
                _log(log_path, f"[Stage S_TR] complete in {perf_counter() - t_str:.1f}s")
            except Exception as exc:
                t_completed = False
                t_error_msg = f"Stage S_TR failed: {exc}"
                tb = traceback.format_exc()
                (results_dir / "errors" / "S_TR.txt").write_text(tb, encoding="utf-8")
                _log(log_path, f"[Stage S_TR] FAILED:\n{tb}")
        elif selection_tero is not None and t_completed and ("report" in run_stages):
            uniq_tr = list(selection_tero["unique_variant_ids"])
            try:
                s_tr_units = _load_cached_units(results_dir / "cache" / "stage_s", [(vid, sd) for vid in uniq_tr for sd in b_seeds], _parse_s_key)
                include_tr_s = ["TR_sel", "TR_bal"]
                arm_to_vid.update(selection_tero["role_to_variant"])
            except Exception as exc:
                if stage == "report" or report_only:
                    t_completed = False
                    t_error_msg = f"Stage S_TR cache missing: {exc}"

        # Final combined bootstrap & outputs
        all_s_units = s_units + s_tr_units
        if all_s_units:
            compact_s_all, fp_s_all = _build_compact_s(all_s_units)
            s_rows, s_fam_summary = evaluate_part_s_bootstrap(
                compact_s_all, arm_to_vid, include_tr_arms=include_tr_s, draws=draws,
                cache_path=results_dir / "cache" / "bootstrap_part_s_full.json", fingerprint=fp_s_all, pool=pool,
            )

        full_arm_seq = list(base_arm_seq)
        if selection_tero is not None and t_completed:
            tr_r2v = selection_tero["role_to_variant"]
            full_arm_seq = [("PG_sel", PG_ARMS_V5["PG_sel"]), ("PG_v3", PG_ARMS_V5["PG_v3"]), ("PG_default", PG_ARMS_V5["PG_default"]), ("TR_sel", tr_r2v["TR_sel"]), ("TR_bal", tr_r2v["TR_bal"]), ("AG", "AG"), ("AD", "AD"), ("MG", "MG"), ("TO", "TO")]

        all_tests = s_rows + t_rows
        cost_rows, all_conn_rows = _collect_costs_and_all_connected(all_s_units, tb_units, full_arm_seq)
        summary_v5 = {
            "part_s_families": s_fam_summary,
            "part_t_families": t_fam_summary,
            "part_t_t2_verdict": t_t2_verdict,
            "t_completed": bool(t_completed and (selection_tero is not None if any(x in run_stages for x in ("TA", "TB", "STR")) else True)),
            "t_error": t_error_msg,
        }
        _persist_tables_partial(results_dir, provenance, all_tests, summary_v5, cost_rows, all_conn_rows)

        if "report" in run_stages:
            t_rep = perf_counter()
            rep_seed = b_seeds[0]
            sample_nets: dict[str, set] = {}
            tero_guide_sample: set | None = None
            tero_guide_meta: dict | None = None

            def _edges_550(am: str, vid: str, sd: int | str) -> set | None:
                ro_p, rw_p = _design_paths_ro_and_rw(results_dir, v4_dir, vid, sd, allow_v4_ro=not smoke and am != "TR")
                for cp in (ro_p, rw_p):
                    if cp is not None and cp.is_file():
                        with np.load(cp, allow_pickle=False) as dnpz:
                            if "edges_b550" in dnpz.files:
                                return set(map(tuple, dnpz["edges_b550"].tolist()))
                return None

            sample_nets["AG"] = _edges_550("AG", "AG", "") or set()
            if (e_pg3 := _edges_550("PG", PG_ARMS_V5["PG_v3"], rep_seed)):
                sample_nets["PG_v3"] = e_pg3
            if selection_tero is not None:
                tr_vid = selection_tero["role_to_variant"]["TR_sel"]
                if (e_tr := _edges_550("TR", tr_vid, rep_seed)):
                    sample_nets["TR_sel"] = e_tr
                tp = tero_by_id[tr_vid]
                sp = _tero_sim_path(results_dir, float(tp["mu"]), float(tp["I0"]), int(rep_seed))
                if sp.is_file():
                    graph = _get_worker_tero_graph()
                    with np.load(sp, allow_pickle=False) as dnpz:
                        d_vec = dnpz["D_bar"] if "D_bar" in dnpz.files else dnpz["D"]
                        alpha = float(tp["alpha"])
                        tero_guide_sample = extract_tero_guide_edges(graph, d_vec, alpha)
                        tero_guide_meta = {
                            "alpha": alpha,
                            "variant_id": tr_vid,
                            **analyze_tero_guide_subgraph(graph, d_vec, alpha),
                        }

            ex_trials = {}
            if sample_nets.get("AG"):
                with np.load(centre_files["s1_s21"], allow_pickle=False) as n1:
                    ex_trials["S1"] = _choose_informative_trial(surf, sample_nets["AG"], n1["L2500"][:, :10], 21)
                with np.load(centre_files["s2"], allow_pickle=False) as n2:
                    ex_trials["S2"] = _choose_informative_trial(surf, sample_nets["AG"], n2["T"][:, :9], 21)
                with np.load(centre_files["s3"], allow_pickle=False) as n3:
                    ex_trials["S3"] = _choose_informative_trial(surf, sample_nets["AG"], n3["T"][:, :18], 7)

            generate_v5_reports(
                results_dir=results_dir,
                paper_dir=paper_dir,
                surface=surf,
                protocol_info=proto_info,
                profile_name=provenance["profile"],
                summary_v5=summary_v5,
                test_rows=all_tests,
                exp_tero_rows=exp_tero_rows,
                selection_tero=selection_tero,
                cost_rows=cost_rows,
                all_conn_rows=all_conn_rows,
                geometry_info=geometry_info,
                sample_nets_550=sample_nets,
                tero_guide_sample=tero_guide_sample,
                tero_guide_meta=tero_guide_meta,
                example_trials=ex_trials,
                seed_label=str(rep_seed),
            )
            _log(log_path, f"[Report] complete in {perf_counter() - t_rep:.1f}s ({paper_dir})")

        if not t_completed:
            _log(log_path, f"ERROR: часть T не завершена ({t_error_msg}); результаты части S и доступный отчёт сохранены.")
            return 1

        _log(log_path, f"=== paper_v5 DONE total_s={perf_counter() - t_all:.1f}s ===")
        return 0
    finally:
        if pool is not None:
            pool.shutdown(wait=True)


def _persist_tables_partial(
    results_dir: Path,
    provenance: dict,
    test_rows: list[dict],
    summary_v5: dict,
    cost_rows: list[dict],
    all_conn_rows: list[dict],
) -> None:
    tests_path = results_dir / "tests_v5.csv"
    write_csv_rows(
        tests_path,
        [
            "family", "part", "arm", "variant_id", "control", "scenario_or_zone", "model_or_param",
            "square_side_cells", "k", "budget_km", "metric",
            "pg_or_tr_mean", "control_mean", "difference_pp", "lower_95_pp", "upper_95_pp",
            "lower_90_pp", "upper_90_pp", "ci_95", "p_value", "p_holm",
            "significant_05", "non_inferior", "rel_loss_reduction", "trials", "seeds",
        ],
        test_rows,
        provenance,
    )
    assert_v5_summary_matches_csv(tests_path, summary_v5)
    write_json_lf(results_dir / "summary_v5.json", {**provenance, **summary_v5})
    write_csv_rows(
        results_dir / "costs_v5.csv",
        [
            "budget_km", "arm", "variant_id", "n_seeds", "mean_tl_km", "ring_share_pct",
            "intact_mean_trip_km", "trip_diff_vs_ag_pct", "weighted_energy_kWh", "energy_diff_vs_ag_pct",
            "out_of_reach_d5_pct", "out_of_reach_d20_pct", "exposure_d5", "exposure_d20",
            "guide_length_km", "active_edges", "cycles", "stations_connected_share",
        ],
        cost_rows,
        provenance,
    )
    write_csv_rows(
        results_dir / "all_connected_v5.csv",
        [
            "part", "arm", "variant_id", "scenario_or_zone", "model_or_param",
            "square_side_cells", "k", "budget_km", "reachable_share", "all_connected_share", "mean_detour_km",
        ],
        all_conn_rows,
        provenance,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run or verify paper_v5 exploratory pipeline (Part S + Part T).")
    parser.add_argument("--config", default="config.yml")
    parser.add_argument("--stage", choices=["S", "TA", "TB", "STR", "report", "all"], default="all")
    parser.add_argument("--profile", choices=["full", "fast"], default="full")
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--fresh", action="store_true")
    args = parser.parse_args(argv)
    return run_v5(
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
