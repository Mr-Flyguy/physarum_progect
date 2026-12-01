"""Preregistered protocol, profiles, seed sets, Tero grid constants, and lock checks for paper_v5."""

from __future__ import annotations

import itertools
import json
from pathlib import Path
import subprocess

from scripts.paper_v3.protocol import (
    BOOTSTRAP_DRAWS_FULL,
    BOOTSTRAP_DRAWS_SMOKE,
    CONSTRUCTION_RULES,
    DEFAULT_BUDGETS,
    H2_MARGIN_PP,
    TIE_BAND_PP,
    TRIP_LIMIT_RATIO,
    TUNING_SEEDS,
    C1_AREA_SEEDS,
    C1_SEEDS,
    C2_AREA_SEEDS,
    C2_SEEDS,
    TUNING_AREA_SEEDS,
    default_pg_variant,
)
from scripts.paper_v4.protocol_v4 import (
    AD_V4_PARAMS,
    D5_RADIUS_M,
    D20_RADIUS_M,
    MODELS,
    OUT_OF_REACH_BUFFER_M,
    OUT_OF_REACH_MAX_PCT,
    PG_V3_VARIANT_ID,
    STAGE_A_D5_AREA_SEEDS,
    STAGE_A_D20_AREA_SEEDS,
    STAGE_A_SEEDS,
    STAGE_A_TRIALS,
    STAGE_B_D5_AREA_SEEDS,
    STAGE_B_D20_AREA_SEEDS,
    STAGE_B_SEEDS_FAST,
    STAGE_B_SEEDS_FULL,
    sha256_lf_bytes,
)

V5_TAG = "v5.1-prereg"
PROTOCOL_VERSION_V5 = "5.1"
PROTOCOL_REL_PATH = "scripts/paper_v5/protocol_v5.json"

PG_SEL_VARIANT_ID = "pg_s350_m10k_f10k_n0.3_p0.6_r3000"
PG_ARMS_V5 = {
    "PG_sel": PG_SEL_VARIANT_ID,
    "PG_v3": PG_V3_VARIANT_ID,
    "PG_default": default_pg_variant().variant_id,
}
CONTROLS_V5 = ("AG", "AD", "MG", "TO")

# Part S hazard parameters and seeds
S1_LAMBDAS_M = [1000, 2500, 5000]
S1_SQUARES = [7, 21]
S1_K = [3, 10]
S1_AREA_SEEDS = {1000: 51001, 2500: 51002, 5000: 51003}

S2_SIGMA_M = 3000.0
S2_SQUARES = [7, 21]
S2_EVENTS = [1, 3]  # k = 3 * E -> 3, 9
S2_AREA_SEEDS = {"U": 52001, "T": 52002, "R": 52003}

S3_SEGMENT_M = 10000.0
S3_SQUARE_SIDE = 7
S3_SEG_SQUARES = 6
S3_EVENTS = [1, 3]  # k = 6 * E -> 6, 18
S3_AREA_SEEDS = {"U": 53001, "T": 53002, "R": 53003}

# Smoke-only non-overlapping seeds
SMOKE_S_NETWORK_SEEDS = [20010, 20011]
SMOKE_TA_NETWORK_SEEDS = [20000, 20001]
SMOKE_S1_AREA_SEEDS = {1000: 88501, 2500: 88502, 5000: 88503}
SMOKE_S2_AREA_SEEDS = {"U": 88511, "T": 88512, "R": 88513}
SMOKE_S3_AREA_SEEDS = {"U": 88521, "T": 88522, "R": 88523}
SMOKE_TB_D5_AREA_SEEDS = {"U": 88531, "T": 88532, "R": 88533}
SMOKE_TB_D20_AREA_SEEDS = {"U": 88541, "T": 88542, "R": 88543}

# Tero (Part T) physics & variant grid (v5.1 pre-run update before full run)
TERO_STRIDE_CELLS = 12  # Connected coarse grid gives 5,155 nodes (<= 15,000), spacing 2,880 m (< r_pool 3000 m)
TERO_DT = 0.05
TERO_STEPS = 3000
TERO_CONVERGE_TOL = 1e-5
TERO_MU_VALUES = [1.0, 1.5, 2.0]
TERO_I0_VALUES = [2.0, 5.0]
TERO_ALPHA_VALUES = [0.05, 0.15]
TERO_FALLBACK = {"variant_id": "tr_mu1.5_i5_a0.05", "mu": 1.5, "I0": 5.0, "alpha": 0.05}

V5_BOOTSTRAP_SEED = 950123

PROFILES_V5 = {
    "full": {
        "network_seeds": list(STAGE_B_SEEDS_FULL),
        "s_trials": 4096,
        "ta_seeds": list(STAGE_A_SEEDS),
        "ta_trials": STAGE_A_TRIALS,
        "tb_trials": 8192,
        "bootstrap_draws": BOOTSTRAP_DRAWS_FULL,
    },
    "fast": {
        "network_seeds": list(STAGE_B_SEEDS_FAST),
        "s_trials": 2048,
        "ta_seeds": list(STAGE_A_SEEDS),
        "ta_trials": STAGE_A_TRIALS,
        "tb_trials": 4096,
        "bootstrap_draws": BOOTSTRAP_DRAWS_FULL,
    },
}


def build_tero_grid(smoke: bool = False) -> list[dict]:
    """Build 12 Tero variants (3 mu x 2 I0 x 2 alpha) or 2 smoke variants."""
    variants = []
    for mu, i0, alpha in itertools.product(TERO_MU_VALUES, TERO_I0_VALUES, TERO_ALPHA_VALUES):
        i0_str = f"{i0:g}"
        vid = f"tr_mu{mu:g}_i{i0_str}_a{alpha:g}"
        variants.append({
            "variant_id": vid,
            "mu": float(mu),
            "I0": float(i0),
            "alpha": float(alpha),
        })
    assert len(variants) == 12
    if not smoke:
        return variants
    # Two distinct admissible-candidate settings in smoke exercising both I0 and both alpha values
    return [
        v for v in variants
        if v["variant_id"] in ("tr_mu1_i2_a0.05", "tr_mu1_i5_a0.15")
    ]


def verify_v5_seed_disjointness(smoke: bool = False) -> None:
    """Assert S1/S2/S3, v4/v5 tuning, and confirmation seeds remain disjoint where required."""
    s_all = set(S1_AREA_SEEDS.values()) | set(S2_AREA_SEEDS.values()) | set(S3_AREA_SEEDS.values())
    v4_area = (
        set(STAGE_A_D5_AREA_SEEDS.values())
        | set(STAGE_A_D20_AREA_SEEDS.values())
        | set(STAGE_B_D5_AREA_SEEDS.values())
        | set(STAGE_B_D20_AREA_SEEDS.values())
    )
    v3_area = set(TUNING_AREA_SEEDS.values()) | set(C1_AREA_SEEDS.values()) | set(C2_AREA_SEEDS.values())
    assert s_all.isdisjoint(v4_area), "Part S area seeds overlap v4 area seeds"
    assert s_all.isdisjoint(v3_area), "Part S area seeds overlap v3 area seeds"
    assert len(s_all) == 9, "Duplicate Part S area seeds"

    if smoke:
        smoke_nets = set(SMOKE_TA_NETWORK_SEEDS) | set(SMOKE_S_NETWORK_SEEDS)
        assert smoke_nets.isdisjoint(set(STAGE_B_SEEDS_FULL) | set(C1_SEEDS) | set(C2_SEEDS))
        smoke_area = (
            set(SMOKE_S1_AREA_SEEDS.values())
            | set(SMOKE_S2_AREA_SEEDS.values())
            | set(SMOKE_S3_AREA_SEEDS.values())
            | set(SMOKE_TB_D5_AREA_SEEDS.values())
            | set(SMOKE_TB_D20_AREA_SEEDS.values())
        )
        assert smoke_area.isdisjoint(s_all | v4_area | v3_area)


def build_protocol_v5_dict(surface=None) -> dict:
    """Construct complete frozen protocol_v5 dictionary."""
    from scripts.paper_v4.protocol_v4 import compute_domain_density_params
    from scripts.paper_v5.tero import build_tero_coarse_graph

    verify_v5_seed_disjointness(smoke=True)
    if surface is None:
        from lunar.network import Surface
        from lunar.surface import Config, Prepared

        cfg = Config(Path("config.yml"))
        surface = Surface(Prepared(cfg))
    density = compute_domain_density_params(surface)
    tero_graph = build_tero_coarse_graph(surface, stride=TERO_STRIDE_CELLS)
    return {
        "schema_version": PROTOCOL_VERSION_V5,
        "protocol_version": PROTOCOL_VERSION_V5,
        "status": "exploratory_preregistered",
        "exploratory_origin_disclosure": (
            "paper_v5 is an exploratory study designed after inspecting paper_v3 and paper_v4 results: "
            "v4 confirmed PG_v3 outperformed AG in 10/12 D5 cells (<=5 km hull belt) while AG outperformed PG "
            "across all 12 D20 cells (<=20 km)."
        ),
        "part_t_revision_v5_1": {
            "version": PROTOCOL_VERSION_V5,
            "previous_tag": "v5-prereg",
            "tag": V5_TAG,
            "modified_before_full_run": True,
            "existing_v5_results": False,
            "reason": (
                "Pre-run diagnostic on seed 20000 (coarse stride=12) showed I0 in {1, 2} with last-step D > d_th "
                "(0.1, 0.3) produced near-tree (47-62 edges at D_th=0.1) or near-empty (3-10 edges at D_th=0.3) "
                "Tero subgraphs because f(Q) did not saturate and D fluctuated under random terminal switching."
            ),
            "changes": [
                "Average conductance D_bar over the last third of steps (steps 2001-3000).",
                "Replace fixed absolute threshold D_th with relative threshold D_bar >= alpha * max(D_bar), alpha in {0.05, 0.15}.",
                "Increase flow magnitude grid from I0 in {1, 2} to I0 in {2, 5} (with mu in {1.0, 1.5, 2.0}).",
                "Require active Tero coarse subgraph to link all 6 stations into a single connected component across all TA seeds.",
                "Update fallback Tero variant to mu=1.5, I0=5, alpha=0.05 (tr_mu1.5_i5_a0.05).",
                "Add guiding length (km), active edges, independent cycles (E - V + C), and station-connected seed share telemetry.",
            ],
        },
        "profiles": PROFILES_V5,
        "part_s": {
            "arms": PG_ARMS_V5,
            "controls": list(CONTROLS_V5),
            "ad_fixed": AD_V4_PARAMS,
            "plus_from_part_t": ["TR_sel", "TR_bal"],
            "budgets_km": list(DEFAULT_BUDGETS),
            "s1_near_station": {
                "lambdas_m": S1_LAMBDAS_M,
                "pool_max_dist_formula": "d_st <= 6 * lambda and station squares protected per square_side",
                "weight_formula": "exp(-d_st / lambda)",
                "square_sides": S1_SQUARES,
                "k": S1_K,
                "area_seeds": {str(k): v for k, v in S1_AREA_SEEDS.items()},
                "cells_per_arm": 24,
            },
            "s2_clustered": {
                "parent_pool": "D20 with U/T/R weights",
                "children_per_parent": 2,
                "offset_distribution": f"N(0, sigma={S2_SIGMA_M} m) per axis, clipped to map",
                "events": S2_EVENTS,
                "k_values": [3 * e for e in S2_EVENTS],
                "square_sides": S2_SQUARES,
                "area_seeds": S2_AREA_SEEDS,
                "cells_per_arm": 24,
            },
            "s3_elongated": {
                "midpoint_pool": "D20 with U/T/R weights",
                "segment_length_m": S3_SEGMENT_M,
                "orientation": "Uniform(0, pi)",
                "squares_per_event": S3_SEG_SQUARES,
                "square_side_cells": S3_SQUARE_SIDE,
                "events": S3_EVENTS,
                "k_values": [S3_SEG_SQUARES * e for e in S3_EVENTS],
                "area_seeds": S3_AREA_SEEDS,
                "cells_per_arm": 12,
            },
            "families": {
                "confirmatory_arms": ["PG_v3", "PG_sel", "TR_sel"],
                "scenarios": ["S1", "S2", "S3"],
                "control": "AG",
                "adjustment": "holm_within_family",
                "verdict_rule": {
                    "advantage_arm": ">= 2/3 cells Holm p<0.05 positive and 0 negative",
                    "advantage_ag": ">= 2/3 cells Holm p<0.05 negative and 0 positive",
                    "mixed": "otherwise",
                },
            },
            "descriptive_arms": ["PG_default", "TR_bal"],
            "descriptive_controls": ["AD", "MG", "TO"],
            "secondary_metrics": ["all_connected_share", "mean_detour_km"],
        },
        "part_t": {
            "coarse_grid": {
                "stride_cells": TERO_STRIDE_CELLS,
                "spacing_m": float(TERO_STRIDE_CELLS * surface.cell),
                "connectivity": 8,
                "connected_nodes": int(tero_graph["n_nodes"]),
                "edges": int(tero_graph["n_edges"]),
                "max_nodes_limit": 15000,
                "edge_length_formula": "segment_length_m * mean(surface.cost along segment), impassable excluded",
            },
            "dynamics": {
                "I0_values": TERO_I0_VALUES,
                "sink_allocation": "I0/5 across the other 5 stations",
                "mu_values": TERO_MU_VALUES,
                "alpha_values": TERO_ALPHA_VALUES,
                "averaging_window": "steps 2001-3000 (last third of steps)",
                "threshold_rule": "D_bar >= alpha * max(D_bar)",
                "dt": TERO_DT,
                "max_steps": TERO_STEPS,
                "early_stop_tol": TERO_CONVERGE_TOL,
                "initial_D": "1 + 0.01 * N(0, 1)(seed), clipped >= 1e-4",
                "fallback": TERO_FALLBACK,
            },
            "road_construction": dict(CONSTRUCTION_RULES, pool_mode="own_guided", p_pool=0.6, r_pool=3000),
            "variants_count": 12,
            "variants": build_tero_grid(smoke=False),
            "stage_ta": {
                "seeds": list(STAGE_A_SEEDS),
                "trials": STAGE_A_TRIALS,
                "d5_area_seeds": STAGE_A_D5_AREA_SEEDS,
                "d20_area_seeds": STAGE_A_D20_AREA_SEEDS,
                "admissibility": {
                    "tero_stations_all_connected_all_seeds": True,
                    "own_pool_all_feasible": True,
                    "max_intact_trip_ratio_vs_ag": TRIP_LIMIT_RATIO,
                    "max_d20_out_of_reach_pct": OUT_OF_REACH_MAX_PCT,
                },
                "tie_band_pp": TIE_BAND_PP,
            },
            "stage_tb": {
                "d5_area_seeds": STAGE_B_D5_AREA_SEEDS,
                "d20_area_seeds": STAGE_B_D20_AREA_SEEDS,
                "k_eq": density["k_eq"],
                "d20_k_values": density["d20_k_values"],
                "families": {
                    "T1": "TR_sel - AG on D20 (k=3,10; 12 cells, Holm)",
                    "T2a": f"TR_bal - AG non-inferior on D20 (L90 > {H2_MARGIN_PP} pp; 12 cells)",
                    "T2b": "TR_bal - AG gain on D5 (k=3,10; 12 cells, Holm)",
                    "T3": "TR_sel - AG on D5 (k=3,10; 12 cells, Holm)",
                },
            },
        },
        "bootstrap": {
            "method": "two_stage_paired_seeds_x_trials",
            "seed": V5_BOOTSTRAP_SEED,
            "draws_full": BOOTSTRAP_DRAWS_FULL,
            "draws_smoke": BOOTSTRAP_DRAWS_SMOKE,
        },
        "smoke": {
            "variants": [v["variant_id"] for v in build_tero_grid(smoke=True)],
            "ta_seeds": SMOKE_TA_NETWORK_SEEDS,
            "s_tb_seeds": SMOKE_S_NETWORK_SEEDS,
            "trials": 64,
            "bootstrap_draws": BOOTSTRAP_DRAWS_SMOKE,
            "area_seeds": {
                "S1": {str(k): v for k, v in SMOKE_S1_AREA_SEEDS.items()},
                "S2": SMOKE_S2_AREA_SEEDS,
                "S3": SMOKE_S3_AREA_SEEDS,
                "TB_D5": SMOKE_TB_D5_AREA_SEEDS,
                "TB_D20": SMOKE_TB_D20_AREA_SEEDS,
            },
        },
    }


def write_protocol_v5_json(repo_root: Path = Path(".")) -> Path:
    """Write normalized LF JSON to scripts/paper_v5/protocol_v5.json."""
    out_path = repo_root / PROTOCOL_REL_PATH
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = build_protocol_v5_dict()
    text = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    tmp = out_path.with_name(".protocol_v5.json.tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    tmp.replace(out_path)
    return out_path


def verify_v5_protocol_lock(repo_root: Path, smoke: bool = False) -> dict:
    """Load protocol_v5.json; in non-smoke mode enforce CRLF->LF SHA-256 == HEAD and git tag V5_TAG."""
    verify_v5_seed_disjointness(smoke=smoke)
    proto_path = repo_root / PROTOCOL_REL_PATH
    if not proto_path.is_file():
        if smoke:
            write_protocol_v5_json(repo_root)
        else:
            raise RuntimeError(f"Missing {proto_path}. Write, commit, and tag {V5_TAG}.")

    local_bytes = proto_path.read_bytes()
    local_sha = sha256_lf_bytes(local_bytes)
    proto = json.loads(local_bytes.replace(b"\r\n", b"\n").decode("utf-8"))

    head_proc = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(repo_root), capture_output=True, text=True, check=False)
    head_sha = head_proc.stdout.strip() if head_proc.returncode == 0 else "unknown"

    if smoke:
        return {
            "protocol_path": PROTOCOL_REL_PATH,
            "protocol_sha256": local_sha,
            "git_commit": head_sha,
            "git_tag": "smoke-v5",
            "protocol": proto,
        }

    if head_proc.returncode != 0:
        raise RuntimeError(f"git rev-parse HEAD failed: {head_proc.stderr.strip()}")
    committed = subprocess.run(
        ["git", "show", f"HEAD:{PROTOCOL_REL_PATH}"],
        cwd=str(repo_root),
        capture_output=True,
        check=False,
    )
    if committed.returncode != 0:
        raise RuntimeError(f"{PROTOCOL_REL_PATH} is not committed in HEAD ({head_sha[:8]}).")
    committed_sha = sha256_lf_bytes(committed.stdout)
    if committed_sha != local_sha:
        raise RuntimeError(
            f"Protocol {PROTOCOL_REL_PATH} modified on disk ({local_sha[:12]}) vs HEAD ({committed_sha[:12]})."
        )
    tags_proc = subprocess.run(
        ["git", "tag", "--points-at", "HEAD"],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    if tags_proc.returncode != 0:
        raise RuntimeError(f"git tag --points-at HEAD failed: {tags_proc.stderr.strip()}")
    tags = [t.strip() for t in tags_proc.stdout.splitlines() if t.strip()]
    if V5_TAG not in tags:
        raise RuntimeError(f"Git tag '{V5_TAG}' must point at current HEAD ({head_sha[:8]}), got tags={tags}.")
    return {
        "protocol_path": PROTOCOL_REL_PATH,
        "protocol_sha256": local_sha,
        "git_commit": head_sha,
        "git_tag": V5_TAG,
        "protocol": proto,
    }
