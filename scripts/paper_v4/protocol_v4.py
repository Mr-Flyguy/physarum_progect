"""Preregistered protocol, profiles, seed disjointness, and CRLF->LF integrity checks for paper_v4."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np

from scripts.paper_v3.protocol import (
    BOOTSTRAP_DRAWS_FULL,
    BOOTSTRAP_DRAWS_SMOKE,
    C1_AREA_SEEDS,
    C1_SEEDS,
    C2_AREA_SEEDS,
    C2_SEEDS,
    CONSTRUCTION_RULES,
    DEFAULT_BUDGETS,
    H2_MARGIN_PP,
    TIE_BAND_PP,
    TRIP_LIMIT_RATIO,
    TUNING_AREA_SEEDS,
    TUNING_SEEDS,
    PGVariant,
    build_a1_grid,
    default_pg_variant,
)

V4_TAG = "v4-prereg"
PROTOCOL_REL_PATH = "scripts/paper_v4/protocol_v4.json"

D5_RADIUS_M = 5000.0
D20_RADIUS_M = 20000.0
OUT_OF_REACH_BUFFER_M = 2520.0
OUT_OF_REACH_MAX_PCT = 1.0
SQUARE_SIDE_CELLS = 21

MODELS = ("U", "T", "R")
STAGE_A_K = [3, 10]
STAGE_B_D5_K = [3, 10]
STAGE_C_K = [3, 10]
STAGE_C_RADII_M = [5000, 7500, 10000, 12500, 15000, 20000, 30000]
SMOKE_STAGE_C_RADII_M = [5000, 20000]

STAGE_A_SEEDS = list(TUNING_SEEDS)
STAGE_A_TRIALS = 1024
STAGE_A_D20_AREA_SEEDS = {"U": 98101, "T": 98102, "R": 98103}
STAGE_A_D5_AREA_SEEDS = {"U": 98111, "T": 98112, "R": 98113}

STAGE_B_SEEDS_FULL = list(range(42000, 42050))
STAGE_B_SEEDS_FAST = list(range(42000, 42030))
STAGE_B_D20_AREA_SEEDS = {"U": 42117, "T": 42118, "R": 42119}
STAGE_B_D5_AREA_SEEDS = {"U": 42127, "T": 42128, "R": 42129}
STAGE_C_AREA_SEEDS = {"U": 97001, "T": 97002, "R": 97003}

SMOKE_A_SEEDS = [20000, 20001]
SMOKE_B_SEEDS = [20010, 20011]
SMOKE_B_D20_AREA_SEEDS = {"U": 88401, "T": 88402, "R": 88403}
SMOKE_B_D5_AREA_SEEDS = {"U": 88411, "T": 88412, "R": 88413}
SMOKE_C_AREA_SEEDS = {"U": 88421, "T": 88422, "R": 88423}

V4_BOOTSTRAP_SEED = 940123
PG_V3_VARIANT_ID = "pg_s500_m20k_f30k_n0.3_p0.6_r3000"
AD_V4_PARAMS = {"variant_id": "AD", "f_div": 2.0, "r_div": 1000}
CONTROLS = ("AG", "MG", "TO", "AD")

PROFILES = {
    "full": {
        "network_seeds": 50,
        "stage_b_seeds": STAGE_B_SEEDS_FULL,
        "stage_a_trials": STAGE_A_TRIALS,
        "stage_b_trials": 8192,
        "stage_c_trials": 2048,
        "bootstrap_draws": BOOTSTRAP_DRAWS_FULL,
    },
    "fast": {
        "network_seeds": 30,
        "stage_b_seeds": STAGE_B_SEEDS_FAST,
        "stage_a_trials": STAGE_A_TRIALS,
        "stage_b_trials": 4096,
        "stage_c_trials": 2048,
        "bootstrap_draws": BOOTSTRAP_DRAWS_FULL,
    },
}


def sha256_lf_bytes(raw: bytes) -> str:
    """Compute SHA-256 over normalized LF bytes (CRLF -> LF)."""
    return hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest()


def pg_v3_variant() -> PGVariant:
    """Return fixed PG_v3 variant from build_a1_grid(smoke=False)."""
    for v in build_a1_grid(smoke=False):
        if v.variant_id == PG_V3_VARIANT_ID:
            return v
    raise RuntimeError(f"Missing fixed variant {PG_V3_VARIANT_ID} in A1 grid")


def stage_a_variants(smoke: bool = False) -> list[PGVariant]:
    """Return all 48 variants in full mode, or 3 variants including PG_default & PG_v3 in smoke mode."""
    all_vars = build_a1_grid(smoke=False)
    if not smoke:
        return all_vars
    v_def = default_pg_variant()
    v_v3 = pg_v3_variant()
    # Add one third distinct admissible-candidate configuration for 3-variant smoke check.
    v_third = next(
        v for v in all_vars
        if v.variant_id not in (v_def.variant_id, v_v3.variant_id)
        and v.spawn_hull_margin_m == 10000
        and v.p_pool == 0.6
    )
    return [v_def, v_v3, v_third]


def verify_v4_seed_disjointness(smoke: bool = False) -> None:
    """Verify tuning, smoke, v3 confirmation/replication, and v4 confirmation/stage-C seeds remain strictly disjoint."""
    a_seeds = set(STAGE_A_SEEDS)
    b_seeds = set(STAGE_B_SEEDS_FULL)
    v3_eval = set(C1_SEEDS) | set(C2_SEEDS)
    assert a_seeds.isdisjoint(b_seeds), "v4 Stage A and Stage B network seeds overlap"
    assert v3_eval.isdisjoint(b_seeds), "v3 C1/C2 and v4 Stage B network seeds overlap"

    area_a = set(STAGE_A_D20_AREA_SEEDS.values()) | set(STAGE_A_D5_AREA_SEEDS.values())
    area_b = set(STAGE_B_D20_AREA_SEEDS.values()) | set(STAGE_B_D5_AREA_SEEDS.values())
    area_c = set(STAGE_C_AREA_SEEDS.values())
    area_v3 = set(TUNING_AREA_SEEDS.values()) | set(C1_AREA_SEEDS.values()) | set(C2_AREA_SEEDS.values())
    assert area_a.isdisjoint(area_b), "v4 Stage A and Stage B area seeds overlap"
    assert area_b.isdisjoint(area_c), "v4 Stage B and Stage C area seeds overlap"
    assert area_b.isdisjoint(area_v3), "v4 Stage B and v3 area seeds overlap"
    assert area_c.isdisjoint(area_v3), "v4 Stage C and v3 area seeds overlap"

    if smoke:
        s_net = set(SMOKE_A_SEEDS) | set(SMOKE_B_SEEDS)
        assert s_net.isdisjoint(b_seeds | v3_eval), "Smoke seeds leaked into confirmation ranges"
        s_area = (
            set(SMOKE_B_D20_AREA_SEEDS.values())
            | set(SMOKE_B_D5_AREA_SEEDS.values())
            | set(SMOKE_C_AREA_SEEDS.values())
        )
        assert s_area.isdisjoint(area_b | area_c | area_v3), "Smoke area seeds leaked into confirmation ranges"


def compute_domain_density_params(surface, hull_m: np.ndarray | None = None) -> dict:
    """Compute exact walkable cell counts A5, A20 and density-matched k_eq for k=3 and k=10."""
    from lunar.network import station_hull_distance

    if hull_m is None:
        hull_m = station_hull_distance(surface, surface.allowed)
    allowed_flat = surface.allowed.ravel()
    hull_flat = hull_m.ravel()
    a5 = int(np.count_nonzero(allowed_flat & (hull_flat <= D5_RADIUS_M)))
    a20 = int(np.count_nonzero(allowed_flat & (hull_flat <= D20_RADIUS_M)))
    ratio = a20 / float(a5)
    k_eq_3 = int(round(3 * ratio))
    k_eq_10 = int(round(10 * ratio))
    return {
        "A5_cells": a5,
        "A20_cells": a20,
        "A5_area_km2": round(a5 * (surface.cell / 1000.0) ** 2, 4),
        "A20_area_km2": round(a20 * (surface.cell / 1000.0) ** 2, 4),
        "density_ratio_A20_A5": ratio,
        "k_eq": {"3": k_eq_3, "10": k_eq_10},
        "d20_k_values": sorted({3, 10, k_eq_3, k_eq_10}),
    }


def build_protocol_v4_dict(surface=None, hull_m: np.ndarray | None = None) -> dict:
    """Construct complete frozen protocol_v4 dictionary."""
    verify_v4_seed_disjointness(smoke=True)
    if surface is None:
        from lunar.network import Surface
        from lunar.surface import Config, Prepared

        cfg = Config(Path("config.yml"))
        surface = Surface(Prepared(cfg))
    density = compute_domain_density_params(surface, hull_m=hull_m)
    return {
        "schema_version": 4,
        "status": "preregistered",
        "post_hoc_origin_disclosure": (
            "paper_v4 was designed after inspecting paper_v3 results: PG_v3 "
            f"({PG_V3_VARIANT_ID}) placed ~18% of network road length beyond "
            "hull_distance > 5000 + 2520 m (vs ~10% for AG), and post-hoc "
            "domain sweeps showed the PG advantage vanishes by 10 km and reverses by 12.5-30 km."
        ),
        "zones": {
            "D5": {"radius_m": D5_RADIUS_M, "definition": "surface.allowed & (station_hull_distance <= 5000 m)"},
            "D20": {"radius_m": D20_RADIUS_M, "definition": "surface.allowed & (station_hull_distance <= 20000 m)"},
            "hazard_weights": {
                "U": "uniform over zone pool",
                "T": "max(cost - 1, 0) over zone pool",
                "R": "max(rock_fraction, 0) over zone pool",
            },
            "out_of_reach_definition": "fraction of road length whose endpoint max hull distance > R + 2520 m",
            "exposure_definition": "sum over road cells of (hit_prob_21x21[cell] * cell_road_length_km[cell])",
            **density,
        },
        "construction_rules": dict(CONSTRUCTION_RULES),
        "grid": {
            "square_side_cells": SQUARE_SIDE_CELLS,
            "square_side_m": SQUARE_SIDE_CELLS * float(surface.cell),
            "budgets_km": list(DEFAULT_BUDGETS),
            "models": list(MODELS),
            "stage_a_k": list(STAGE_A_K),
            "stage_b_d5_k": list(STAGE_B_D5_K),
            "stage_b_d20_k": density["d20_k_values"],
            "stage_c_k": list(STAGE_C_K),
            "stage_c_radii_m": list(STAGE_C_RADII_M),
        },
        "stage_a": {
            "variants_count": 48,
            "seeds": list(STAGE_A_SEEDS),
            "trials": STAGE_A_TRIALS,
            "area_seeds": {"D20": STAGE_A_D20_AREA_SEEDS, "D5": STAGE_A_D5_AREA_SEEDS},
            "admissibility": {
                "own_pool_all_feasible": True,
                "max_intact_trip_ratio_vs_ag": TRIP_LIMIT_RATIO,
                "max_d20_out_of_reach_pct_per_network": OUT_OF_REACH_MAX_PCT,
            },
            "selection": {
                "PG_sel": f"argmax score20 among admissible (within {TIE_BAND_PP} pp min intact trip; fallback pg_default)",
                "PG_bal": f"argmax min(score5, score20) among admissible (within {TIE_BAND_PP} pp min intact trip; fallback pg_default)",
                "tie_band_pp": TIE_BAND_PP,
            },
            "fixed_arms": {"PG_v3": PG_V3_VARIANT_ID, "PG_default": "pg_default"},
        },
        "stage_b": {
            "profiles": PROFILES,
            "area_seeds": {"D20": STAGE_B_D20_AREA_SEEDS, "D5": STAGE_B_D5_AREA_SEEDS},
            "controls": list(CONTROLS),
            "ad_fixed": AD_V4_PARAMS,
            "bootstrap": {
                "method": "two_stage_paired_seeds_x_trials",
                "seed": V4_BOOTSTRAP_SEED,
                "draws_full": BOOTSTRAP_DRAWS_FULL,
                "draws_smoke": BOOTSTRAP_DRAWS_SMOKE,
            },
            "hypothesis_families": {
                "F1": {"label": "main_D20", "arm": "PG_sel", "control": "AG", "zone": "D20", "k": [3, 10], "cells": 12, "adjustment": "holm_12"},
                "F2a": {"label": "compromise_non_inferior_D20", "arm": "PG_bal", "control": "AG", "zone": "D20", "k": [3, 10], "cells": 12, "criterion": f"lower_90_pp > {H2_MARGIN_PP}"},
                "F2b": {"label": "compromise_gain_D5", "arm": "PG_bal", "control": "AG", "zone": "D5", "k": [3, 10], "cells": 12, "adjustment": "holm_12"},
                "F2_verdict_rule": {
                    "confirmed": "F2a == 12/12 AND F2b positive Holm < 0.05 in >= 6/12",
                    "partial": "F2a >= 10/12 AND F2b positive Holm < 0.05 in >= 3/12",
                    "otherwise": "not confirmed",
                },
                "F3": {"label": "replication_v3_D5", "arm": "PG_v3", "control": "AG", "zone": "D5", "k": [3, 10], "cells": 12, "adjustment": "holm_12"},
                "F4": {"label": "density_matched_D20", "arms": ["PG_sel", "PG_bal", "PG_v3", "PG_default"], "control": "AG", "zone": "D20", "k": [density["k_eq"]["3"], density["k_eq"]["10"]], "cells_per_arm": 12, "adjustment": "holm_12_within_arm"},
            },
        },
        "stage_c": {
            "radii_m": list(STAGE_C_RADII_M),
            "k": list(STAGE_C_K),
            "models": list(MODELS),
            "budgets_km": list(DEFAULT_BUDGETS),
            "trials": 2048,
            "area_seeds": STAGE_C_AREA_SEEDS,
            "adjustment": "none (descriptive 95% CIs)",
        },
        "smoke": {
            "variants": 3,
            "stage_a_seeds": SMOKE_A_SEEDS,
            "stage_b_seeds": SMOKE_B_SEEDS,
            "trials": 64,
            "stage_c_radii_m": list(SMOKE_STAGE_C_RADII_M),
            "bootstrap_draws": BOOTSTRAP_DRAWS_SMOKE,
            "area_seeds": {
                "stage_a_D20": STAGE_A_D20_AREA_SEEDS,
                "stage_a_D5": STAGE_A_D5_AREA_SEEDS,
                "stage_b_D20": SMOKE_B_D20_AREA_SEEDS,
                "stage_b_D5": SMOKE_B_D5_AREA_SEEDS,
                "stage_c": SMOKE_C_AREA_SEEDS,
            },
        },
    }


def write_protocol_v4_json(repo_root: Path = Path(".")) -> Path:
    """Write normalized LF JSON to scripts/paper_v4/protocol_v4.json."""
    out_path = repo_root / PROTOCOL_REL_PATH
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = build_protocol_v4_dict()
    text = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    tmp = out_path.with_name(".protocol_v4.json.tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    tmp.replace(out_path)
    return out_path


def verify_v4_protocol_lock(repo_root: Path, smoke: bool = False) -> dict:
    """Load protocol_v4.json; in non-smoke mode enforce CRLF->LF SHA-256 == HEAD and git tag v4-prereg."""
    verify_v4_seed_disjointness(smoke=smoke)
    proto_path = repo_root / PROTOCOL_REL_PATH
    if not proto_path.is_file():
        if smoke:
            write_protocol_v4_json(repo_root)
        else:
            raise RuntimeError(f"Missing {proto_path}. Write, commit, and tag {V4_TAG}.")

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
            "git_tag": "smoke-v4",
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
    if V4_TAG not in tags:
        raise RuntimeError(f"Git tag '{V4_TAG}' must point at current HEAD ({head_sha[:8]}), got tags={tags}.")
    return {
        "protocol_path": PROTOCOL_REL_PATH,
        "protocol_sha256": local_sha,
        "git_commit": head_sha,
        "git_tag": V4_TAG,
        "protocol": proto,
    }
