"""Preregistered protocol, parameter grids, and integrity checks for paper_v3."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import itertools
import json
from pathlib import Path
import subprocess

import numpy as np


TUNING_SEEDS = list(range(20000, 20010))
SMOKE_TUNING_SEEDS = [20000, 20001]
SMOKE_EVAL_SEEDS = [20010, 20011]
SMOKE_REPLICATION_SEEDS = [20012, 20013]

C1_SEEDS = list(range(40000, 40050))
C1_D1_SEEDS = list(range(40000, 40030))
C1_D4_SEEDS = list(range(40000, 40010))
C1_D5_SEEDS = list(range(40000, 40030))
C2_SEEDS = list(range(41000, 41030))

TUNING_AREA_SEEDS = {"U": 88101, "T": 88102, "R": 88103}
SMOKE_EVAL_AREA_SEEDS = {"U": 88104, "T": 88105, "R": 88106}
SMOKE_REPLICATION_AREA_SEEDS = {"U": 88107, "T": 88108, "R": 88109}
C1_AREA_SEEDS = {"U": 40117, "T": 40118, "R": 40119}
C2_AREA_SEEDS = {"U": 41117, "T": 41118, "R": 41119}

C1_FAILURE_SEED = 40221
C2_FAILURE_SEED = 41221
D5_CLOSURE_SEED = 40331
SMOKE_FAILURE_SEED = 88221
SMOKE_CLOSURE_SEED = 88331

PREREG_TAG = "v3-prereg"
A1_SHUFFLE_SEED = 7001
A1_TIME_LIMIT_S = 3 * 3600.0
H2_MARGIN_PP = -2.0
TIE_BAND_PP = 0.2
TRIP_LIMIT_RATIO = 1.10

BOOTSTRAP_SEED = 860123
BOOTSTRAP_DRAWS_FULL = 10000
BOOTSTRAP_DRAWS_SMOKE = 200

DEFAULT_BUDGETS = [500, 550]
OPTIONAL_BUDGETS = [450, 600]
SEPARATION_GRID_M = [2400, 4000, 6000, 8000]

CONSTRUCTION_RULES = {
    "tour": "station_tour(reference)",
    "guide_mode": "exclusive",
    "ring_separation_m": 6000,
    "ring_guide_penalty": 0.6,
    "ring_guide_range_m": 3000,
    "tolerance_fraction_below": 0.005,
    "budgets_km": DEFAULT_BUDGETS,
    "selection_criterion": "minimum mean intact geometric shortest distance across all 15 terminal pairs",
    "mandatory_resilience": "all 6 terminals linked and zero critical bridges (two-edge connected)",
}

METHODS_COLOR_PALETTE = {
    "PG": "#009E73",
    "AG": "#0072B2",
    "AD": "#56B4E9",
    "MG": "#E69F00",
    "TO": "#666666",
}


@dataclass(frozen=True)
class PGVariant:
    variant_id: str
    steps: int
    spawn_hull_margin_m: int
    territory_falloff_m: int
    food_range_m: int
    exploration_noise_rad: float
    p_pool: float
    r_pool: int
    is_default: bool = False

    def growth_key(self) -> tuple:
        return (
            self.steps,
            self.spawn_hull_margin_m,
            self.territory_falloff_m,
            self.food_range_m,
            self.exploration_noise_rad,
        )

    def to_agent_settings(self, base_agents: dict) -> dict:
        settings = dict(base_agents)
        settings.update(
            exploration_steps=int(self.steps),
            max_steps=int(self.steps),
            spawn_hull_margin_m=int(self.spawn_hull_margin_m),
            territory_falloff_m=int(self.territory_falloff_m),
            food_range_m=int(self.food_range_m),
            exploration_noise_rad=float(self.exploration_noise_rad),
            extraction="skeleton_core",
        )
        return settings


@dataclass(frozen=True)
class ADVariant:
    variant_id: str
    f_div: float
    r_div: int


def default_pg_variant() -> PGVariant:
    return PGVariant(
        variant_id="pg_default",
        steps=350,
        spawn_hull_margin_m=10000,
        territory_falloff_m=5000,
        food_range_m=10000,
        exploration_noise_rad=0.6,
        p_pool=0.6,
        r_pool=3000,
        is_default=True,
    )


def build_a1_grid(smoke: bool = False) -> list[PGVariant]:
    """Generate the 48-variant PG grid in fixed shuffled order (seed 7001)."""
    steps_vals = (250, 350, 500)
    margins = ((10000, 5000), (20000, 10000))
    foods = (10000, 30000)
    noises = (0.6, 0.3)
    pools = ((0.6, 3000), (2.0, 1000))

    variants: list[PGVariant] = []
    for steps, (margin, falloff), food, noise, (p_pool, r_pool) in itertools.product(
        steps_vals, margins, foods, noises, pools
    ):
        is_def = (
            steps == 350
            and margin == 10000
            and falloff == 5000
            and food == 10000
            and abs(noise - 0.6) < 1e-12
            and abs(p_pool - 0.6) < 1e-12
            and r_pool == 3000
        )
        vid = (
            "pg_default"
            if is_def
            else f"pg_s{steps}_m{margin // 1000}k_f{food // 1000}k_n{noise:.1f}_p{p_pool:g}_r{r_pool}"
        )
        variants.append(
            PGVariant(
                variant_id=vid,
                steps=steps,
                spawn_hull_margin_m=margin,
                territory_falloff_m=falloff,
                food_range_m=food,
                exploration_noise_rad=noise,
                p_pool=p_pool,
                r_pool=r_pool,
                is_default=is_def,
            )
        )
    assert len(variants) == 48
    perm = np.random.default_rng(A1_SHUFFLE_SEED).permutation(len(variants))
    ordered = [variants[int(i)] for i in perm]
    if not smoke:
        return ordered
    # Always include default plus 3 spread variants across steps/pool settings in smoke mode.
    chosen = [next(v for v in ordered if v.is_default)]
    for v in ordered:
        if v not in chosen and (len(chosen) < 4):
            if v.steps != chosen[-1].steps or v.p_pool != chosen[-1].p_pool:
                chosen.append(v)
    while len(chosen) < 4:
        for v in ordered:
            if v not in chosen:
                chosen.append(v)
                break
    return chosen[:4]


def build_a2_grid(smoke: bool = False) -> list[ADVariant]:
    """Generate the 9-variant diversity-tuned A* (AD) grid."""
    f_vals = (1.5, 2.0, 3.0)
    r_vals = (1000, 2500, 5000)
    variants = [
        ADVariant(variant_id=f"ad_f{f_div:g}_r{r_div}", f_div=float(f_div), r_div=int(r_div))
        for f_div, r_div in itertools.product(f_vals, r_vals)
    ]
    assert len(variants) == 9
    if not smoke:
        return variants
    return [v for v in variants if v.variant_id in ("ad_f2_r2500", "ad_f3_r5000")]


def verify_seed_disjointness(smoke: bool = False) -> None:
    """Assert that tuning, C1 confirmation, and C2 replication seed and area_seed sets never overlap."""
    tuning = set(TUNING_SEEDS)
    c1 = set(C1_SEEDS) | set(C1_D1_SEEDS) | set(C1_D4_SEEDS) | set(C1_D5_SEEDS)
    c2 = set(C2_SEEDS)
    assert tuning.isdisjoint(c1), "Tuning and C1 seed sets overlap"
    assert tuning.isdisjoint(c2), "Tuning and C2 seed sets overlap"
    assert c1.isdisjoint(c2), "C1 and C2 seed sets overlap"

    a_tun = set(TUNING_AREA_SEEDS.values())
    a_c1 = set(C1_AREA_SEEDS.values())
    a_c2 = set(C2_AREA_SEEDS.values())
    assert a_tun.isdisjoint(a_c1), "Tuning and C1 area_seed sets overlap"
    assert a_tun.isdisjoint(a_c2), "Tuning and C2 area_seed sets overlap"
    assert a_c1.isdisjoint(a_c2), "C1 and C2 area_seed sets overlap"
    assert C1_FAILURE_SEED not in (a_tun | a_c1 | a_c2)
    assert D5_CLOSURE_SEED not in (a_tun | a_c1 | a_c2)

    if smoke:
        smoke_all = set(SMOKE_TUNING_SEEDS) | set(SMOKE_EVAL_SEEDS) | set(SMOKE_REPLICATION_SEEDS)
        assert smoke_all.isdisjoint(c1 | c2), "Smoke seeds leaked into confirmation/replication range"
        smoke_area = (
            set(SMOKE_EVAL_AREA_SEEDS.values())
            | set(SMOKE_REPLICATION_AREA_SEEDS.values())
            | {SMOKE_FAILURE_SEED, SMOKE_CLOSURE_SEED}
        )
        assert smoke_area.isdisjoint(a_c1 | a_c2 | {C1_FAILURE_SEED, C2_FAILURE_SEED, D5_CLOSURE_SEED})


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def build_protocol_dict() -> dict:
    """Construct the complete protocol dictionary matching Section 7 of the specification."""
    verify_seed_disjointness(smoke=True)
    return {
        "schema_version": 3,
        "status": "preregistered",
        "prior_pilot_note": {
            "performed_before_protocol": True,
            "tuning_seeds_used": [20000, 20009],
            "failed_alternatives_in_pilot": [
                "Post-closure network adaptation vs A*: Physarum retains ~57% of network length vs ~87% for A*.",
                "Native Physarum skeleton pruned to ~500 km: ~58% reachable share vs ~91% for ring+pool design.",
                "Averaging agent trail across multiple stochastic seeds: no gain over single-seed extraction.",
                "Small cell-scale obstacles (1-3 cells): saturation at 97-100% availability across all methods.",
            ],
        },
        "seeds": {
            "tuning_A1_A2": TUNING_SEEDS,
            "confirmation_C1": C1_SEEDS,
            "optional_D1": C1_D1_SEEDS,
            "optional_D4": C1_D4_SEEDS,
            "optional_D5": C1_D5_SEEDS,
            "replication_C2": C2_SEEDS,
            "smoke_tuning_A1": SMOKE_TUNING_SEEDS,
            "smoke_eval_B_D": SMOKE_EVAL_SEEDS,
            "smoke_eval_C": SMOKE_REPLICATION_SEEDS,
        },
        "area_seeds": {
            "tuning_A1_A2": TUNING_AREA_SEEDS,
            "confirmation_C1": C1_AREA_SEEDS,
            "replication_C2": C2_AREA_SEEDS,
            "C1_random_failure_seed": C1_FAILURE_SEED,
            "C2_random_failure_seed": C2_FAILURE_SEED,
            "D5_closure_seed": D5_CLOSURE_SEED,
            "smoke_eval_area_seeds": SMOKE_EVAL_AREA_SEEDS,
            "smoke_replication_area_seeds": SMOKE_REPLICATION_AREA_SEEDS,
        },
        "sample_sizes": {
            "A1_A2_trials": 1024,
            "B_C1_shared_squares_trials": 8192,
            "B_C1_random_trials": 4096,
            "C_C2_trials": 4096,
            "D1_trials": 8192,
            "D3_trials": 8192,
            "D4_trials": 8192,
            "D5_closures": 6,
            "D5_eval_trials_per_closure": 1024,
            "bootstrap_draws": BOOTSTRAP_DRAWS_FULL,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "smoke_trials": 64,
            "smoke_bootstrap_draws": BOOTSTRAP_DRAWS_SMOKE,
        },
        "hazard_models": {
            "centre_pool": "surface.allowed & (station_hull_distance <= 5000 m), sampled without replacement per trial",
            "U": {"name": "uniform", "weight_formula": "p_i proportional to 1 over centre pool"},
            "T": {"name": "terrain_difficulty", "weight_formula": "p_i proportional to max(cost_i - 1, 0), cost = 1 + 3*u^2 + 2*R + 0.5*t"},
            "R": {"name": "rockiness", "weight_formula": "p_i proportional to rock_fraction_i (Diviner RA) over centre pool"},
        },
        "obstacle_grid": {
            "primary_square_side_cells": 21,
            "primary_square_side_m": 5040.0,
            "A1_A2_C_D_counts": [3, 10],
            "B_primary_size21_counts": list(range(1, 11)),
            "B_multiscale_sizes_cells": [7, 3, 1],
            "B_multiscale_counts": [1, 3, 5, 10],
            "B_random_counts": [1, 2, 3],
            "own_path_site_side_m": 190,
        },
        "pool_and_collapse_rules": {
            "PG": "15 A* routes on guided_surface(surface, skeleton.edges, p_pool, r_pool), static mode; fallback to shared pool if any required budget infeasible (sets pool_fallback=True)",
            "AG": "baseline 15 A* routes unchanged (identical to shared pool)",
            "TO": "baseline 15 A* routes unchanged (identical to shared pool)",
            "MG_KMB": "shared baseline 15 A* routes (own pool fails to reach length band); pool_fallback=True",
            "AD": "15 sequential A* routes in sorted pair order multiplying cost within r_div by f_div; ring guide = union of AD pool",
            "MG_KMB_collapse_rule": "if MG and KMB produce identical edges across both budgets, collapse into a single row 'MST/KMB' and exclude KMB from hypothesis test families",
        },
        "construction_rules": CONSTRUCTION_RULES,
        "stage_A1": {
            "grid_size": 48,
            "shuffle_seed": A1_SHUFFLE_SEED,
            "time_limit_s": A1_TIME_LIMIT_S,
            "score": "mean across 12 cells ({U,T,R} x {k=3,k=10} x {500,550}) of (PG - AG) reachable_share in pp",
            "admissibility": "all 10 seeds feasible with own pool at 500 & 550 km AND mean intact trip <= 1.10 * AG intact trip on both budgets",
            "selection": "max score among admissible; within 0.2 pp of max score pick smallest mean intact trip; fallback to pg_default if none admissible or stage fails",
            "variants": [asdict(v) for v in build_a1_grid(smoke=False)],
        },
        "stage_A2": {
            "grid_size": 9,
            "score": "mean across 12 cells ({U,T,R} x {k=3,k=10} x {500,550}) of (AD - AG) reachable_share in pp",
            "admissibility": "feasible at 500 & 550 km AND mean intact trip <= 1.10 * AG intact trip on both budgets",
            "selection": "max score among admissible; within 0.2 pp pick smallest mean intact trip; fallback to AG if none admissible",
            "variants": [asdict(v) for v in build_a2_grid(smoke=False)],
        },
        "statistical_families": {
            "bootstrap": "two-stage paired bootstrap (seeds x trials) computed in memory-bounded chunks (<1 GB), two-sided p-values via bootstrap_pvalue, Holm-Bonferroni correction per family",
            "H1": "U, size 21, k=3; PG - {AG, MG, KMB*, TO}; budgets 500 & 550; metrics reachable_share & all_connected_share (*KMB excluded if identical to MG)",
            "H2_non_inferiority": f"PG - AG on U, size 21, k=3, reachable_share: lower 90% CI > {H2_MARGIN_PP} pp at both 500 & 550 km (~1 SD between PG seeds in v2)",
            "H3": "PG - AG across 12 cells ({U,T,R} x {3,10} x {500,550}), reachable_share, Holm m=12",
            "H4": "PG - TO and PG - MG across the 12-cell grid, reachable_share, Holm m=24 (m=36 if KMB differs)",
            "H6": "PG - AD_sel across the 12-cell grid, reachable_share, Holm m=12",
            "secondary": [
                "H1-H4 and H6 repeated as separate families for PG_default on C1",
                "C2 replication of H3, H4, H6 on PG_sel + per-cell sign & p consistency for C1-significant cells",
                "H5 descriptive: full size x k grid, weighted mission base->target accessibility (targets.csv weights), random_roads/cells, own_path_site, D1-D5",
            ],
            "expected_directions_from_pilot": {
                "T_and_U_k10": "in favor of PG",
                "U_k3_and_R": "null / no appreciable difference",
            },
            "relative_loss_reduction": "1 - (1 - a_PG) / (1 - a_X) with 95% bootstrap CI",
            "claim_rule": {
                "A+": "H3 significant in favor of PG in >=1 cell, zero significant H3 negative, H2 passes, same sign in C2, AND H6 significant in favor of PG",
                "A": "H3 significant in favor of PG in >=1 cell, zero significant H3 negative, H2 passes, same sign in C2, without H6 win",
                "B": "no significant H3 cells (or H2/replication partial)",
                "C": "any significant H3 cell against PG",
                "always_include": "cost in intact mean trip length (%) and mission energy (kWh)",
            },
        },
        "outputs": {
            "results_dir": "results/budget_v3",
            "csv_and_json": [
                "exploration_PG.csv", "exploration_AD.csv", "selection_PG.json", "selection_AD.json",
                "networks.npz", "networks.csv", "feasibility.csv", "comparison.csv",
                "tests_H1_C1.csv", "tests_H2_C1.csv", "tests_H3_C1.csv", "tests_H4_C1.csv", "tests_H6_C1.csv",
                "tests_H1_PGdefault_C1.csv", "tests_H2_PGdefault_C1.csv", "tests_H3_PGdefault_C1.csv",
                "tests_H4_PGdefault_C1.csv", "tests_H6_PGdefault_C1.csv",
                "tests_H3_C2.csv", "tests_H4_C2.csv", "tests_H6_C2.csv", "tests_C2_replication.csv",
                "h5_grid.csv", "mechanism.csv", "ablation_pool.csv", "budgets_450_600.csv",
                "native.csv", "sensitivity_separation.csv", "adaptation.csv", "run_manifest.json", "run_log.txt",
            ],
            "figures_dir": "paper/figures",
            "tables_dir": "paper/tables",
            "paper_docs": ["paper/paper_numbers.json", "paper/paper_snippets_en.md", "paper/RESULTS_ru.md", "paper/SUMMARY.md"],
        },
    }


def write_protocol_draft(path: Path = Path("results/budget_v3/protocol_draft.json")) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = build_protocol_dict()
    temp = path.with_name(f".{path.name}.tmp")
    temp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temp.replace(path)
    return path


def verify_preregistered_lock(repo_root: Path, budget_dir: Path) -> dict:
    """Enforce frozen protocol_preregistered.json matching HEAD and tag v3-prereg for full runs."""
    proto_path = budget_dir / "protocol_preregistered.json"
    if not proto_path.is_file():
        raise RuntimeError(
            f"Missing {proto_path}. Freeze protocol_draft.json -> protocol_preregistered.json, commit, and tag {PREREG_TAG}."
        )
    local_bytes = proto_path.read_bytes()
    local_sha = sha256_bytes(local_bytes)
    rel_proto = proto_path.resolve().relative_to(repo_root.resolve()).as_posix()

    def _git(*args: str) -> str:
        proc = subprocess.run(
            ["git", *args],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"git {' '.join(args)} failed: {proc.stderr.strip()}")
        return proc.stdout

    head_sha = _git("rev-parse", "HEAD").strip()
    committed_proc = subprocess.run(
        ["git", "show", f"HEAD:{rel_proto}"],
        cwd=str(repo_root),
        capture_output=True,
        check=False,
    )
    if committed_proc.returncode != 0:
        raise RuntimeError(f"{rel_proto} is not committed in HEAD ({head_sha[:8]}).")
    committed_sha = sha256_bytes(committed_proc.stdout)
    if committed_sha != local_sha:
        raise RuntimeError(
            f"Working copy {rel_proto} ({local_sha[:12]}) differs from HEAD ({committed_sha[:12]})."
        )
    tags = [t.strip() for t in _git("tag", "--points-at", "HEAD").splitlines() if t.strip()]
    if PREREG_TAG not in tags:
        raise RuntimeError(f"Git tag '{PREREG_TAG}' must point at current HEAD ({head_sha[:8]}).")
    return {
        "protocol_path": rel_proto,
        "protocol_sha256": local_sha,
        "git_commit": head_sha,
        "git_tag": PREREG_TAG,
        "protocol": json.loads(local_bytes.decode("utf-8")),
    }


def load_protocol_for_mode(repo_root: Path, budget_dir: Path, smoke: bool) -> dict:
    """Load draft protocol in smoke mode or enforce preregistered lock in full mode."""
    verify_seed_disjointness(smoke=smoke)
    if not smoke:
        return verify_preregistered_lock(repo_root, budget_dir)
    draft_path = repo_root / "results/budget_v3/protocol_draft.json"
    if not draft_path.is_file():
        write_protocol_draft(draft_path)
    raw = draft_path.read_bytes()
    head_proc = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(repo_root), capture_output=True, text=True, check=False)
    head_sha = head_proc.stdout.strip() if head_proc.returncode == 0 else "unknown"
    return {
        "protocol_path": str(draft_path),
        "protocol_sha256": sha256_bytes(raw),
        "git_commit": head_sha,
        "git_tag": "smoke-draft",
        "protocol": json.loads(raw.decode("utf-8")),
    }
