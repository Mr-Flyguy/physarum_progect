"""Chunked paired two-stage bootstrap, Holm-Bonferroni hypothesis families, and variant selection."""

from __future__ import annotations

import math

import numpy as np

from lunar.budget_experiment import bootstrap_pvalue, holm_adjust

from .protocol import (
    BOOTSTRAP_SEED,
    H2_MARGIN_PP,
    TIE_BAND_PP,
)


def paired_bootstrap_compare(
    pg_mat: np.ndarray,
    ref_mat: np.ndarray,
    draws: int = 10000,
    seed: int = BOOTSTRAP_SEED,
    chunk_size: int = 500,
) -> dict:
    """Two-stage paired bootstrap (seeds x trials) in bounded memory chunks (< 1 GB)."""
    pg_arr = np.asarray(pg_mat, dtype=np.float64)
    ref_arr = np.asarray(ref_mat, dtype=np.float64)
    if pg_arr.ndim != 2 or ref_arr.ndim != 2 or pg_arr.shape[1] != ref_arr.shape[1]:
        raise ValueError(f"Incompatible shapes for paired bootstrap: {pg_arr.shape} vs {ref_arr.shape}")
    if ref_arr.shape[0] not in (1, pg_arr.shape[0]):
        raise ValueError(f"Reference must have 1 or {pg_arr.shape[0]} seeds, got {ref_arr.shape[0]}")

    n_seeds, n_trials = pg_arr.shape
    rng = np.random.default_rng(seed)
    p_seed = np.full(n_seeds, 1.0 / n_seeds, dtype=np.float64)
    p_trial = np.full(n_trials, 1.0 / n_trials, dtype=np.float64)

    seed_weights = rng.multinomial(n_seeds, p_seed, size=draws).astype(np.float64) / n_seeds
    diff_all = np.empty(draws, dtype=np.float64)
    rel_all = np.empty(draws, dtype=np.float64)
    pg_is_single = n_seeds == 1
    ref_is_single = ref_arr.shape[0] == 1

    offset = 0
    while offset < draws:
        m = min(chunk_size, draws - offset)
        sw = seed_weights[offset : offset + m]
        tw = rng.multinomial(n_trials, p_trial, size=m).astype(np.float64) / n_trials
        if pg_is_single:
            pg_d = tw @ pg_arr[0]
        else:
            pg_d = np.sum((sw @ pg_arr) * tw, axis=1)
        if ref_is_single:
            ref_d = tw @ ref_arr[0]
        else:
            ref_d = np.sum((sw @ ref_arr) * tw, axis=1)
        diff_all[offset : offset + m] = 100.0 * (pg_d - ref_d)
        loss_pg = 1.0 - pg_d
        loss_ref = 1.0 - ref_d
        with np.errstate(divide="ignore", invalid="ignore"):
            rel_chunk = np.where(loss_ref > 1e-12, 1.0 - (loss_pg / loss_ref), np.nan)
        rel_all[offset : offset + m] = rel_chunk
        offset += m

    pg_mean = float(pg_arr.mean())
    ref_mean = float(ref_arr.mean())
    lo95, hi95 = np.quantile(diff_all, [0.025, 0.975])
    lo90, hi90 = np.quantile(diff_all, [0.05, 0.95])
    rel_point = float(1.0 - (1.0 - pg_mean) / (1.0 - ref_mean)) if (1.0 - ref_mean) > 1e-12 else math.nan
    valid_rel = rel_all[np.isfinite(rel_all)]
    if valid_rel.size:
        r_lo95, r_hi95 = (float(v) for v in np.quantile(valid_rel, [0.025, 0.975]))
    else:
        r_lo95, r_hi95 = math.nan, math.nan

    return {
        "pg_mean": pg_mean,
        "ref_mean": ref_mean,
        "difference_pp": float(100.0 * (pg_mean - ref_mean)),
        "lower_95_pp": float(lo95),
        "upper_95_pp": float(hi95),
        "lower_90_pp": float(lo90),
        "upper_90_pp": float(hi90),
        "p_value": float(bootstrap_pvalue(diff_all)),
        "rel_loss_reduction": rel_point,
        "rel_loss_lower_95": r_lo95,
        "rel_loss_upper_95": r_hi95,
        "pg_seeds": int(n_seeds),
        "trials": int(n_trials),
    }


def trial_metric_matrix(compact_list: list[tuple[np.ndarray, np.ndarray, np.ndarray]], metric: str, n_pairs: int = 15) -> np.ndarray:
    """Stack (S, T) trial metric array in [0, 1] from compact (reachable_count, trip_mask, mean_detour) tuples."""
    rows = []
    for rc, _, _ in compact_list:
        rc_arr = np.asarray(rc, dtype=np.float64)
        if metric == "reachable_share":
            rows.append(rc_arr / float(n_pairs))
        elif metric == "all_connected_share":
            rows.append((rc_arr == n_pairs).astype(np.float64))
        else:
            raise ValueError(f"Unsupported bootstrap metric: {metric}")
    return np.stack(rows, axis=0)


def apply_holm(rows: list[dict]) -> list[dict]:
    """Attach p_holm step-down values across all comparisons in a test family."""
    if not rows:
        return rows
    pvals = [float(r["p_value"]) for r in rows]
    adj = holm_adjust(pvals)
    for row, p_adj in zip(rows, adj):
        row["p_holm"] = float(p_adj)
        row["significant_05"] = bool(p_adj < 0.05)
    return rows


def evaluate_hypothesis_families(
    compact_store: dict,
    pg_label: str,
    budgets: list[int],
    kmb_identical: bool,
    has_ad: bool = True,
    draws: int = 10000,
    seed: int = BOOTSTRAP_SEED,
    chunk_size: int = 500,
    n_pairs: int = 15,
    include_h1_h2: bool = True,
) -> dict[str, list[dict]]:
    """Compute H1, H2, H3, H4, H6 test tables with Holm correction per family."""
    def _mat(method: str, budget: int, model: str, k: int, metric: str) -> np.ndarray | None:
        key = (method, budget, model, 21, k)
        items = compact_store.get(key)
        if not items:
            return None
        return trial_metric_matrix(items, metric, n_pairs=n_pairs)

    families: dict[str, list[dict]] = {"H3": [], "H4": [], "H6": []}
    if include_h1_h2:
        families["H1"] = []
        families["H2"] = []

    if include_h1_h2:
        h1_refs = ["AG", "MG", "TO"] if kmb_identical else ["AG", "MG", "KMB", "TO"]
        for budget in budgets:
            for ref in h1_refs:
                for metric in ("reachable_share", "all_connected_share"):
                    pg_m = _mat(pg_label, budget, "U", 3, metric)
                    rf_m = _mat(ref, budget, "U", 3, metric)
                    if pg_m is None or rf_m is None:
                        continue
                    stat = paired_bootstrap_compare(pg_m, rf_m, draws=draws, seed=seed, chunk_size=chunk_size)
                    families["H1"].append(
                        dict(family="H1", pg=pg_label, reference=ref, hazard_model="U", square_side_cells=21,
                             cuts=3, budget_km=budget, metric=metric, **stat)
                    )
        apply_holm(families["H1"])

        for budget in budgets:
            pg_m = _mat(pg_label, budget, "U", 3, "reachable_share")
            ag_m = _mat("AG", budget, "U", 3, "reachable_share")
            if pg_m is None or ag_m is None:
                continue
            stat = paired_bootstrap_compare(pg_m, ag_m, draws=draws, seed=seed, chunk_size=chunk_size)
            families["H2"].append(
                dict(
                    family="H2", pg=pg_label, reference="AG", hazard_model="U", square_side_cells=21,
                    cuts=3, budget_km=budget, metric="reachable_share", margin_pp=H2_MARGIN_PP,
                    non_inferior=bool(stat["lower_90_pp"] > H2_MARGIN_PP),
                    **stat,
                )
            )

    grid_models = ("U", "T", "R")
    grid_cuts = (3, 10)
    h4_refs = ["TO", "MG"] if kmb_identical else ["TO", "MG", "KMB"]

    for idx_cell, (model, k, budget) in enumerate(
        (m, k, b) for m in grid_models for k in grid_cuts for b in budgets
    ):
        cell_seed = seed + idx_cell + 1
        pg_m = _mat(pg_label, budget, model, k, "reachable_share")
        if pg_m is None:
            continue
        ag_m = _mat("AG", budget, model, k, "reachable_share")
        if ag_m is not None:
            stat = paired_bootstrap_compare(pg_m, ag_m, draws=draws, seed=cell_seed, chunk_size=chunk_size)
            families["H3"].append(
                dict(family="H3", pg=pg_label, reference="AG", hazard_model=model, square_side_cells=21,
                     cuts=k, budget_km=budget, metric="reachable_share", **stat)
            )
        for ref in h4_refs:
            rf_m = _mat(ref, budget, model, k, "reachable_share")
            if rf_m is not None:
                stat = paired_bootstrap_compare(pg_m, rf_m, draws=draws, seed=cell_seed, chunk_size=chunk_size)
                families["H4"].append(
                    dict(family="H4", pg=pg_label, reference=ref, hazard_model=model, square_side_cells=21,
                         cuts=k, budget_km=budget, metric="reachable_share", **stat)
                )
        if has_ad:
            ad_m = _mat("AD", budget, model, k, "reachable_share")
            if ad_m is not None:
                stat = paired_bootstrap_compare(pg_m, ad_m, draws=draws, seed=cell_seed, chunk_size=chunk_size)
                families["H6"].append(
                    dict(family="H6", pg=pg_label, reference="AD", hazard_model=model, square_side_cells=21,
                         cuts=k, budget_km=budget, metric="reachable_share", **stat)
                )

    for key in ("H3", "H4", "H6"):
        apply_holm(families[key])
    return families


def summarize_c2_replication(c1_families: dict[str, list[dict]], c2_families: dict[str, list[dict]]) -> list[dict]:
    """Compare C1 significant cells against C2 replication sign and p-values."""
    rows = []
    for fam in ("H3", "H4", "H6"):
        c2_lookup = {
            (r["reference"], r["hazard_model"], r["cuts"], r["budget_km"], r["metric"]): r
            for r in c2_families.get(fam, [])
        }
        for r1 in c1_families.get(fam, []):
            key = (r1["reference"], r1["hazard_model"], r1["cuts"], r1["budget_km"], r1["metric"])
            r2 = c2_lookup.get(key)
            if r2 is None:
                continue
            sig_c1 = bool(r1.get("p_holm", 1.0) < 0.05)
            same_sign = (r1["difference_pp"] * r2["difference_pp"]) > 0
            rows.append(
                dict(
                    family=fam,
                    reference=r1["reference"],
                    hazard_model=r1["hazard_model"],
                    cuts=r1["cuts"],
                    budget_km=r1["budget_km"],
                    c1_diff_pp=r1["difference_pp"],
                    c1_p_holm=r1.get("p_holm"),
                    c1_significant=sig_c1,
                    c2_diff_pp=r2["difference_pp"],
                    c2_lower_95_pp=r2["lower_95_pp"],
                    c2_upper_95_pp=r2["upper_95_pp"],
                    c2_p_value=r2["p_value"],
                    c2_p_holm=r2.get("p_holm"),
                    c2_significant=bool(r2.get("p_holm", 1.0) < 0.05),
                    same_sign=bool(same_sign),
                )
            )
    return rows


def select_exploration_variant(rows: list[dict], fallback_id: str, reason_fallback: str) -> tuple[str, str]:
    """Pick max score_pp among admissible variants; within 0.2 pp of max pick smallest mean_trip_km."""
    admissible = [r for r in rows if bool(r.get("admissible"))]
    if not admissible:
        return fallback_id, reason_fallback
    best_score = max(float(r["score_pp"]) for r in admissible)
    band = [r for r in admissible if float(r["score_pp"]) >= best_score - TIE_BAND_PP - 1e-12]
    winner = min(band, key=lambda r: (float(r["mean_trip_km"]), -float(r["score_pp"]), str(r["variant_id"])))
    if len(band) > 1:
        return str(winner["variant_id"]), "tiebreak_within_0.2pp_min_trip"
    return str(winner["variant_id"]), "max_score_admissible"


def select_main_claim(
    h3_c1: list[dict],
    h2_c1: list[dict],
    h4_c1: list[dict],
    h6_c1: list[dict],
    h3_c2: list[dict] | None = None,
    trip_cost_pct: float | None = None,
    energy_cost_pct: float | None = None,
) -> dict:
    """Evaluate preregistered A+/A/B/C decision rule and render exact English claim wording."""
    pos_h3 = [r for r in h3_c1 if r.get("p_holm", 1.0) < 0.05 and r["difference_pp"] > 0]
    neg_h3 = [r for r in h3_c1 if r.get("p_holm", 1.0) < 0.05 and r["difference_pp"] < 0]
    h2_pass = bool(h2_c1) and all(bool(r.get("non_inferior")) for r in h2_c1)

    def _fmt_cells(items: list[dict]) -> str:
        if not items:
            return "none"
        return ", ".join(f"{r['hazard_model']}-k{r['cuts']} ({r['budget_km']} km)" for r in items)

    cost_clause = ""
    if trip_cost_pct is not None and energy_cost_pct is not None:
        cost_clause = f" At intact network, mean shortest-path length is {trip_cost_pct:+.2f}% and weighted trip energy is {energy_cost_pct:+.2f}% relative to AG."
    elif trip_cost_pct is not None:
        cost_clause = f" At intact network, mean shortest-path length differs by {trip_cost_pct:+.2f}% relative to AG."

    if neg_h3:
        code = "C"
        sentence = (
            f"Physarum-guided networks underperformed A*-guided networks in {_fmt_cells(neg_h3)} "
            f"(Holm-adjusted p < 0.05); positive H3 cells: {_fmt_cells(pos_h3)}.{cost_clause}"
        )
        return dict(code=code, text=sentence, h2_pass=h2_pass, h3_pos=len(pos_h3), h3_neg=len(neg_h3), c2_replicated=False, h6_pos=0)

    if not pos_h3:
        code = "B"
        h4_pos_to = sum(1 for r in h4_c1 if r["reference"] == "TO" and r.get("p_holm", 1.0) < 0.05 and r["difference_pp"] > 0)
        h4_pos_mg = sum(1 for r in h4_c1 if r["reference"] == "MG" and r.get("p_holm", 1.0) < 0.05 and r["difference_pp"] > 0)
        h4_neg = sum(1 for r in h4_c1 if r.get("p_holm", 1.0) < 0.05 and r["difference_pp"] < 0)
        h4_desc = f"versus terrain-only ({h4_pos_to} significant gains) and MST/KMB ({h4_pos_mg} significant gains; {h4_neg} deficits in H4)"
        sentence = f"The Physarum-guided design is comparable to the A*-guided design (no significant H3 differences); {h4_desc}.{cost_clause}"
        return dict(code=code, text=sentence, h2_pass=h2_pass, h3_pos=0, h3_neg=0, c2_replicated=True, h6_pos=0)

    replicated = True
    if h3_c2 is not None:
        c2_map = {(r["hazard_model"], r["cuts"], r["budget_km"]): r for r in h3_c2}
        replicated = all(
            (key := (r["hazard_model"], r["cuts"], r["budget_km"])) in c2_map
            and c2_map[key]["difference_pp"] > 0
            for r in pos_h3
        )

    pos_h6 = [r for r in h6_c1 if r.get("p_holm", 1.0) < 0.05 and r["difference_pp"] > 0]
    neg_h6 = [r for r in h6_c1 if r.get("p_holm", 1.0) < 0.05 and r["difference_pp"] < 0]

    modes_desc = _fmt_cells(pos_h3)
    if h2_pass and replicated:
        if pos_h6 and not neg_h6:
            code = "A+"
            sentence = (
                f"The Physarum-guided design is more robust than both standard and diversity-tuned A* "
                f"designs under {modes_desc} while remaining non-inferior to AG at U-k3 and replicating direction in C2.{cost_clause}"
            )
        else:
            code = "A"
            sentence = (
                f"The Physarum-guided design is more robust than A*-guided design under {modes_desc} "
                f"(non-inferior at U-k3 and sign-replicated in C2); a diversity-tuned A* design achieves comparable robustness.{cost_clause}"
            )
    else:
        code = "B"
        reasons = []
        if not h2_pass:
            reasons.append("H2 non-inferiority margin not met")
        if h3_c2 is not None and not replicated:
            reasons.append("not all H3 C1 gains retained positive sign in C2")
        sentence = (
            f"Physarum-guided outperformed A*-guided under {modes_desc}, but pre-registered criteria for Claim A were not met "
            f"({'; '.join(reasons) or 'pending replication'}).{cost_clause}"
        )

    return dict(
        code=code,
        text=sentence,
        h2_pass=h2_pass,
        h3_pos=len(pos_h3),
        h3_neg=len(neg_h3),
        c2_replicated=replicated,
        h6_pos=len(pos_h6),
    )
