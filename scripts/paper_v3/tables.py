"""CSV + LaTeX booktabs tables, paper_numbers.json, and auto-generated paper text drafts."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np


def _read_csv(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _write_csv_and_tex(table_dir: Path, stem: str, columns: list[tuple[str, str]], rows: list[dict]) -> None:
    """Write matching CSV and LaTeX booktabs (.tex) files."""
    table_dir.mkdir(parents=True, exist_ok=True)
    csv_path = table_dir / f"{stem}.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, [key for key, _ in columns])
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k, "") for k, _ in columns})

    def _tex_esc(val) -> str:
        s = str(val if val is not None else "--")
        for old, new in (("\\", "\\textbackslash{}"), ("_", "\\_"), ("%", "\\%"), ("&", "\\&")):
            s = s.replace(old, new)
        return s

    align = "l" + "r" * max(0, len(columns) - 1)
    lines = [
        f"\\begin{{tabular}}{{{align}}}",
        "\\toprule",
        " & ".join(_tex_esc(lbl) for _, lbl in columns) + " \\\\",
        "\\midrule",
    ]
    for r in rows:
        lines.append(" & ".join(_tex_esc(r.get(k, "--")) for k, _ in columns) + " \\\\")
    lines.extend(["\\bottomrule", "\\end{tabular}"])
    (table_dir / f"{stem}.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _fmt(val, digits: int = 2, suffix: str = "") -> str:
    if val in (None, ""):
        return "--"
    try:
        x = float(val)
    except (TypeError, ValueError):
        return str(val)
    if not math.isfinite(x):
        return "--"
    return f"{x:.{digits}f}{suffix}"


def _mean_sd_str(vals: list[float], digits: int = 2) -> str:
    if not vals:
        return "--"
    if len(vals) == 1:
        return f"{vals[0]:.{digits}f}"
    return f"{np.mean(vals):.{digits}f} +- {np.std(vals, ddof=1):.{digits}f}"


def generate_tables_and_text(
    results_dir: Path,
    paper_dir: Path,
    proto_info: dict,
    claim_info: dict,
    meta: dict,
    kmb_identical: bool,
    failed_stages: list[str],
) -> None:
    """Build table1..table9, paper_numbers.json, paper_snippets_en.md, RESULTS_ru.md, and SUMMARY.md."""
    table_dir = paper_dir / "tables"
    table_dir.mkdir(parents=True, exist_ok=True)
    proto = proto_info["protocol"]
    sel_pg = json.loads((results_dir / "selection_PG.json").read_text(encoding="utf-8")) if (results_dir / "selection_PG.json").is_file() else {}
    sel_ad = json.loads((results_dir / "selection_AD.json").read_text(encoding="utf-8")) if (results_dir / "selection_AD.json").is_file() else {}
    pg_sel_params = sel_pg.get("selected", {})
    ad_sel_params = sel_ad.get("selected", {})

    comp_rows = _read_csv(results_dir / "comparison.csv")
    net_rows = _read_csv(results_dir / "networks.csv")
    mech_rows = _read_csv(results_dir / "mechanism.csv")
    abl_rows = _read_csv(results_dir / "ablation_pool.csv")
    exp_pg_rows = _read_csv(results_dir / "exploration_PG.csv")
    native_rows = _read_csv(results_dir / "native.csv")
    adapt_rows = _read_csv(results_dir / "adaptation.csv")
    bud_rows = _read_csv(results_dir / "budgets_450_600.csv")

    h1_rows = _read_csv(results_dir / "tests_H1_C1.csv")
    h2_rows = _read_csv(results_dir / "tests_H2_C1.csv")
    h3_rows = _read_csv(results_dir / "tests_H3_C1.csv")
    h4_rows = _read_csv(results_dir / "tests_H4_C1.csv")
    h6_rows = _read_csv(results_dir / "tests_H6_C1.csv")
    rep_rows = _read_csv(results_dir / "tests_C2_replication.csv")

    # Table 1: Parameters, search grid, and selection rules
    cr = proto["construction_rules"]
    t1_rows = [
        {"group": "Common Ring", "parameter": "guide_mode / separation", "value": f"{cr['guide_mode']}, {cr['ring_separation_m']} m", "role": "Shared across all methods"},
        {"group": "Common Ring", "parameter": "ring guide_penalty / range", "value": f"{cr['ring_guide_penalty']}, {cr['ring_guide_range_m']} m", "role": "Exclusive leg attraction"},
        {"group": "Common Length", "parameter": "budgets / tolerance", "value": f"{cr['budgets_km']} km, -{cr['tolerance_fraction_below']*100:.1f}%", "role": "Matched physical road length"},
        {"group": "A1 Grid (48)", "parameter": "steps (no pruning phase)", "value": "{250, 350, 500}", "role": "Exploration steps = steps"},
        {"group": "A1 Grid (48)", "parameter": "hull_margin / falloff (m)", "value": "{(10k,5k), (20k,10k)}", "role": "Local containment field"},
        {"group": "A1 Grid (48)", "parameter": "food_range_m / noise_rad", "value": "{10k, 30k} / {0.6, 0.3}", "role": "Agent foraging and turn noise"},
        {"group": "A1 Grid (48)", "parameter": "PG pool (p_pool, r_pool)", "value": "{(0.6, 3000), (2.0, 1000)}", "role": "Static pool attraction"},
        {"group": "A1 Selection", "parameter": "selected PG_sel", "value": pg_sel_params.get("variant_id", "pg_default"), "role": sel_pg.get("reason", "max score; 0.2 pp trip tiebreak")},
        {"group": "A2 Grid (9)", "parameter": "AD (f_div, r_div)", "value": "{1.5, 2, 3} x {1000, 2500, 5000}", "role": "Sequential diversity competitor"},
        {"group": "A2 Selection", "parameter": "selected AD_sel", "value": ad_sel_params.get("variant_id", "AG"), "role": sel_ad.get("reason", "max score; 0.2 pp trip tiebreak")},
    ]
    _write_csv_and_tex(table_dir, "table1_parameters", [
        ("group", "Group"), ("parameter", "Parameter"), ("value", "Value / Grid"), ("role", "Role / Selection"),
    ], t1_rows)

    # Table 2: Main C1 summary
    methods_show = ["PG", "AG", "AD", "MG", "TO"] if kmb_identical else ["PG", "AG", "AD", "MG", "KMB", "TO"]
    t2_rows = []
    comp_lu = {
        (r["method"], int(float(r["budget_km"])), r["hazard_model"], int(r["cuts"])): r
        for r in comp_rows
        if r["damage"] in ("intact", "shared_squares") and int(r["square_side_cells"]) in (0, 21)
    }
    for b in (500, 550):
        for m in methods_show:
            nets = [r for r in net_rows if r["method"] == m and int(float(r["budget_km"])) == b and r.get("dataset", "C1") == "C1"]
            tl_s = _mean_sd_str([float(r["TL_km"]) for r in nets if r.get("TL_km")], 1)
            rsh_s = _mean_sd_str([100.0 * float(r["ring_share"]) for r in nets if r.get("ring_share")], 1)
            tr_s = _mean_sd_str([float(r["intact_mean_trip_km"]) for r in nets if r.get("intact_mean_trip_km")], 1)
            en_s = _mean_sd_str([float(r["weighted_energy_kWh"]) for r in nets if r.get("weighted_energy_kWh")], 2)
            def _cell_pct(mod, k):
                rec = comp_lu.get((m, b, mod, k))
                if not rec:
                    return "--"
                val = 100.0 * float(rec["reachable_share"])
                if m == "PG" and rec.get("reachable_share_sd") not in (None, ""):
                    return f"{val:.2f} +- {100.0*float(rec['reachable_share_sd']):.2f}"
                return f"{val:.2f}"
            lbl = "MG/KMB" if (m == "MG" and kmb_identical) else m
            t2_rows.append(dict(
                budget_km=b, method=lbl, tl_km=tl_s, ring_share_pct=rsh_s, trip_km=tr_s,
                energy_kwh=en_s, u_k3=_cell_pct("U", 3), t_k3=_cell_pct("T", 3),
                t_k10=_cell_pct("T", 10), r_k3=_cell_pct("R", 3),
            ))
    _write_csv_and_tex(table_dir, "table2_main", [
        ("budget_km", "Budget"), ("method", "Method"), ("tl_km", "Length (km)"),
        ("ring_share_pct", "Ring (%)"), ("trip_km", "Intact trip (km)"), ("energy_kwh", "Energy (kWh)"),
        ("u_k3", "U-k3 (%)"), ("t_k3", "T-k3 (%)"), ("t_k10", "T-k10 (%)"), ("r_k3", "R-k3 (%)"),
    ], t2_rows)

    # Table 3: Hypothesis tests H1, H2, H3, H4, H6 + C2 column
    rep_map = {(r["family"], r["reference"], r["hazard_model"], int(r["cuts"]), int(float(r["budget_km"]))): r for r in rep_rows}
    t3_rows = []
    for r in h1_rows + h2_rows + h3_rows + h4_rows + h6_rows:
        fam = r["family"]
        key = (fam, r["reference"], r["hazard_model"], int(r["cuts"]), int(float(r["budget_km"])))
        rr = rep_map.get(key)
        c2_str = f"{float(rr['c2_diff_pp']):+.2f} (p={float(rr['c2_p_holm']):.3f})" if rr else "--"
        ci_str = f"[{float(r['lower_95_pp']):+.2f}, {float(r['upper_95_pp']):+.2f}]"
        p_adj = r.get("p_holm") if r.get("p_holm") not in (None, "") else r.get("lower_90_pp")
        ref_lbl = "MST/KMB" if (r["reference"] == "MG" and kmb_identical) else r["reference"]
        t3_rows.append(dict(
            family=fam, ref=ref_lbl, cell=f"{r['hazard_model']}-k{r['cuts']}",
            budget=int(float(r["budget_km"])), metric=r["metric"],
            diff_pp=f"{float(r['difference_pp']):+.2f}", ci_95=ci_str,
            p_adj=f"{float(p_adj):.4f}" if p_adj not in (None, "") else "--",
            rel_red=f"{100.0*float(r['rel_loss_reduction']):+.1f}%" if r.get("rel_loss_reduction") not in (None, "") and math.isfinite(float(r["rel_loss_reduction"])) else "--",
            c2=c2_str,
        ))
    _write_csv_and_tex(table_dir, "table3_tests", [
        ("family", "Family"), ("ref", "Ref"), ("cell", "Cell"), ("budget", "Budget"),
        ("metric", "Metric"), ("diff_pp", "Diff (pp)"), ("ci_95", "95% CI"),
        ("p_adj", "Holm p / L90"), ("rel_red", "Rel Loss Red"), ("c2", "C2 Rep"),
    ], t3_rows)

    # Table 4: Mechanism D2
    t4_rows = []
    for b in (500, 550):
        for m in methods_show:
            sub = [r for r in mech_rows if r["method"] == m and int(float(r["budget_km"])) == b]
            if not sub:
                continue
            lbl = "MG/KMB" if (m == "MG" and kmb_identical) else m
            t4_rows.append(dict(
                budget=b, method=lbl,
                exp_u=_mean_sd_str([float(r["exposure_U"]) for r in sub], 2),
                exp_t=_mean_sd_str([float(r["exposure_T"]) for r in sub], 2),
                exp_r=_mean_sd_str([float(r["exposure_R"]) for r in sub], 2),
                parallel=_mean_sd_str([100.0 * float(r["parallel_share"]) for r in sub], 1),
                ring_sep=_mean_sd_str([float(r["ring_sep_median_m"]) for r in sub if r.get("ring_sep_median_m") not in (None, "")], 0),
                vuln=_mean_sd_str([100.0 * float(r["ring_vulnerable_share"]) for r in sub if r.get("ring_vulnerable_share") not in (None, "")], 1),
                pairs_hit_t=_mean_sd_str([float(r["pairs_lost_per_hit_T"]) for r in sub if r.get("pairs_lost_per_hit_T") not in (None, "")], 2),
            ))
    _write_csv_and_tex(table_dir, "table4_mechanism", [
        ("budget", "Budget"), ("method", "Method"), ("exp_u", "Exp U"), ("exp_t", "Exp T"),
        ("exp_r", "Exp R"), ("parallel", "Parallel (%)"), ("ring_sep", "Ring sep (m)"),
        ("vuln", "Vuln (%)"), ("pairs_hit_t", "Pairs/hit (T)"),
    ], t4_rows)

    # Table 5: Pool Ablation
    t5_rows = []
    for r in abl_rows:
        if int(r["cuts"]) in (3, 10):
            t5_rows.append(dict(
                method=r["method"], budget=int(float(r["budget_km"])),
                cell=f"{r['hazard_model']}-k{r['cuts']}",
                reachable=_fmt(100.0 * float(r["reachable_share"]), 2),
                all_conn=_fmt(100.0 * float(r["all_connected_share"]), 2),
            ))
    _write_csv_and_tex(table_dir, "table5_ablation", [
        ("method", "Method"), ("budget", "Budget"), ("cell", "Cell"),
        ("reachable", "Reachable (%)"), ("all_conn", "All-6 Conn (%)"),
    ], t5_rows)

    # Table 6: Exploration Top 10
    sorted_exp = sorted(
        exp_pg_rows,
        key=lambda r: (str(r["admissible"]).lower() != "true", -float(r["score_pp"]), float(r["mean_trip_km"])),
    )[:10]
    t6_rows = [
        dict(
            variant=r["variant_id"], steps=r["steps"], margin=r["spawn_hull_margin_m"],
            food=r["food_range_m"], noise=r["exploration_noise_rad"],
            pool=f"{r['p_pool']}/{r['r_pool']}", admissible=r["admissible"],
            score=_fmt(r["score_pp"], 2), trip=_fmt(r["mean_trip_km"], 2),
        )
        for r in sorted_exp
    ]
    _write_csv_and_tex(table_dir, "table6_exploration_top10", [
        ("variant", "Variant"), ("steps", "Steps"), ("margin", "Margin"), ("food", "Food"),
        ("noise", "Noise"), ("pool", "Pool"), ("admissible", "Adm"), ("score", "Score (pp)"), ("trip", "Trip (km)"),
    ], t6_rows)

    # Table 7: Native Skeleton (D3)
    t7_rows = [
        dict(
            method=r["method"], budget=int(float(r["budget_km"])),
            cell=f"{r['hazard_model']}-k{r['cuts']}",
            tl_km=_fmt(r.get("mean_tl_km"), 1),
            reachable=_fmt(100.0 * float(r["reachable_share"]), 2),
            all_conn=_fmt(100.0 * float(r["all_connected_share"]), 2),
        )
        for r in native_rows
    ]
    _write_csv_and_tex(table_dir, "table7_native", [
        ("method", "Method"), ("budget", "Budget"), ("cell", "Cell"),
        ("tl_km", "Length (km)"), ("reachable", "Reachable (%)"), ("all_conn", "All-6 Conn (%)"),
    ], t7_rows)

    # Table 8: Post-closure Adaptation (D5)
    t8_rows = []
    for b in (500, 550):
        for m in ("AG_adapt", "TO_adapt", "PG_continue", "PG_restart"):
            sub = [r for r in adapt_rows if r["method"] == m and int(float(r["budget_km"])) == b and str(r.get("feasible", "True")).lower() == "true"]
            if not sub:
                continue
            t8_rows.append(dict(
                budget=b, method=m, n=len(sub),
                retained=_mean_sd_str([100.0 * float(r["retained_length_share"]) for r in sub], 1),
                new_km=_mean_sd_str([float(r["new_km"]) for r in sub], 1),
                reachable=_mean_sd_str([100.0 * float(r["reachable_share"]) for r in sub], 2),
            ))
    _write_csv_and_tex(table_dir, "table8_adaptation", [
        ("budget", "Budget"), ("method", "Method"), ("n", "N"),
        ("retained", "Retained (%)"), ("new_km", "New km"), ("reachable", "Closed U-k3 (%)"),
    ], t8_rows)

    # Table 9: Budgets 450/600 (D1)
    t9_rows = [
        dict(
            method=r["method"], budget=int(float(r["budget_km"])),
            cell=f"{r['hazard_model']}-k{r['cuts']}",
            feasible=f"{r['feasible_networks']}/{r['expected_networks']}",
            reachable=_fmt(100.0 * float(r["reachable_share"]), 2),
        )
        for r in bud_rows
    ]
    _write_csv_and_tex(table_dir, "table9_budgets", [
        ("method", "Method"), ("budget", "Budget"), ("cell", "Cell"),
        ("feasible", "Feasible"), ("reachable", "Reachable (%)"),
    ], t9_rows)

    # paper_numbers.json
    numbers = {
        "claim": claim_info,
        "selected_PG": pg_sel_params,
        "selected_AD": ad_sel_params,
        "key_comparisons": {
            f"{r['family']}_{r['reference']}_{r['hazard_model']}_k{r['cuts']}_{int(float(r['budget_km']))}": {
                "difference_pp": float(r["difference_pp"]),
                "ci_95_pp": [float(r["lower_95_pp"]), float(r["upper_95_pp"])],
                "p_value": float(r["p_value"]),
                "p_holm": float(r["p_holm"]) if r.get("p_holm") not in (None, "") else None,
            }
            for r in h1_rows + h3_rows + h6_rows
        },
        "main_table_rows": t2_rows,
        "ablation_rows": t5_rows,
        "native_summary": t7_rows,
        "adaptation_summary": t8_rows,
    }
    (paper_dir / "paper_numbers.json").write_text(json.dumps(numbers, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Determine key descriptive quantities from actual files
    def _val_str(family_rows, ref, mod, k, b):
        for r in family_rows:
            if r["reference"] == ref and r["hazard_model"] == mod and int(r["cuts"]) == k and int(float(r["budget_km"])) == b:
                return f"{float(r['difference_pp']):+.2f} pp (95% CI [{float(r['lower_95_pp']):+.2f}, {float(r['upper_95_pp']):+.2f}], p_holm={float(r['p_holm']):.4f})"
        return "not evaluated"

    u3_550 = _val_str(h3_rows, "AG", "U", 3, 550)
    t10_550 = _val_str(h3_rows, "AG", "T", 10, 550)
    r3_550 = _val_str(h3_rows, "AG", "R", 3, 550)
    ad_t10_550 = _val_str(h6_rows, "AD", "T", 10, 550)

    mech_ok = ""
    pg_m550 = [r for r in mech_rows if r["method"] == "PG" and int(float(r["budget_km"])) == 550]
    ag_m550 = [r for r in mech_rows if r["method"] == "AG" and int(float(r["budget_km"])) == 550]
    if pg_m550 and ag_m550:
        pg_exp_t = float(np.mean([float(r["exposure_T"]) for r in pg_m550]))
        ag_exp_t = float(ag_m550[0]["exposure_T"])
        pg_par = 100.0 * float(np.mean([float(r["parallel_share"]) for r in pg_m550]))
        ag_par = 100.0 * float(ag_m550[0]["parallel_share"])
        mech_ok = (
            f"At 550 km, PG yields terrain-weighted exposure_T = {pg_exp_t:.2f} vs AG {ag_exp_t:.2f}, "
            f"and non-adjacent parallel corridor share = {pg_par:.1f}% vs AG {ag_par:.1f}%."
        )

    # paper_snippets_en.md
    snippets = f"""# Auto-Generated Manuscript Snippets (paper_v3)

## Model
Road skeletons are extracted using a **Physarum-inspired agent model (Jones-type)** configured as `{pg_sel_params.get('variant_id', 'pg_default')}` (steps={pg_sel_params.get('steps', 350)}, exploration_steps=steps without pruning phase, spawn_hull_margin_m={pg_sel_params.get('spawn_hull_margin_m', 10000)}, territory_falloff_m={pg_sel_params.get('territory_falloff_m', 5000)}, food_range_m={pg_sel_params.get('food_range_m', 10000)}, exploration_noise_rad={pg_sel_params.get('exploration_noise_rad', 0.6)}). Our discrete-grid formulation introduces explicit algorithmic departures from Jones (2010): (i) a quasi-static terrain-geodesic chemoattractant field $w \\exp(-d/\\lambda)$ computed along shortest traversable surface paths; (ii) no one-agent-per-cell exclusion constraint; (iii) stochastic heading perturbation; (iv) fixed step count without convergence stopping criterion; (v) mixed agent seeding with half of the population initialized around terminals; and (vi) a distance penalty outside the station convex-hull margin.

## Network Design & Pool Rule
All compared strategies share identical closed 6-station ring rules (`station_tour`, `guide_mode='exclusive'`, `ring_separation_m=6000` m, `guide_penalty=0.6`, `guide_range_m=3000` m) and matched total length bands (`500` and `550` km within `-0.5%`), selecting the two-edge-connected union minimizing intact mean shortest-path length. Candidate path pools match the design method: PG draws 15 static A* routes on `guided_surface(S, skeleton, p_pool={pg_sel_params.get('p_pool', 0.6)}, r_pool={pg_sel_params.get('r_pool', 3000)})` (falling back to shared A* routes if infeasible, flagged by `pool_fallback`); AG and TO keep the unguided baseline A* pool; MG/KMB use shared fallback because their sparse tree pools cannot satisfy the 500/550 km bands; and AD serves as a tuned diversity competitor (`{ad_sel_params.get('variant_id', 'AG')}`).

## Variant Selection
Forty-eight candidate PG configurations and nine AD configurations were evaluated strictly on isolated tuning seeds (`20000-20009`, `area_seed 88101-88103`) before touching fresh confirmation (`40000-40049`) and replication (`41000-41029`) data. Selection chose `{pg_sel_params.get('variant_id', 'pg_default')}` ({sel_pg.get('reason', 'rule')}) and `{ad_sel_params.get('variant_id', 'AG')}` ({sel_ad.get('reason', 'rule')}) among admissible candidates (`100%` own-pool feasibility and intact mean trip <= 1.10x AG).

## Hazard Models & Statistics
We evaluate spatial 21x21-cell (5.04 km) footprints within 5 km of the terminal convex hull under three probability laws: Uniform (`U`), Terrain-difficulty weighted (`T`, $p \\propto c - 1$), and Diviner rockiness weighted (`R`, $p \\propto \\text{{rock\\_fraction}}$). Two-stage paired bootstrap (`seeds x trials`, `B = {proto['sample_sizes']['bootstrap_draws']}`) provides two-sided p-values and Holm-Bonferroni adjusted significance within each pre-registered hypothesis family (`H1, H2, H3, H4, H6`).

## Results ({claim_info['code']})
{claim_info['text']}
Selected cells (C1): U-k3 (550 km): {u3_550}; T-k10 (550 km): {t10_550}; R-k3 (550 km): {r3_550}; PG vs AD on T-k10 (550 km): {ad_t10_550}.

## Mechanism
{mech_ok or "D2 mechanism table summarizes terrain exposure, parallel link share, and pairs lost per hit."}

## Limitations
Single lunar site (Aristarchus plateau), six fixed terminals, 240 m grid discretization, idealized square hazard footprints, and Jones-type algorithmic modifications. The own-pool design rule was formulated after diagnosing pool asymmetry in budget_v2 (explicitly quantified via pool ablation). Pilot tests on tuning seeds explored several directions that yielded no advantage (post-closure adaptation vs A*, trace-pruned native skeletons at ~500 km, multi-seed trace averaging, and 1-3 cell closures); full independent evaluations of native trimming (D3) and post-closure adaptation (D5) are reported in Tables 7 and 8.

## Captions
- **Figure 1**: Aristarchus plateau study domain showing >25 deg slope barriers, restricted geology, stations B-M-V1-V2-C-A, and the <= 5 km hazard centre pool.
- **Figure 2**: Four-stage PG_sel construction pipeline at 550 km: 350-step trail density, extracted `skeleton_core`, exclusive tour legs, and final two-edge-connected network.
- **Figure 3**: Matched 550 km road networks (AG, AD, TO, median PG seed) overlaid on terrain-difficulty hazard density T, highlighting vulnerable ring legs (< 5.04 km).
- **Figure 4 / 4b**: Reachable terminal pair share versus number of 5.04 km square closures (`k=0..10`) under U, T, R at 550 km (Fig. 4) and 500 km (Fig. 4b); shaded bands show PG 95% CIs.
- **Figure 5**: Forest plot of paired differences (PG minus AG, AD, MG/KMB, TO) across the 12-cell evaluation grid for C1 and C2 with Holm-adjusted markers.
- **Figure 6**: Scale heatmaps of PG - AG reachable share difference (pp) across closure size (1, 3, 7, 21 cells) and count (1, 3, 5, 10).
- **Figure 7**: Trade-off between intact mean shortest-path distance and outage availability (U-k3 and T-k10 at 550 km).
- **Figure 8**: Spatial vulnerability mechanism metrics (`exposure_T`, `parallel_share`, `pairs_lost_per_hit_T`) at 550 km.
- **Figure 9**: A1 tuning exploration across 48 PG configurations (admissible, inadmissible, and selected variant).
- **Figure 10**: Pool ablation comparing PG own-guided pool, PG shared pool, PG default, AG, and TO.
- **Figure 11**: Unbudgeted and trace-trimmed native Physarum skeletons (D3) vs ring+pool designs.
- **Figure 12**: Sensitivity to ring separation threshold (2.4-8.0 km) across methods (D4).
- **Figure 13**: Post-closure network adaptation (`AG`, `TO`, `PG_continue`, `PG_restart`) retention, new length, and closed-map availability (D5).
- **Figure 14**: Budget sensitivity (`450, 500, 550, 600` km) on U-k3 and T-k10 (D1).
"""
    (paper_dir / "paper_snippets_en.md").write_text(snippets, encoding="utf-8")

    # RESULTS_ru.md
    ru_md = f"""# Итоги расчёта `paper_v3`

- **Выбранный вариант PG**: `{pg_sel_params.get('variant_id', 'pg_default')}` (правило выбора: `{sel_pg.get('reason', '')}`).
- **Выбранный соперник AD**: `{ad_sel_params.get('variant_id', 'AG')}` (правило выбора: `{sel_ad.get('reason', '')}`).
- **Автоматическая формулировка ({claim_info['code']})**: {claim_info['text']}
- **Контрольные ячейки C1 (550 км)**: U-k3 `{u3_550}`, T-k10 `{t10_550}`, R-k3 `{r3_550}`, PG−AD на T-k10 `{ad_t10_550}`.
- **Неудобные факты и ограничения**: правило «своего пула» сгладило перекос старой версии, а не привело к доминированию слизевика во всех режимах (на каменистости R и при малых квадратах 1–3 ячейки перевес отсутствует или отрицателен); в абляции и D3/D5 видны цена по длине поездки (`trip_km`) и поведение при обрезке/перестройке. Подробные таблицы приведены в `paper/tables/` и `results/budget_v3/`.
"""
    (paper_dir / "RESULTS_ru.md").write_text(ru_md, encoding="utf-8")

    # SUMMARY.md (strictly <= 15 lines)
    c1_t10 = next((r for r in h3_rows if r["hazard_model"] == "T" and int(r["cuts"]) == 10 and int(float(r["budget_km"])) == 550), None)
    c2_h3 = _read_csv(results_dir / "tests_H3_C2.csv")
    c2_t10 = next((r for r in c2_h3 if r["hazard_model"] == "T" and int(r["cuts"]) == 10 and int(float(r["budget_km"])) == 550), None)
    summary_lines = [
        f"# Summary ({'PROVISIONAL' if meta.get('provisional') else 'FINAL'})",
        f"Claim ({claim_info['code']}): {claim_info['text']}",
        f"PG_sel: {pg_sel_params.get('variant_id', 'pg_default')} ({sel_pg.get('reason', '')}) | AD_sel: {ad_sel_params.get('variant_id', 'AG')}",
        f"C1 550 km U-k3 (PG-AG): {u3_550}",
        f"C1 550 km T-k10 (PG-AG): {t10_550}",
        f"C2 550 km T-k10 (PG-AG): {float(c2_t10['difference_pp']):+.2f} pp (p_holm={float(c2_t10['p_holm']):.4f})" if c2_t10 else "C2: not run / pending",
        f"MG vs KMB collapsed: {kmb_identical}",
        f"Results dir: {results_dir.as_posix()} | Tables: {(paper_dir / 'tables').as_posix()} | Figures: {(paper_dir / 'figures').as_posix()}",
        f"Text drafts: {(paper_dir / 'paper_snippets_en.md').as_posix()}, {(paper_dir / 'RESULTS_ru.md').as_posix()}, {(paper_dir / 'paper_numbers.json').as_posix()}",
        f"Failed stages: {', '.join(failed_stages) if failed_stages else 'none'}",
    ]
    (paper_dir / "SUMMARY.md").write_text("\n".join(summary_lines[:15]) + "\n", encoding="utf-8")
