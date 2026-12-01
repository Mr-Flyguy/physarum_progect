"""Publication figures (fig15-fig18 PNG+PDF), tables (table10-table11 MD+TeX+CSV), paper_numbers_v4.json, and RESULTS_v4_ru.md."""

from __future__ import annotations

import csv
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import patheffects as pe, pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from scripts.paper_v3.figures import STYLE_MAP, _configure_rc

from .helpers import read_csv_typed, write_csv_rows, write_json_lf


V4_COLORS = {
    "PG_sel": "#009E73",
    "PG_bal": "#006B4E",
    "PG_v3": "#2CA02C",
    "PG_default": "#004D40",
    "AG": STYLE_MAP["AG"]["color"],
    "AD": STYLE_MAP["AD"]["color"],
    "MG": STYLE_MAP["MG"]["color"],
    "TO": STYLE_MAP["TO"]["color"],
}

V4_MARKERS = {
    "PG_sel": "o",
    "PG_bal": "D",
    "PG_v3": "^",
    "PG_default": "s",
    "AG": "s",
    "AD": "D",
    "MG": "^",
    "TO": "P",
}

V4_LS = {
    "PG_sel": "-",
    "PG_bal": "--",
    "PG_v3": "-.",
    "PG_default": ":",
    "AG": "-",
    "AD": "--",
    "MG": "-.",
    "TO": ":",
}


def _save_fig_v4(fig, fig_dir: Path, name: str, provenance: dict) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    subj = f"profile={provenance['profile']} commit={provenance['git_commit']} proto={provenance['protocol_sha256']}"
    png_meta = {"Title": name, "Description": subj}
    pdf_meta = {"Title": name, "Subject": subj}
    fig.savefig(fig_dir / f"{name}.png", dpi=300, bbox_inches="tight", pad_inches=0.06, facecolor="white", metadata=png_meta)
    fig.savefig(fig_dir / f"{name}.pdf", bbox_inches="tight", pad_inches=0.06, facecolor="white", metadata=pdf_meta)
    plt.close(fig)


def _display_pg_series(role_to_variant: dict[str, str]) -> list[tuple[str, str, str]]:
    """Collapse identical PG role variant_ids into distinct series (canonical_role, variant_id, display_label)."""
    by_vid: dict[str, list[str]] = {}
    for role in ("PG_sel", "PG_bal", "PG_v3", "PG_default"):
        vid = role_to_variant.get(role)
        if vid:
            by_vid.setdefault(vid, []).append(role)
    out = []
    for vid, roles in by_vid.items():
        canon = roles[0]
        lbl = " = ".join(roles) if len(roles) > 1 else roles[0]
        out.append((canon, vid, lbl))
    return out


def fig15_hazard_domain_sensitivity(
    sweep_rows: list[dict],
    role_to_variant: dict[str, str],
    fig_dir: Path,
    provenance: dict,
) -> None:
    """Difference vs AG across hazard zone radii 5-30 km by budget (500/550), model (U/T/R), and k (3/10)."""
    if not sweep_rows:
        return
    _configure_rc()
    radii_km = sorted({float(r["radius_m"]) / 1000.0 for r in sweep_rows})
    pg_series = _display_pg_series(role_to_variant)
    ctrl_series = [("AD", "AD", "AD"), ("MG", "MG", "MG"), ("TO", "TO", "TO")]
    series = pg_series + ctrl_series

    row_specs = [(500, 3), (500, 10), (550, 3), (550, 10)]
    models = ("U", "T", "R")
    model_titles = {"U": "Uniform (U)", "T": "Terrain difficulty (T)", "R": "Rockiness (R)"}

    fig, axes = plt.subplots(4, 3, figsize=(7.16, 7.6), sharex=True, sharey="row")
    fig.subplots_adjust(left=0.09, right=0.985, top=0.93, bottom=0.12, wspace=0.10, hspace=0.20)

    for r_idx, (b, k) in enumerate(row_specs):
        for c_idx, mod in enumerate(models):
            ax = axes[r_idx, c_idx]
            ax.axhline(0.0, color="#333333", linestyle="--", linewidth=0.9, zorder=1)
            ax.axvline(5.0, color="#999999", linestyle=":", linewidth=0.8, zorder=1)
            ax.axvline(20.0, color="#999999", linestyle=":", linewidth=0.8, zorder=1)
            for canon, arm_key, lbl in series:
                sub = [
                    row for row in sweep_rows
                    if (row["arm"] == canon or row.get("variant_id") == arm_key)
                    and int(row["budget_km"]) == b
                    and int(row["cuts"]) == k
                    and row["hazard_model"] == mod
                    and row["difference_pp"] is not None
                ]
                if not sub:
                    continue
                sub.sort(key=lambda r: float(r["radius_m"]))
                xs = [float(r["radius_m"]) / 1000.0 for r in sub]
                ys = [float(r["difference_pp"]) for r in sub]
                lo = [float(r["lower_95_pp"]) for r in sub]
                hi = [float(r["upper_95_pp"]) for r in sub]
                col = V4_COLORS[canon]
                ax.fill_between(xs, lo, hi, color=col, alpha=0.12, zorder=2)
                ax.plot(
                    xs, ys,
                    label=lbl if (r_idx == 0 and c_idx == 0) else None,
                    color=col, linestyle=V4_LS[canon], marker=V4_MARKERS[canon],
                    linewidth=1.5 if canon.startswith("PG") else 1.2, markersize=3.5, zorder=4 if canon.startswith("PG") else 3,
                )
            if r_idx == 0:
                ax.set_title(model_titles[mod], fontsize=9.0, fontweight="semibold")
            if c_idx == 0:
                ax.set_ylabel(f"{b} km, k={k}\nDiff vs AG (pp)", fontsize=8.0)
            ax.grid(True, linestyle=":", linewidth=0.55, alpha=0.55)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            if len(radii_km) >= 2:
                ax.set_xticks(radii_km)
                ax.set_xticklabels([f"{x:g}" for x in radii_km], fontsize=7.0, rotation=30 if len(radii_km) > 3 else 0, ha="right" if len(radii_km) > 3 else "center")

    fig.supxlabel("Hazard centre domain radius R (km)", fontsize=8.5, y=0.065)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=7.8, bbox_to_anchor=(0.5, 0.005))
    _save_fig_v4(fig, fig_dir, "fig15_hazard_domain_sensitivity", provenance)


def fig16_forest_v3_v4(
    v3_h3_path: Path,
    v4_tests: list[dict],
    fig_dir: Path,
    provenance: dict,
) -> None:
    """Side-by-side 12-cell forest plot: v3 D5, v4 F3 (D5), v4 F1 (D20), v4 F2b (PG_bal D5), v4 F2a (PG_bal D20)."""
    _configure_rc()
    v3_rows = read_csv_typed(
        v3_h3_path,
        float_cols=("difference_pp", "lower_95_pp", "upper_95_pp", "p_holm"),
        int_cols=("cuts", "budget_km"),
    )
    cells = [(m, k, b) for m in ("U", "T", "R") for k in (3, 10) for b in (500, 550)]
    y_pos = np.arange(len(cells), dtype=float)
    y_labels = [f"{m}-k{k} ({b})" for m, k, b in cells]

    v3_map = {(r["hazard_model"], r["cuts"], r["budget_km"]): r for r in v3_rows}
    f3_map = {(r["model"], r["k"], r["budget_km"]): r for r in v4_tests if r["family"] == "F3"}
    f1_map = {(r["model"], r["k"], r["budget_km"]): r for r in v4_tests if r["family"] == "F1"}
    f2b_map = {(r["model"], r["k"], r["budget_km"]): r for r in v4_tests if r["family"] == "F2b"}
    f2a_map = {(r["model"], r["k"], r["budget_km"]): r for r in v4_tests if r["family"] == "F2a"}

    panels = [
        ("v3 PG_v3 (D5)", v3_map, "#1f77b4", "holm"),
        ("F3: PG_v3 (D5)", f3_map, V4_COLORS["PG_v3"], "holm"),
        ("F1: PG_sel (D20)", f1_map, V4_COLORS["PG_sel"], "holm"),
        ("F2b: PG_bal (D5)", f2b_map, V4_COLORS["PG_bal"], "holm"),
        ("F2a: PG_bal (D20)", f2a_map, "#0072B2", "ni"),
    ]

    fig, axes = plt.subplots(1, 5, figsize=(7.16, 4.7), sharey=True)
    fig.subplots_adjust(left=0.13, right=0.985, top=0.84, bottom=0.14, wspace=0.12)

    for col_idx, (ax, (ttl, rmap, col, mode)) in enumerate(zip(axes, panels)):
        ax.axvline(0.0, color="#333333", linestyle="--", linewidth=0.9, zorder=1)
        if mode == "ni":
            ax.axvline(-2.0, color="#D55E00", linestyle=":", linewidth=1.0, zorder=1)
        for idx, cell in enumerate(cells):
            r = rmap.get(cell)
            if r is None:
                continue
            d = float(r["difference_pp"])
            lo = float(r["lower_95_pp"])
            hi = float(r["upper_95_pp"])
            if mode == "holm":
                filled = r.get("p_holm") is not None and float(r["p_holm"]) < 0.05
                fmt = "o" if filled else "s"
            else:
                filled = bool(r.get("non_inferior"))
                fmt = "D" if filled else "s"
            ax.errorbar(
                d, idx,
                xerr=[[max(0.0, d - lo)], [max(0.0, hi - d)]],
                fmt=fmt, ms=4.2, color=col, elinewidth=1.2, capsize=2,
                markerfacecolor=col if filled else "white", zorder=4,
            )
        ax.set_yticks(y_pos)
        ax.set_yticklabels(y_labels)
        ax.invert_yaxis()
        ax.grid(axis="x", linestyle=":", linewidth=0.55, alpha=0.55)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.set_title(ttl, fontsize=8.3, fontweight="semibold")

    fig.supxlabel("Reachable pair share difference PG - AG (pp, 95% CI)", fontsize=8.5, y=0.05)
    handles = [
        Line2D([], [], marker="o", color="#19343a", lw=1.2, markersize=4.5, label="Filled = Holm p < 0.05"),
        Line2D([], [], marker="s", color="#19343a", markerfacecolor="white", lw=1.2, markersize=4.5, label="Open = non-sig / NI fail"),
        Line2D([], [], marker="D", color="#0072B2", lw=1.2, markersize=4.5, label="Filled diamond = L90 > -2 pp (NI)"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, fontsize=7.6, bbox_to_anchor=(0.54, 0.985))
    _save_fig_v4(fig, fig_dir, "fig16_forest_v3_v4", provenance)


def fig17_pareto_domains(
    exp_rows: list[dict],
    selection_info: dict,
    fig_dir: Path,
    provenance: dict,
) -> None:
    """Scatter score5 (X) vs score20 (Y) across 48 PG variants + AG(0,0), MG, TO, AD."""
    if not exp_rows:
        return
    _configure_rc()
    fig, ax = plt.subplots(figsize=(5.6, 4.5))
    ax.axhline(0.0, color="#666666", linestyle="--", linewidth=0.8, zorder=1)
    ax.axvline(0.0, color="#666666", linestyle="--", linewidth=0.8, zorder=1)

    pg_rows = [r for r in exp_rows if r.get("arm_type") == "PG"]
    adm_rows = [r for r in pg_rows if r.get("admissible")]
    inadm_rows = [r for r in pg_rows if not r.get("admissible")]

    if inadm_rows:
        ax.scatter(
            [float(r["score5_pp"]) for r in inadm_rows],
            [float(r["score20_pp"]) for r in inadm_rows],
            s=32, marker="x", color="#999999", linewidths=1.0, label="Inadmissible PG", zorder=2,
        )
    if adm_rows:
        ax.scatter(
            [float(r["score5_pp"]) for r in adm_rows],
            [float(r["score20_pp"]) for r in adm_rows],
            s=36, marker="o", color="#56B4E9", edgecolors="#19343a", lw=0.6, label="Admissible PG", zorder=3,
        )

    # Controls: AG (0,0), MG, TO, AD
    ax.scatter([0.0], [0.0], s=75, marker="s", color=V4_COLORS["AG"], edgecolors="#19343a", lw=0.9, label="AG (0, 0)", zorder=5)
    for ctrl in ("MG", "TO", "AD"):
        c_row = next((r for r in exp_rows if r.get("variant_id") == ctrl), None)
        if c_row is not None and c_row.get("score5_pp") is not None and c_row.get("score20_pp") is not None:
            ax.scatter(
                [float(c_row["score5_pp"])],
                [float(c_row["score20_pp"])],
                s=75, marker=V4_MARKERS[ctrl], color=V4_COLORS[ctrl], edgecolors="#19343a", lw=0.9, label=ctrl, zorder=5,
            )

    # Highlight PG_sel, PG_bal, PG_v3, PG_default grouped by variant_id so labels never collide
    role_to_vid = selection_info["role_to_variant"]
    by_vid: dict[str, list[str]] = {}
    for role in ("PG_sel", "PG_bal", "PG_v3", "PG_default"):
        by_vid.setdefault(role_to_vid[role], []).append(role)
    by_id = {str(r["variant_id"]): r for r in pg_rows}
    offsets = [(8, 8), (8, -14), (-62, 10), (-62, -14)]
    for idx, (vid, roles) in enumerate(by_vid.items()):
        r = by_id.get(vid)
        if r is None:
            continue
        x, y = float(r["score5_pp"]), float(r["score20_pp"])
        canon = roles[0]
        lbl = " = ".join(roles)
        ax.scatter(
            [x], [y], s=140, marker="*", color=V4_COLORS[canon], edgecolors="#19343a", lw=0.9,
            label=lbl, zorder=7,
        )
        ox, oy = offsets[idx % len(offsets)]
        ha = "left"
        if x > 2.0:
            ox = -abs(ox) - 6
            ha = "right"
        ax.annotate(
            lbl, xy=(x, y), xytext=(ox, oy), textcoords="offset points", ha=ha,
            fontsize=7.6, fontweight="bold", color="#19343a",
            path_effects=[pe.withStroke(linewidth=2.2, foreground="white")],
            arrowprops={"arrowstyle": "-", "color": "#555555", "lw": 0.7}, zorder=8,
        )

    ax.margins(x=0.14, y=0.14)
    ax.set_xlabel("Tuning score on D5: PG - AG (pp)")
    ax.set_ylabel("Tuning score on D20: PG - AG (pp)")
    ax.set_title("Tuning Domain Trade-off: Near-Station (D5) vs Wide (D20)", fontsize=9.0, fontweight="semibold")
    ax.grid(True, linestyle=":", linewidth=0.55, alpha=0.55)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.32), ncol=3, frameon=False, fontsize=7.6)
    _save_fig_v4(fig, fig_dir, "fig17_pareto_domains", provenance)


def fig18_exposure_mechanism(
    exp_mech_rows: list[dict],
    role_to_variant: dict[str, str],
    fig_dir: Path,
    provenance: dict,
) -> None:
    """Exposure (sum p_hit * road_km) vs reachable_share (%) at k=10 across D5 and D20 (U/T/R)."""
    if not exp_mech_rows:
        return
    _configure_rc()
    pg_series = _display_pg_series(role_to_variant)
    all_arms = pg_series + [("AG", "AG", "AG"), ("AD", "AD", "AD"), ("MG", "MG", "MG"), ("TO", "TO", "TO")]

    fig, axes = plt.subplots(2, 3, figsize=(7.16, 4.9), sharey="row")
    fig.subplots_adjust(left=0.09, right=0.985, top=0.91, bottom=0.20, wspace=0.14, hspace=0.28)
    models = ("U", "T", "R")
    zones = ("D5", "D20")
    model_names = {"U": "Uniform (U)", "T": "Terrain difficulty (T)", "R": "Rockiness (R)"}
    budget_markers = {500: "^", 550: "o"}

    for r_idx, zone in enumerate(zones):
        for c_idx, mod in enumerate(models):
            ax = axes[r_idx, c_idx]
            for canon, arm_key, lbl in all_arms:
                col = V4_COLORS[canon]
                for idx_b, b in enumerate((500, 550)):
                    rec = next(
                        (
                            row for row in exp_mech_rows
                            if (row["arm"] == canon or row.get("variant_id") == arm_key)
                            and row["zone"] == zone
                            and row["model"] == mod
                            and int(row["k"]) == 10
                            and int(row["budget_km"]) == b
                        ),
                        None,
                    )
                    if rec is None or rec.get("exposure") is None or rec.get("reachable_share") is None:
                        continue
                    ax.scatter(
                        [float(rec["exposure"])],
                        [100.0 * float(rec["reachable_share"])],
                        s=48 if b == 550 else 42,
                        marker=budget_markers[b],
                        color=col,
                        edgecolors="#19343a",
                        lw=0.7,
                        alpha=0.92 if b == 550 else 0.72,
                        label=lbl if (r_idx == 0 and c_idx == 0 and idx_b == 1) else None,
                        zorder=4 if canon.startswith("PG") else 3,
                    )
            if r_idx == 0:
                ax.set_title(model_names[mod], fontsize=9.0, fontweight="semibold")
            if c_idx == 0:
                ax.set_ylabel(f"{zone} (k=10)\nReachable pairs (%)", fontsize=8.0)
            ax.grid(True, linestyle=":", linewidth=0.55, alpha=0.55)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

    fig.supxlabel("Hazard exposure sum over road cells (km covered per square)", fontsize=8.5, y=0.105)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    handles.extend([
        Line2D([], [], marker="^", color="#555555", linestyle="", markersize=5.2, label="500 km"),
        Line2D([], [], marker="o", color="#555555", linestyle="", markersize=5.2, label="550 km"),
    ])
    labels.extend(["500 km", "550 km"])
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False, fontsize=7.6, bbox_to_anchor=(0.5, 0.005))
    _save_fig_v4(fig, fig_dir, "fig18_exposure_mechanism", provenance)


def _write_md_and_tex_table(
    table_dir: Path,
    stem: str,
    title: str,
    columns: list[tuple[str, str]],
    rows: list[dict],
    provenance: dict,
) -> None:
    table_dir.mkdir(parents=True, exist_ok=True)
    write_csv_rows(table_dir / f"{stem}.csv", [k for k, _ in columns], rows, provenance)

    # Markdown table with provenance header
    md_lines = [
        f"# {title}",
        "",
        f"<!-- profile={provenance['profile']} git_commit={provenance['git_commit']} protocol_sha256={provenance['protocol_sha256']} -->",
        f"- **Profile**: `{provenance['profile']}` | **Commit**: `{provenance['git_commit'][:12]}` | **Protocol SHA-256**: `{provenance['protocol_sha256']}`",
        "",
        "| " + " | ".join(lbl for _, lbl in columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for r in rows:
        md_lines.append("| " + " | ".join(str(r.get(k, "--")) for k, _ in columns) + " |")
    with (table_dir / f"{stem}.md").open("w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(md_lines) + "\n")

    # LaTeX booktabs table with provenance comment
    def _tex_esc(val) -> str:
        s = str(val if val is not None else "--")
        for old, new in (("\\", "\\textbackslash{}"), ("_", "\\_"), ("%", "\\%"), ("&", "\\&")):
            s = s.replace(old, new)
        return s

    align = "l" + "r" * max(0, len(columns) - 1)
    tex_lines = [
        f"% profile={provenance['profile']} git_commit={provenance['git_commit']} protocol_sha256={provenance['protocol_sha256']}",
        f"\\begin{{tabular}}{{{align}}}",
        "\\toprule",
        " & ".join(_tex_esc(lbl) for _, lbl in columns) + " \\\\",
        "\\midrule",
    ]
    for r in rows:
        tex_lines.append(" & ".join(_tex_esc(r.get(k, "--")) for k, _ in columns) + " \\\\")
    tex_lines.extend(["\\bottomrule", "\\end{tabular}"])
    with (table_dir / f"{stem}.tex").open("w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(tex_lines) + "\n")


def _fmt_num(val, digits: int = 2, suffix: str = "") -> str:
    if val is None or val == "":
        return "--"
    x = float(val)
    if not math.isfinite(x):
        return "--"
    return f"{x:.{digits}f}{suffix}"


def _fmt_signed(val, digits: int = 2, suffix: str = "") -> str:
    if val is None or val == "":
        return "--"
    x = float(val)
    if not math.isfinite(x):
        return "--"
    return f"{x:+.{digits}f}{suffix}"


def generate_v4_reports(
    results_dir: Path,
    paper_dir: Path,
    protocol_info: dict,
    profile_name: str,
    selection_info: dict,
    test_rows: list[dict],
    test_summary: dict,
    cost_rows: list[dict],
    exp_mech_rows: list[dict],
    sweep_rows: list[dict],
    exp_rows: list[dict],
    repo_root: Path,
) -> None:
    """Build fig15-fig18, table10_v4/table11_v4, paper_numbers_v4.json, and fully data-driven RESULTS_v4_ru.md."""
    provenance = {
        "profile": profile_name,
        "git_commit": protocol_info["git_commit"],
        "protocol_sha256": protocol_info["protocol_sha256"],
    }
    fig_dir = paper_dir / "figures"
    table_dir = paper_dir / "tables"

    fig15_hazard_domain_sensitivity(sweep_rows, selection_info["role_to_variant"], fig_dir, provenance)
    fig16_forest_v3_v4(repo_root / "results/budget_v3/tests_H3_C1.csv", test_rows, fig_dir, provenance)
    fig17_pareto_domains(exp_rows, selection_info, fig_dir, provenance)
    fig18_exposure_mechanism(exp_mech_rows, selection_info["role_to_variant"], fig_dir, provenance)

    # table10_v4: F1-F4 hypothesis results (all F1, F2a, F2b, F3, F4 rows)
    t10_rows = []
    for r in test_rows:
        if r["family"] == "DESC":
            continue
        p_adj_str = (
            f"L90={float(r['lower_90_pp']):+.2f} ({'PASS' if r['non_inferior'] else 'FAIL'})"
            if r["family"] == "F2a"
            else f"{float(r['p_holm']):.4f}{'*' if r['significant_05'] else ''}"
        )
        t10_rows.append({
            "family": r["family"],
            "arm": r["arm"],
            "zone": r["zone"],
            "cell": f"{r['model']}-k{r['k']}",
            "budget": r["budget_km"],
            "pg_pct": _fmt_num(100.0 * float(r["pg_mean"]), 2),
            "ag_pct": _fmt_num(100.0 * float(r["control_mean"]), 2),
            "diff_pp": _fmt_signed(r["difference_pp"], 2),
            "ci_95": r["ci_95"],
            "p_value": f"{float(r['p_value']):.4f}",
            "adj_or_ni": p_adj_str,
        })
    _write_md_and_tex_table(
        table_dir,
        "table10_v4",
        "Table 10 (paper_v4): Confirmation Hypothesis Families F1-F4 (PG vs AG)",
        [
            ("family", "Family"), ("arm", "Arm"), ("zone", "Zone"), ("cell", "Cell"),
            ("budget", "Budget"), ("pg_pct", "PG (%)"), ("ag_pct", "AG (%)"),
            ("diff_pp", "Diff (pp)"), ("ci_95", "95% CI"), ("p_value", "p"), ("adj_or_ni", "Holm p / NI"),
        ],
        t10_rows,
        provenance,
    )

    # table11_v4: Costs, out-of-reach, energy, and surviving-pair detour
    t11_rows = [
        {
            "budget": r["budget_km"],
            "arm": r["arm"],
            "tl_km": _fmt_num(r["mean_tl_km"], 1),
            "ring_pct": _fmt_num(r["ring_share_pct"], 1),
            "oor_d5_pct": _fmt_num(r["out_of_reach_d5_pct"], 2),
            "oor_d20_pct": _fmt_num(r["out_of_reach_d20_pct"], 2),
            "trip_km": _fmt_num(r["intact_mean_trip_km"], 2),
            "trip_vs_ag": _fmt_signed(r["trip_diff_vs_ag_pct"], 2, "%"),
            "energy_kwh": _fmt_num(r["weighted_energy_kWh"], 2),
            "energy_vs_ag": _fmt_signed(r["energy_diff_vs_ag_pct"], 2, "%"),
            "detour_d5_k10": _fmt_num(r.get("mean_detour_d5_k10_km"), 2),
            "detour_d20_k10": _fmt_num(r.get("mean_detour_d20_k10_km"), 2),
        }
        for r in cost_rows
    ]
    _write_md_and_tex_table(
        table_dir,
        "table11_v4",
        "Table 11 (paper_v4): Intact Length, Out-of-Reach Share, Trip Cost, Energy, and Detour",
        [
            ("budget", "Budget"), ("arm", "Arm"), ("tl_km", "Length (km)"), ("ring_pct", "Ring (%)"),
            ("oor_d5_pct", "Out >7.52km (%)"), ("oor_d20_pct", "Out >22.52km (%)"),
            ("trip_km", "Intact trip (km)"), ("trip_vs_ag", "Trip vs AG"),
            ("energy_kwh", "Energy (kWh)"), ("energy_vs_ag", "Energy vs AG"),
            ("detour_d5_k10", "Detour D5-k10"), ("detour_d20_k10", "Detour D20-k10"),
        ],
        t11_rows,
        provenance,
    )

    # paper_numbers_v4.json
    proto = protocol_info["protocol"]
    numbers = {
        **provenance,
        "post_hoc_origin_disclosure": proto["post_hoc_origin_disclosure"],
        "zones_k_eq": proto["zones"]["k_eq"],
        "A5_cells": proto["zones"]["A5_cells"],
        "A20_cells": proto["zones"]["A20_cells"],
        "selection": {
            "role_to_variant": selection_info["role_to_variant"],
            "coincident_arms": selection_info["coincident_arms"],
            "admissible_count": selection_info["admissible_count"],
            "total_pg_variants": selection_info["total_pg_variants"],
            "PG_sel_reason": selection_info["selected"]["PG_sel"]["reason"],
            "PG_bal_reason": selection_info["selected"]["PG_bal"]["reason"],
        },
        "families": test_summary,
        "costs_by_budget_arm": {f"{r['budget_km']}_{r['arm']}": r for r in cost_rows},
        "stage_c_summary": _summarize_stage_c(sweep_rows),
    }
    write_json_lf(results_dir / "paper_numbers_v4.json", numbers)

    # Strictly number-driven Russian report RESULTS_v4_ru.md
    _write_results_ru(
        results_dir / "RESULTS_v4_ru.md",
        provenance,
        proto,
        selection_info,
        test_rows,
        test_summary,
        cost_rows,
        exp_mech_rows,
        sweep_rows,
    )


def _summarize_stage_c(sweep_rows: list[dict]) -> dict:
    out: dict = {}
    for arm in sorted({r["arm"] for r in sweep_rows}):
        sub_arm = [r for r in sweep_rows if r["arm"] == arm]
        by_rad: dict[str, float] = {}
        for rad in sorted({int(float(r["radius_m"])) for r in sub_arm}):
            vals = [float(r["difference_pp"]) for r in sub_arm if int(float(r["radius_m"])) == rad]
            by_rad[str(rad)] = float(np.mean(vals)) if vals else 0.0
        out[arm] = by_rad
    return out


def _write_results_ru(
    path: Path,
    provenance: dict,
    proto: dict,
    selection_info: dict,
    test_rows: list[dict],
    summary: dict,
    cost_rows: list[dict],
    exp_mech_rows: list[dict],
    sweep_rows: list[dict],
) -> None:
    f1 = summary["F1"]
    f2a = summary["F2a"]
    f2b = summary["F2b"]
    f3 = summary["F3"]
    f4 = summary["F4"]
    k_eq = proto["zones"]["k_eq"]
    role_to_vid = selection_info["role_to_variant"]
    coinc = selection_info["coincident_arms"]
    coinc_str = ", ".join(" = ".join(c) for c in coinc) if coinc else "нет совпадений"

    def _desc_summary(ctrl: str, zone: str) -> str:
        sub = [r for r in test_rows if r["family"] == "DESC" and r["control"] == ctrl and r["zone"] == zone and r["arm"] == "PG_sel"]
        if not sub:
            return "--"
        diffs = [float(r["difference_pp"]) for r in sub]
        pos = sum(1 for r in sub if float(r["lower_95_pp"]) > 0.0)
        neg = sum(1 for r in sub if float(r["upper_95_pp"]) < 0.0)
        return f"средн. {np.mean(diffs):+.2f} п.п. (95% CI > 0: {pos}/{len(sub)}, < 0: {neg}/{len(sub)})"

    lines = [
        "# Итоги эксперимента `paper_v4`",
        "",
        f"- **Профиль**: `{provenance['profile']}` | **Commit**: `{provenance['git_commit']}` | **Protocol SHA-256**: `{provenance['protocol_sha256']}`",
        f"- **Предыстория дизайна**: эксперимент `v4` спроектирован **после ознакомления с результатами `v3`** ({proto['post_hoc_origin_disclosure']}).",
        f"- **Зоны**: `D5` (A5={proto['zones']['A5_cells']}), `D20` (A20={proto['zones']['A20_cells']}, отношение A20/A5={proto['zones']['density_ratio_A20_A5']:.4f}, плотностно-согласованные числа `k_eq`: `k=3 -> {k_eq['3']}`, `k=10 -> {k_eq['10']}`).",
        "",
        "## Этап A: Отбор на настроечных данных",
        f"- Допустимых вариантов (own pool feasible, trip <= 1.10x AG, вне досягаемости в D20 <= 1% для каждой сети): **{selection_info['admissible_count']} из {selection_info['total_pg_variants']}**.",
        f"- `PG_sel`: `{role_to_vid['PG_sel']}` ({selection_info['selected']['PG_sel']['reason']}).",
        f"- `PG_bal`: `{role_to_vid['PG_bal']}` ({selection_info['selected']['PG_bal']['reason']}).",
        f"- `PG_v3`: `{role_to_vid['PG_v3']}`; `PG_default`: `{role_to_vid['PG_default']}`.",
        f"- Совпавшие армы (вычислялись однократно): `{coinc_str}`.",
        "",
        "## Этап B: Подтверждение по гипотезам F1–F4 (все различия PG − AG, бутстрэп)",
        f"- **F1 (Q1 — главная, `PG_sel` − `AG` на D20, 12 ячеек, Холм)**: "
        f"значимо в плюс `{f1['sig_pos']}/12`, значимо в минус `{f1['sig_neg']}/12`, незначимых `{f1['non_sig']}/12`; "
        f"средняя разность `{f1['mean_diff_pp']:+.2f} п.п.`.",
        f"- **F2 (Q2 — компромиссный `PG_bal` − `AG`)**: вердикт по правилу протокола — **`{summary['F2_verdict']}`**.",
        f"  - F2a (D20 не хуже `L90 > -2 п.п.`): пройдено `{f2a['non_inferior_pass']}/12` ячеек, минимальная `L90 = {f2a['min_lower_90_pp']:+.2f} п.п.`, средняя разность `{f2a['mean_diff_pp']:+.2f} п.п.`.",
        f"  - F2b (D5 выигрыш, Холм): значимо в плюс `{f2b['sig_pos']}/12`, значимо в минус `{f2b['sig_neg']}/12`, незначимых `{f2b['non_sig']}/12`; средняя разность `{f2b['mean_diff_pp']:+.2f} п.п.`.",
        f"- **F3 (Q4 — репликация v3, `PG_v3` − `AG` на D5, 12 ячеек, Холм)**: "
        f"значимо в плюс `{f3['sig_pos']}/12`, значимо в минус `{f3['sig_neg']}/12`, незначимых `{f3['non_sig']}/12`; "
        f"средняя разность `{f3['mean_diff_pp']:+.2f} п.п.`.",
        f"- **F4 (плотностно-согласованная зона D20 при `k_eq = {{{k_eq['3']}, {k_eq['10']}}}`, Холм внутри арма)**:",
    ]
    for role in ("PG_sel", "PG_bal", "PG_v3", "PG_default"):
        st = f4[role]
        lines.append(
            f"  - `{role}`: значимо в плюс `{st['sig_pos']}/12`, значимо в минус `{st['sig_neg']}/12`, "
            f"незначимых `{st['non_sig']}/12`; средняя разность `{st['mean_diff_pp']:+.2f} п.п.`."
        )

    lines.extend([
        "",
        "## Описательные метрики (стоимость, вне досягаемости, экспозиция Q3)",
        f"- `PG_sel` против контролей (описательно, без поправки Холма): "
        f"на D5 против `TO` {_desc_summary('TO', 'D5')}, `MG` {_desc_summary('MG', 'D5')}, `AD` {_desc_summary('AD', 'D5')}; "
        f"на D20 против `TO` {_desc_summary('TO', 'D20')}, `MG` {_desc_summary('MG', 'D20')}, `AD` {_desc_summary('AD', 'D20')}.",
    ])
    for r in cost_rows:
        if int(r["budget_km"]) == 550 and r["arm"] in ("PG_sel", "PG_bal", "PG_v3", "PG_default", "AG", "AD", "MG", "TO"):
            lines.append(
                f"- `550 км {r['arm']}`: длина `{float(r['mean_tl_km']):.1f} км`, поездка `{float(r['intact_mean_trip_km']):.2f} км` "
                f"({_fmt_signed(r['trip_diff_vs_ag_pct'], 2, '%')}), энергия `{float(r['weighted_energy_kWh']):.2f} кВт·ч` "
                f"({_fmt_signed(r['energy_diff_vs_ag_pct'], 2, '%')}), вне D5 `{float(r['out_of_reach_d5_pct']):.2f}%`, "
                f"вне D20 `{float(r['out_of_reach_d20_pct']):.2f}%`, объезд D5-k10 `{_fmt_num(r.get('mean_detour_d5_k10_km'), 2)} км`, "
                f"объезд D20-k10 `{_fmt_num(r.get('mean_detour_d20_k10_km'), 2)} км`."
            )

    # Exposure numerical summary on k=10 at 550 km
    lines.append("- Экспозиция при `550 км, k=10` (`D5` и `D20`, среднее по U/T/R):")
    for arm in ("PG_sel", "PG_bal", "PG_v3", "PG_default", "AG", "AD", "MG", "TO"):
        e5 = [float(r["exposure"]) for r in exp_mech_rows if r["arm"] == arm and r["zone"] == "D5" and int(r["k"]) == 10 and int(r["budget_km"]) == 550]
        e20 = [float(r["exposure"]) for r in exp_mech_rows if r["arm"] == arm and r["zone"] == "D20" and int(r["k"]) == 10 and int(r["budget_km"]) == 550]
        r5 = [100.0 * float(r["reachable_share"]) for r in exp_mech_rows if r["arm"] == arm and r["zone"] == "D5" and int(r["k"]) == 10 and int(r["budget_km"]) == 550]
        r20 = [100.0 * float(r["reachable_share"]) for r in exp_mech_rows if r["arm"] == arm and r["zone"] == "D20" and int(r["k"]) == 10 and int(r["budget_km"]) == 550]
        if e5 and e20:
            lines.append(
                f"  - `{arm}`: D5 экспозиция `{np.mean(e5):.2f}` (связность `{np.mean(r5):.2f}%`), "
                f"D20 экспозиция `{np.mean(e20):.2f}` (связность `{np.mean(r20):.2f}%`)."
            )

    lines.extend(["", "## Этап C: Чувствительность к радиусу зоны (среднее PG − AG по 12 ячейкам, п.п.)"])
    sw_sum = _summarize_stage_c(sweep_rows)
    for arm in ("PG_sel", "PG_bal", "PG_v3", "PG_default", "AD", "MG", "TO"):
        by_rad = sw_sum.get(arm)
        if by_rad:
            pts = ", ".join(f"{int(r)/1000.0:g}км: {v:+.2f}" for r, v in sorted(by_rad.items(), key=lambda kv: int(kv[0])))
            lines.append(f"- `{arm}`: {pts}")

    lines.extend(["", "См. рисунки `paper/figures/fig15_hazard_domain_sensitivity` .. `fig18_exposure_mechanism` и таблицы `paper/tables/table10_v4`, `table11_v4`."])

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")
