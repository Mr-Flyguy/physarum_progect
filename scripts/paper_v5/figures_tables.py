"""Publication figures (fig19-fig23 PNG+PDF), tables (table12_v5, table13_tero), paper_numbers_v5.json, and RESULTS_v5_ru.md."""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import patheffects as pe, pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
import numpy as np
from skimage.morphology import convex_hull_image

from lunar.network import Network, station_hull_distance
from lunar.report import cells_xy, extent
from lunar.resilience import RoadGraph
from scripts.paper_v3.figures import _configure_rc, _decorate_map_panel, _draw_edges, _hillshade_relief, _stations_box
from scripts.paper_v4.helpers import read_csv_typed, write_csv_rows, write_json_lf
from scripts.paper_v4.protocol_v4 import D5_RADIUS_M, D20_RADIUS_M, MODELS

from .helpers import s1_weight_grid, station_distance_map
from .protocol_v5 import S1_LAMBDAS_M


COLORS_V5 = {
    "PG_sel": "#009E73",
    "PG_v3": "#2CA02C",
    "PG_default": "#006B4E",
    "TR_sel": "#CC79A7",
    "TR_bal": "#882255",
    "AG": "#0072B2",
    "AD": "#56B4E9",
    "MG": "#E69F00",
    "TO": "#666666",
}


def _save_fig_v5(fig, fig_dir: Path, name: str, provenance: dict) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    subj = f"profile={provenance['profile']} commit={provenance['git_commit']} proto={provenance['protocol_sha256']}"
    fig.savefig(
        fig_dir / f"{name}.png", dpi=300, bbox_inches="tight", pad_inches=0.06, facecolor="white",
        metadata={"Title": name, "Description": subj},
    )
    fig.savefig(
        fig_dir / f"{name}.pdf", bbox_inches="tight", pad_inches=0.06, facecolor="white",
        metadata={"Title": name, "Subject": subj},
    )
    plt.close(fig)


def fig19_study_area(
    surface,
    sample_nets: dict[str, set],
    fig_dir: Path,
    provenance: dict,
    seed_label: str,
) -> None:
    """2x2 map: traversability cost + hull/D5/D20/S1(2500) isolines, plus AG, PG_v3, and TR_sel networks (550 km)."""
    _configure_rc()
    bounds = extent(surface.prepared)
    box = _stations_box(surface, margin_km=16.0, ratio=1.28)
    hull_m = station_hull_distance(surface, surface.allowed)
    st_mask = np.zeros(surface.shape, dtype=bool)
    st_mask.flat[surface.nodes] = True
    hull_poly = convex_hull_image(st_mask)
    d_st = station_distance_map(surface)
    w_s1 = s1_weight_grid(surface, 2500.0, d_st_m=d_st)
    w_norm = w_s1 / max(float(w_s1.max()), 1e-12)

    cost_img = surface.cost.astype(np.float64).copy()
    cost_img[~surface.allowed] = np.nan
    cmap = plt.cm.viridis_r.copy()
    cmap.set_bad("#d0d5d8")
    vmin = 1.0
    vmax = float(np.nanpercentile(cost_img, 96))

    fig, axes = plt.subplots(2, 2, figsize=(7.16, 6.2))
    fig.subplots_adjust(left=0.04, right=0.90, top=0.94, bottom=0.10, wspace=0.08, hspace=0.14)
    panel_specs = [
        ("domain", "(a) Cost, Hull, D5/D20, and S1 (lambda=2500 m)"),
        ("AG", "(b) A*-guided (AG, 550 km)"),
        ("PG_v3", f"(c) PG_v3 (seed {seed_label}, 550 km)"),
        ("TR_sel", f"(d) TR_sel Tero (seed {seed_label}, 550 km)"),
    ]

    im = None
    for ax, (key, ttl) in zip(axes.ravel(), panel_specs):
        im = ax.imshow(cost_img, extent=bounds, origin="upper", cmap=cmap, norm=LogNorm(vmin=vmin, vmax=max(vmax, 1.5)), zorder=1)
        ax.contour(hull_poly.astype(float), levels=[0.5], extent=bounds, origin="upper", colors=["#19343a"], linewidths=0.9, linestyles="-", zorder=3)
        if key == "domain":
            ax.contour((hull_m <= D5_RADIUS_M).astype(float), levels=[0.5], extent=bounds, origin="upper", colors=["#0072B2"], linewidths=1.1, linestyles="--", zorder=3)
            ax.contour((hull_m <= D20_RADIUS_M).astype(float), levels=[0.5], extent=bounds, origin="upper", colors=["#009E73"], linewidths=1.1, linestyles="-.", zorder=3)
            ax.contour(w_norm, levels=[0.1, 0.35], extent=bounds, origin="upper", colors=["#D55E00"], linewidths=1.0, linestyles="-", zorder=4)
        else:
            edges = sample_nets.get(key)
            if edges:
                _draw_edges(ax, surface, edges, color=COLORS_V5[key], lw=1.45, zorder=5)
            else:
                ax.text(0.5, 0.5, "Not available", transform=ax.transAxes, ha="center", va="center", fontsize=8.5,
                        bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.9})
        _decorate_map_panel(ax, surface, box, scale_km=25, title=ttl)

    if im is not None:
        cax = fig.add_axes([0.92, 0.16, 0.018, 0.72])
        cbar = fig.colorbar(im, cax=cax)
        cbar.set_label("Traversability cost c (log)", fontsize=8.0)
        cbar.ax.tick_params(labelsize=7.5)

    handles = [
        Line2D([], [], color="#19343a", lw=1.0, ls="-", label="Station hull"),
        Line2D([], [], color="#0072B2", lw=1.1, ls="--", label="D5 (5 km)"),
        Line2D([], [], color="#009E73", lw=1.1, ls="-.", label="D20 (20 km)"),
        Line2D([], [], color="#D55E00", lw=1.0, ls="-", label="S1 weight isolines (2.5 km)"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=7.8, bbox_to_anchor=(0.47, 0.01))
    _save_fig_v5(fig, fig_dir, "fig19_study_area", provenance)


def fig20_hazard_examples(
    surface,
    ag_edges_550: set,
    example_trials: dict[str, dict],
    fig_dir: Path,
    provenance: dict,
) -> None:
    """Show one representative trial each of S1 (lam=2500,k=10,s=21), S2 (E=3,s=21), S3 (E=3,s=7) over AG 550 km."""
    _configure_rc()
    relief = _hillshade_relief(surface)
    bounds = extent(surface.prepared)
    box = _stations_box(surface, margin_km=16.0, ratio=1.28)
    ag_net = Network(set(ag_edges_550), set(surface.nodes))
    roads = RoadGraph(surface, ag_net)
    cell_km = float(surface.cell) / 1000.0

    fig, axes = plt.subplots(1, 3, figsize=(7.16, 3.35))
    fig.subplots_adjust(left=0.02, right=0.985, top=0.83, bottom=0.14, wspace=0.06)

    panels = [
        ("S1", "(a) S1: Near stations\n(lam=2500, k=10, 21x21)"),
        ("S2", "(b) S2: Clustered (D20)\n(E=3 [k=9], 21x21)"),
        ("S3", "(c) S3: Elongated 10 km\n(D20, E=3 [k=18], 7x7)"),
    ]
    for ax, (key, ttl) in zip(axes, panels):
        ax.imshow(relief, extent=bounds, origin="upper", cmap="gray", vmin=0, vmax=1, zorder=1)
        info = example_trials.get(key)
        hit_edges = set()
        if info is not None:
            centres = info["centres"]
            side = int(info["square_side"])
            half = (side - 1) // 2
            failed_chains = set()
            for idx_c in centres:
                r0, c0 = divmod(int(idx_c), surface.w)
                x0_km = bounds[0] + max(0, c0 - half) * cell_km
                y0_km = bounds[3] - min(surface.h, r0 + half + 1) * cell_km
                w_km = (min(surface.w, c0 + half + 1) - max(0, c0 - half)) * cell_km
                h_km = (min(surface.h, r0 + half + 1) - max(0, r0 - half)) * cell_km
                ax.add_patch(Rectangle((x0_km, y0_km), w_km, h_km, facecolor="#E69F00", edgecolor="#D55E00", alpha=0.28, lw=0.7, zorder=3))
                for rr in range(max(0, r0 - half), min(surface.h, r0 + half + 1)):
                    for cc in range(max(0, c0 - half), min(surface.w, c0 + half + 1)):
                        failed_chains.update(roads.cell_roads.get(rr * surface.w + cc, ()))
            for cid in failed_chains:
                ch = roads.chains[cid]
                for u, v in zip(ch, ch[1:]):
                    hit_edges.add((min(u, v), max(u, v)))
        intact_edges = ag_edges_550 - hit_edges
        _draw_edges(ax, surface, intact_edges, color=COLORS_V5["AG"], lw=1.4, zorder=4)
        _draw_edges(ax, surface, hit_edges, color="#D55E00", lw=2.0, zorder=6)
        _decorate_map_panel(ax, surface, box, scale_km=25, title="")
        ax.set_title(ttl, loc="left", fontsize=8.0, fontweight="semibold", color="#19343a", pad=4)

    handles = [
        Line2D([], [], color=COLORS_V5["AG"], lw=1.5, label="AG intact links (550 km)"),
        Line2D([], [], color="#D55E00", lw=2.0, label="Damaged AG links"),
        Patch(facecolor="#E69F00", edgecolor="#D55E00", alpha=0.4, label="Sampled outage squares"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=7.8, bbox_to_anchor=(0.5, 0.01))
    _save_fig_v5(fig, fig_dir, "fig20_hazard_examples", provenance)


def fig21_forest_v5(
    test_rows: list[dict],
    fig_dir: Path,
    provenance: dict,
) -> None:
    """Forest plot of PG_v3, PG_sel, and TR_sel minus AG across all S1, S2, S3 cells with 95% CIs."""
    conf_arms = [a for a in ("PG_v3", "PG_sel", "TR_sel") if any(r["part"] == "S" and r["arm"] == a for r in test_rows)]
    if not conf_arms:
        return
    _configure_rc()

    s1_cells = [(f"L{lam}", side, k, b) for lam in S1_LAMBDAS_M for side in (7, 21) for k in (3, 10) for b in (500, 550)]
    s2_cells = [(mod, side, k, b) for mod in MODELS for side in (7, 21) for k in (3, 9) for b in (500, 550)]
    s3_cells = [(mod, 7, k, b) for mod in MODELS for k in (6, 18) for b in (500, 550)]

    fig, axes = plt.subplots(1, 3, figsize=(7.16, 7.6))
    fig.subplots_adjust(left=0.11, right=0.985, top=0.91, bottom=0.09, wspace=0.42)

    panel_cfgs = [
        ("S1", s1_cells, lambda c: f"{c[0]}-s{c[1]}-k{c[2]} ({c[3]})", "S1: Near stations (24)"),
        ("S2", s2_cells, lambda c: f"{c[0]}-s{c[1]}-E{c[2]//3} ({c[3]})", "S2: Clustered (24)"),
        ("S3", s3_cells, lambda c: f"{c[0]}-E{c[2]//6} ({c[3]})", "S3: Elongated (12)"),
    ]
    offsets = np.linspace(-0.22, 0.22, len(conf_arms)) if len(conf_arms) > 1 else [0.0]

    for c_idx, (ax, (scen, cells, fmt_lbl, ttl)) in enumerate(zip(axes, panel_cfgs)):
        ax.axvline(0.0, color="#333333", linestyle="--", linewidth=0.9, zorder=1)
        lookup = {
            (r["arm"], r["model_or_param"], int(r["square_side_cells"]), int(r["k"]), int(r["budget_km"])): r
            for r in test_rows
            if r["family"] == f"{scen}_{r['arm']}" and r["control"] == "AG"
        }
        for a_idx, (arm, dy) in enumerate(zip(conf_arms, offsets)):
            col = COLORS_V5[arm]
            mk = "o" if arm != "TR_sel" else "^"
            for r_idx, cell in enumerate(cells):
                r = lookup.get((arm, *cell))
                if r is None:
                    continue
                d = float(r["difference_pp"])
                lo = float(r["lower_95_pp"])
                hi = float(r["upper_95_pp"])
                sig = r.get("p_holm") is not None and float(r["p_holm"]) < 0.05
                ax.errorbar(
                    d, r_idx + dy,
                    xerr=[[max(0.0, d - lo)], [max(0.0, hi - d)]],
                    fmt=mk, ms=3.5, color=col, elinewidth=1.0, capsize=1.5,
                    markerfacecolor=col if sig else "white", zorder=4 if arm == "TR_sel" else 3,
                    label=f"{arm} (filled = Holm p<0.05)" if (c_idx == 0 and r_idx == 0) else None,
                )
        ax.set_yticks(np.arange(len(cells)))
        ax.set_yticklabels([fmt_lbl(c) for c in cells], fontsize=6.8)
        ax.invert_yaxis()
        ax.set_title(ttl, fontsize=8.8, fontweight="semibold")
        ax.grid(axis="x", linestyle=":", linewidth=0.55, alpha=0.55)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.supxlabel("Reachable station pair share difference vs AG (pp, 95% CI)", fontsize=8.5, y=0.03)
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper center", ncol=len(conf_arms), frameon=False, fontsize=7.6, bbox_to_anchor=(0.53, 0.98))
    _save_fig_v5(fig, fig_dir, "fig21_forest_v5", provenance)


def fig22_tero_networks(
    surface,
    tero_guide: set | None,
    tr_sel_edges: set | None,
    pg_v3_edges: set | None,
    ag_edges: set | None,
    fig_dir: Path,
    provenance: dict,
    seed_label: str,
    tero_guide_meta: dict | None = None,
) -> None:
    """2x2 map comparing Tero guiding edges, final TR_sel (550 km), PG_v3, and AG."""
    if tero_guide is None or tr_sel_edges is None:
        return
    _configure_rc()
    relief = _hillshade_relief(surface)
    bounds = extent(surface.prepared)
    box = _stations_box(surface, margin_km=16.0, ratio=1.28)

    fig, axes = plt.subplots(2, 2, figsize=(7.16, 6.0))
    fig.subplots_adjust(left=0.03, right=0.98, top=0.90, bottom=0.05, wspace=0.06, hspace=0.20)
    if tero_guide_meta:
        alpha_s = f"{float(tero_guide_meta['alpha']):g}" if "alpha" in tero_guide_meta else "--"
        glen_s = f"{float(tero_guide_meta['guide_length_km']):.1f}"
        cyc_s = f"{int(tero_guide_meta['cycles'])}"
        e_s = f"{int(tero_guide_meta['active_edges'])}"
        ttl_a = f"(a) Tero guide (alpha={alpha_s}, seed {seed_label})\nlen = {glen_s} km, cycles = {cyc_s} (E = {e_s})"
    else:
        ttl_a = f"(a) Tero guiding edges (seed {seed_label})"
    specs = [
        (tero_guide, "#882255", ttl_a),
        (tr_sel_edges, COLORS_V5["TR_sel"], f"(b) Final TR_sel network (seed {seed_label}, 550 km)"),
        (pg_v3_edges, COLORS_V5["PG_v3"], f"(c) PG_v3 network (seed {seed_label}, 550 km)"),
        (ag_edges, COLORS_V5["AG"], "(d) A*-guided network (AG, 550 km)"),
    ]
    for ax, (edges, col, ttl) in zip(axes.ravel(), specs):
        ax.imshow(relief, extent=bounds, origin="upper", cmap="gray", vmin=0, vmax=1, zorder=1)
        if edges:
            _draw_edges(ax, surface, edges, color=col, lw=1.45, zorder=4)
        _decorate_map_panel(ax, surface, box, scale_km=25, title="")
        ax.set_title(ttl, loc="left", fontsize=8.3, fontweight="semibold", color="#19343a", pad=4)
    _save_fig_v5(fig, fig_dir, "fig22_tero_networks", provenance)


def fig23_tero_forest(
    test_rows: list[dict],
    fig_dir: Path,
    provenance: dict,
) -> None:
    """2x3 forest plot: TR_sel, TR_bal, PG_v3 vs AG across 12 cells on D5 (top) and D20 (bottom)."""
    t_rows = [r for r in test_rows if r["part"] == "T"]
    if not t_rows:
        return
    _configure_rc()
    cells = [(m, k, b) for m in MODELS for k in (3, 10) for b in (500, 550)]
    y_pos = np.arange(len(cells), dtype=float)
    y_labels = [f"{m}-k{k} ({b})" for m, k, b in cells]

    fig, axes = plt.subplots(2, 3, figsize=(7.16, 6.2), sharey=True)
    fig.subplots_adjust(left=0.13, right=0.985, top=0.88, bottom=0.10, wspace=0.12, hspace=0.22)

    panel_defs = [
        # row 0: D5
        (0, 0, "T3", "TR_sel", "D5", COLORS_V5["TR_sel"], "holm", "(a) T3: TR_sel - AG (D5)"),
        (0, 1, "T2b", "TR_bal", "D5", COLORS_V5["TR_bal"], "holm", "(b) T2b: TR_bal - AG (D5)"),
        (0, 2, "DESC_T_REF", "PG_v3", "D5", COLORS_V5["PG_v3"], "ci95", "(c) Reference: PG_v3 - AG (D5)"),
        # row 1: D20
        (1, 0, "T1", "TR_sel", "D20", COLORS_V5["TR_sel"], "holm", "(d) T1: TR_sel - AG (D20)"),
        (1, 1, "T2a", "TR_bal", "D20", COLORS_V5["TR_bal"], "ni", "(e) T2a: TR_bal - AG (D20, L90 > -2)"),
        (1, 2, "DESC_T_REF", "PG_v3", "D20", COLORS_V5["PG_v3"], "ci95", "(f) Reference: PG_v3 - AG (D20)"),
    ]

    for r_i, c_i, fam, arm, zone, col, mode, ttl in panel_defs:
        ax = axes[r_i, c_i]
        ax.axvline(0.0, color="#333333", linestyle="--", linewidth=0.9, zorder=1)
        if mode == "ni":
            ax.axvline(-2.0, color="#D55E00", linestyle=":", linewidth=1.0, zorder=1)
        rmap = {
            (r["model_or_param"], int(r["k"]), int(r["budget_km"])): r
            for r in t_rows
            if r["family"] == fam and r["arm"] == arm and r["scenario_or_zone"] == zone and r["control"] == "AG"
        }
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
            elif mode == "ni":
                filled = bool(r.get("non_inferior"))
                fmt = "D" if filled else "s"
            else:
                filled = (lo > 0.0) or (hi < 0.0)
                fmt = "o" if filled else "s"
            ax.errorbar(
                d, idx, xerr=[[max(0.0, d - lo)], [max(0.0, hi - d)]],
                fmt=fmt, ms=4.0, color=col, elinewidth=1.1, capsize=2,
                markerfacecolor=col if filled else "white", zorder=4,
            )
        ax.set_yticks(y_pos)
        ax.set_yticklabels(y_labels, fontsize=7.5)
        if r_i == 0 and c_i == 0:
            ax.invert_yaxis()
        ax.grid(axis="x", linestyle=":", linewidth=0.55, alpha=0.55)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.set_title(ttl, fontsize=8.3, fontweight="semibold")

    fig.supxlabel("Reachable station pair share difference vs AG (pp, 95% CI)", fontsize=8.5, y=0.03)
    handles = [
        Line2D([], [], marker="o", color="#19343a", lw=1.2, markersize=4.2, label="Filled = Holm p < 0.05 (or 95% CI excl. 0)"),
        Line2D([], [], marker="s", color="#19343a", markerfacecolor="white", lw=1.2, markersize=4.2, label="Open = non-sig / NI fail"),
        Line2D([], [], marker="D", color=COLORS_V5["TR_bal"], lw=1.2, markersize=4.2, label="Diamond = L90 > -2 pp (NI pass)"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, fontsize=7.4, bbox_to_anchor=(0.53, 0.985))
    _save_fig_v5(fig, fig_dir, "fig23_tero_forest", provenance)


def _write_md_and_tex_v5(table_dir: Path, stem: str, title: str, columns: list[tuple[str, str]], rows: list[dict], provenance: dict) -> None:
    table_dir.mkdir(parents=True, exist_ok=True)
    write_csv_rows(table_dir / f"{stem}.csv", [k for k, _ in columns], rows, provenance)

    md_lines = [
        f"# {title}",
        "",
        f"<!-- profile={provenance['profile']} git_commit={provenance['git_commit']} protocol_sha256={provenance['protocol_sha256']} -->",
        f"- **Exploratory v5** | **Profile**: `{provenance['profile']}` | **Commit**: `{provenance['git_commit'][:12]}` | **Protocol SHA-256**: `{provenance['protocol_sha256']}`",
        "",
        "| " + " | ".join(lbl for _, lbl in columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for r in rows:
        md_lines.append("| " + " | ".join(str(r.get(k, "--")) for k, _ in columns) + " |")
    with (table_dir / f"{stem}.md").open("w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(md_lines) + "\n")

    def _esc(val) -> str:
        s = str(val if val is not None else "--")
        for old, new in (("\\", "\\textbackslash{}"), ("_", "\\_"), ("%", "\\%"), ("&", "\\&")):
            s = s.replace(old, new)
        return s

    align = "l" + "r" * max(0, len(columns) - 1)
    tex_lines = [
        f"% profile={provenance['profile']} git_commit={provenance['git_commit']} protocol_sha256={provenance['protocol_sha256']}",
        f"\\begin{{tabular}}{{{align}}}",
        "\\toprule",
        " & ".join(_esc(lbl) for _, lbl in columns) + " \\\\",
        "\\midrule",
    ]
    for r in rows:
        tex_lines.append(" & ".join(_esc(r.get(k, "--")) for k, _ in columns) + " \\\\")
    tex_lines.extend(["\\bottomrule", "\\end{tabular}"])
    with (table_dir / f"{stem}.tex").open("w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(tex_lines) + "\n")


def _fmt(v, d=2, suf=""):
    if v in (None, ""):
        return "--"
    x = float(v)
    return f"{x:.{d}f}{suf}" if math.isfinite(x) else "--"


def _fmts(v, d=2, suf=""):
    if v in (None, ""):
        return "--"
    x = float(v)
    return f"{x:+.{d}f}{suf}" if math.isfinite(x) else "--"


def generate_v5_reports(
    results_dir: Path,
    paper_dir: Path,
    surface,
    protocol_info: dict,
    profile_name: str,
    summary_v5: dict,
    test_rows: list[dict],
    exp_tero_rows: list[dict],
    selection_tero: dict | None,
    cost_rows: list[dict],
    all_conn_rows: list[dict],
    geometry_info: dict,
    sample_nets_550: dict[str, set],
    tero_guide_sample: set | None,
    example_trials: dict[str, dict],
    seed_label: str,
    tero_guide_meta: dict | None = None,
) -> None:
    """Render fig19-fig23, table12_v5, table13_tero, paper_numbers_v5.json, and strictly number-driven RESULTS_v5_ru.md."""
    provenance = {
        "profile": profile_name,
        "git_commit": protocol_info["git_commit"],
        "protocol_sha256": protocol_info["protocol_sha256"],
    }
    fig_dir = paper_dir / "figures"
    table_dir = paper_dir / "tables"

    fig19_study_area(surface, sample_nets_550, fig_dir, provenance, seed_label)
    if "AG" in sample_nets_550:
        fig20_hazard_examples(surface, sample_nets_550["AG"], example_trials, fig_dir, provenance)
    fig21_forest_v5(test_rows, fig_dir, provenance)
    fig22_tero_networks(
        surface, tero_guide_sample, sample_nets_550.get("TR_sel"),
        sample_nets_550.get("PG_v3"), sample_nets_550.get("AG"), fig_dir, provenance, seed_label,
        tero_guide_meta=tero_guide_meta,
    )
    fig23_tero_forest(test_rows, fig_dir, provenance)

    # table12_v5: Part S family summary + all_connected_share
    s_fam = summary_v5.get("part_s_families", {})
    t12_rows = []
    for scen in ("S1", "S2", "S3"):
        for arm in ("PG_v3", "PG_sel", "TR_sel"):
            fname = f"{scen}_{arm}"
            st = s_fam.get(fname)
            if st is None:
                continue
            ac_sub = [float(r["all_connected_share"]) for r in all_conn_rows if r["scenario_or_zone"] == scen and r["arm"] == arm]
            ac_ag = [float(r["all_connected_share"]) for r in all_conn_rows if r["scenario_or_zone"] == scen and r["arm"] == "AG"]
            ac_str = f"{100.0*np.mean(ac_sub):.2f}% (AG {100.0*np.mean(ac_ag):.2f}%)" if (ac_sub and ac_ag) else "--"
            t12_rows.append({
                "family": fname,
                "scenario": scen,
                "arm": arm,
                "cells": st["total"],
                "sig_pos": st["sig_pos"],
                "sig_neg": st["sig_neg"],
                "non_sig": st["non_sig"],
                "mean_diff_pp": _fmts(st["mean_diff_pp"], 2),
                "all_conn": ac_str,
                "verdict": st["verdict"],
            })
    _write_md_and_tex_v5(
        table_dir, "table12_v5",
        "Table 12 (paper_v5 Exploratory): Part S Hypothesis Families (PG/TR vs AG)",
        [
            ("family", "Family"), ("scenario", "Scenario"), ("arm", "Arm"),
            ("cells", "Cells"), ("sig_pos", "Sig (+)"), ("sig_neg", "Sig (-)"),
            ("non_sig", "Non-sig"), ("mean_diff_pp", "Mean diff (pp)"),
            ("all_conn", "All-conn (arm / AG)"), ("verdict", "Verdict"),
        ],
        t12_rows, provenance,
    )

    # table13_tero: T1-T3 hypothesis families + cost comparison
    t13_rows = []
    t_fam = summary_v5.get("part_t_families") or {}
    for fk in ("T1", "T2a", "T2b", "T3"):
        st = t_fam.get(fk)
        if not st:
            continue
        if fk == "T2a":
            desc_stat = f"NI pass {st['non_inferior_pass']}/{st['total']} (min L90={st['min_lower_90_pp']:+.2f})"
        else:
            desc_stat = f"+:{st['sig_pos']} / -:{st['sig_neg']} / ns:{st['non_sig']} of {st['total']}"
        t13_rows.append({
            "section": "Hypothesis",
            "item": fk,
            "budget": "500+550",
            "detail": desc_stat,
            "diff_or_trip": _fmts(st["mean_diff_pp"], 2, " pp"),
            "energy_or_oor": summary_v5.get("part_t_t2_verdict", "--") if fk.startswith("T2") else "--",
        })
    for r in cost_rows:
        det_str = f"len={float(r['mean_tl_km']):.1f} km, ring={float(r['ring_share_pct']):.1f}%"
        if r.get("guide_length_km") not in (None, ""):
            det_str += (
                f", guide={float(r['guide_length_km']):.1f} km "
                f"(E={float(r['active_edges']):.0f}, cyc={float(r['cycles']):.0f}, "
                f"conn={100.0 * float(r['stations_connected_share']):.0f}%)"
            )
        t13_rows.append({
            "section": "Cost",
            "item": r["arm"],
            "budget": str(r["budget_km"]),
            "detail": det_str,
            "diff_or_trip": f"{float(r['intact_mean_trip_km']):.2f} km ({float(r['trip_diff_vs_ag_pct']):+.2f}%)",
            "energy_or_oor": f"{float(r['weighted_energy_kWh']):.2f} kWh ({float(r['energy_diff_vs_ag_pct']):+.2f}%), D5>{r['out_of_reach_d5_pct']:.1f}%",
        })
    _write_md_and_tex_v5(
        table_dir, "table13_tero",
        "Table 13 (paper_v5 Exploratory): Tero Flow Model Families (T1-T3) and Network Costs",
        [
            ("section", "Type"), ("item", "Family / Arm"), ("budget", "Budget"),
            ("detail", "Result / Geometry"), ("diff_or_trip", "Mean Diff / Intact Trip"),
            ("energy_or_oor", "Verdict / Energy & Out-of-Reach"),
        ],
        t13_rows, provenance,
    )

    # paper_numbers_v5.json
    write_json_lf(
        results_dir / "paper_numbers_v5.json",
        {
            **provenance,
            "exploratory_origin_disclosure": protocol_info["protocol"]["exploratory_origin_disclosure"],
            "t_completed": summary_v5.get("t_completed", False),
            "geometry": geometry_info,
            "selection_tero": selection_tero,
            "summary": summary_v5,
            "costs_by_budget_arm": {f"{r['budget_km']}_{r['arm']}": r for r in cost_rows},
        },
    )

    _write_results_v5_ru(
        results_dir / "RESULTS_v5_ru.md", provenance, protocol_info["protocol"],
        summary_v5, test_rows, selection_tero, exp_tero_rows, cost_rows, all_conn_rows, geometry_info,
    )


def _write_results_v5_ru(
    path: Path,
    provenance: dict,
    proto: dict,
    summary_v5: dict,
    test_rows: list[dict],
    selection_tero: dict | None,
    exp_tero_rows: list[dict],
    cost_rows: list[dict],
    all_conn_rows: list[dict],
    geometry_info: dict,
) -> None:
    lines = [
        "# Итоги `paper_v5` (поисковый эксперимент, спроектирован после v3/v4)",
        "",
        f"- **Профиль**: `{provenance['profile']}` | **Commit**: `{provenance['git_commit']}` | **Protocol SHA-256**: `{provenance['protocol_sha256']}`",
        f"- **Статус**: {proto['exploratory_origin_disclosure']}",
    ]
    if not summary_v5.get("t_completed", False):
        lines.append(f"- **ВНИМАНИЕ**: **часть T не завершена** ({summary_v5.get('t_error', 'ошибка этапа T')}). Ниже приведены сохранившиеся результаты части S и доступных шагов части T.")
    lines.extend([
        "",
        "## Геометрия области (`geometry_v5.json`)",
        f"- Площадь выпуклого многоугольника станций: `{geometry_info['hull_polygon_area_km2']:.2f} км²` (проходимая: `{geometry_info['hull_walkable_area_km2']:.2f} км²`).",
        f"- Площадь зоны D5: `{geometry_info['d5_total_area_km2']:.2f} км²`; доля внутри многоугольника `{100.0*geometry_info['d5_inside_hull_share']:.2f}%`, в 5-км поясе `{100.0*geometry_info['d5_in_5km_belt_share']:.2f}%`.",
        f"- Расстояния между 15 парами станций: евклидовы `[{geometry_info['station_min_euclidean_km']:.2f}, {geometry_info['station_max_euclidean_km']:.2f}] км`, геодезические взвешенные `[{geometry_info['station_min_geodesic_weighted_km']:.2f}, {geometry_info['station_max_geodesic_weighted_km']:.2f}] км`.",
        "",
        "## Часть S: Новые сценарии повреждений S1–S3 (метрика reachable_share против AG, Холм)",
    ])
    s_fam = summary_v5.get("part_s_families", {})
    for scen in ("S1", "S2", "S3"):
        for arm in ("PG_v3", "PG_sel", "TR_sel"):
            fname = f"{scen}_{arm}"
            st = s_fam.get(fname)
            if st is not None:
                lines.append(
                    f"- **`{fname}`**: вердикт **`{st['verdict']}`** — значимо в плюс `{st['sig_pos']}/{st['total']}`, "
                    f"значимо в минус `{st['sig_neg']}/{st['total']}`, незначимых `{st['non_sig']}/{st['total']}`; "
                    f"средняя разность `{st['mean_diff_pp']:+.2f} п.п.`."
                )

    lines.extend(["", "### Вторая метрика `all_connected_share` и `mean_detour_km` в части S"])
    for scen in ("S1", "S2", "S3"):
        parts = []
        for arm in ("PG_v3", "PG_sel", "PG_default", "TR_sel", "TR_bal", "AG", "AD", "MG", "TO"):
            sub = [r for r in all_conn_rows if r["scenario_or_zone"] == scen and r["arm"] == arm]
            if not sub:
                continue
            ac = 100.0 * float(np.mean([float(r["all_connected_share"]) for r in sub]))
            det = [float(r["mean_detour_km"]) for r in sub if r.get("mean_detour_km") not in (None, "")]
            det_s = f"{np.mean(det):.2f} км" if det else "--"
            parts.append(f"`{arm}` {ac:.2f}% (detour {det_s})")
        lines.append(f"- **{scen}**: " + "; ".join(parts))

    lines.append("")
    lines.append("## Часть T: Модель течения Tero (TA, TB)")
    if selection_tero:
        tr_adm = selection_tero["admissible_count"]
        tr_tot = selection_tero["total_tero_variants"]
        s_sel = selection_tero["selected"]["TR_sel"]
        s_bal = selection_tero["selected"]["TR_bal"]
        lines.append(f"- Этап TA: допустимых вариантов Tero **{tr_adm} из {tr_tot}**; `TR_sel = {s_sel['variant_id']}` ({s_sel['reason']}); `TR_bal = {s_bal['variant_id']}` ({s_bal['reason']}); совпали: `{selection_tero['coincident_tr_sel_tr_bal']}`.")
        sel_row = s_sel.get("row") or {}
        if sel_row.get("guide_length_km") not in (None, ""):
            lines.append(
                f"- Направляющая сеть `TR_sel` на TA: длина `{float(sel_row['guide_length_km']):.1f} км`, "
                f"активных рёбер `{float(sel_row['mean_active_edges']):.1f}`, циклов `{float(sel_row['mean_cycles']):.1f}`, "
                f"доля сидов со связными станциями `{100.0 * float(sel_row['stations_connected_share']):.0f}%`."
            )
    t_fam = summary_v5.get("part_t_families") or {}
    if t_fam:
        t1, t2a, t2b, t3 = t_fam["T1"], t_fam["T2a"], t_fam["T2b"], t_fam["T3"]
        lines.append(f"- **T1 (`TR_sel` − `AG` на D20, Холм)**: `+:{t1['sig_pos']}/12`, `-:{t1['sig_neg']}/12`, незначимых `{t1['non_sig']}/12`, средн. `{t1['mean_diff_pp']:+.2f} п.п.`.")
        lines.append(f"- **T2 (`TR_bal` − `AG`)**: вердикт **`{summary_v5.get('part_t_t2_verdict', '--')}`** (T2a не хуже D20: `{t2a['non_inferior_pass']}/12`, мин `L90={t2a['min_lower_90_pp']:+.2f} п.п.`; T2b лучше D5: `+:{t2b['sig_pos']}/12`, `-:{t2b['sig_neg']}/12`, средн. `{t2b['mean_diff_pp']:+.2f} п.п.`).")
        lines.append(f"- **T3 (`TR_sel` − `AG` на D5, Холм)**: `+:{t3['sig_pos']}/12`, `-:{t3['sig_neg']}/12`, незначимых `{t3['non_sig']}/12`, средн. `{t3['mean_diff_pp']:+.2f} п.п.`.")

    desc_keq = [r for r in test_rows if r["family"] == "DESC_T_KEQ"]
    if desc_keq:
        by_arm = {}
        for r in desc_keq:
            by_arm.setdefault(r["arm"], []).append(float(r["difference_pp"]))
        lines.append("- Плотностно-согласованная D20 (`k_eq`, описательно против AG): " + "; ".join(f"`{a}` {np.mean(v):+.2f} п.п." for a, v in sorted(by_arm.items())))

    lines.extend(["", "## Стоимость и экспозиция (550 км)"])
    for r in cost_rows:
        if int(r["budget_km"]) == 550:
            guide_extra = ""
            if r.get("guide_length_km") not in (None, ""):
                guide_extra = (
                    f", напр. сеть `{float(r['guide_length_km']):.1f} км` "
                    f"(E=`{float(r['active_edges']):.1f}`, циклы `{float(r['cycles']):.1f}`, "
                    f"станции `{100.0 * float(r['stations_connected_share']):.0f}%`)"
                )
            lines.append(
                f"- `550 км {r['arm']}`: длина `{float(r['mean_tl_km']):.1f} км`, поездка `{float(r['intact_mean_trip_km']):.2f} км` ({float(r['trip_diff_vs_ag_pct']):+.2f}%), "
                f"энергия `{float(r['weighted_energy_kWh']):.2f} кВт·ч` ({float(r['energy_diff_vs_ag_pct']):+.2f}%), "
                f"вне D5 `{float(r['out_of_reach_d5_pct']):.2f}%`, вне D20 `{float(r['out_of_reach_d20_pct']):.2f}%`, "
                f"экспоз. D5 `{_fmt(r.get('exposure_d5'), 2)}`, D20 `{_fmt(r.get('exposure_d20'), 2)}`{guide_extra}."
            )

    lines.extend(["", "См. рисунки `paper/figures/fig19`–`fig23` и таблицы `paper/tables/table12_v5`, `table13_tero`."])
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")
