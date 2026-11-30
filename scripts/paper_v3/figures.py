"""Publication-quality IEEE figures (PDF + 300 dpi PNG) for paper_v3."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import patheffects as pe, pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import LightSource
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
from pyproj import Transformer

from lunar.budget import ring_separation_metrics
from lunar.network import Network, edge, station_hull_distance, trace_mask
from lunar.report import cells_xy, extent
from lunar.surface import GEOLOGY, MOON, STEEP, zone_geometries

from .hazards import hazard_hit_map
from .protocol import METHODS_COLOR_PALETTE


STYLE_MAP = {
    "PG": {"label": "Physarum-guided (PG)", "color": METHODS_COLOR_PALETTE["PG"], "ls": "-", "marker": "o", "lw": 1.8, "zorder": 5},
    "AG": {"label": "A*-guided (AG)", "color": METHODS_COLOR_PALETTE["AG"], "ls": "-", "marker": "s", "lw": 1.5, "zorder": 4},
    "AD": {"label": "Diversity-tuned A* (AD)", "color": METHODS_COLOR_PALETTE["AD"], "ls": "--", "marker": "D", "lw": 1.5, "zorder": 4},
    "MG": {"label": "MST/KMB-guided (MG)", "color": METHODS_COLOR_PALETTE["MG"], "ls": "-.", "marker": "^", "lw": 1.5, "zorder": 3},
    "KMB": {"label": "KMB-guided (KMB)", "color": "#D55E00", "ls": ":", "marker": "v", "lw": 1.4, "zorder": 3},
    "TO": {"label": "Terrain-only (TO)", "color": METHODS_COLOR_PALETTE["TO"], "ls": ":", "marker": "P", "lw": 1.5, "zorder": 3},
    "PG_default": {"label": "PG default", "color": "#006B4E", "ls": "--", "marker": "o", "lw": 1.4, "zorder": 4},
    "PG_shared": {"label": "PG (shared pool)", "color": "#CC79A7", "ls": "-.", "marker": "x", "lw": 1.4, "zorder": 3},
}

HALO = [pe.withStroke(linewidth=2.4, foreground="white")]
STATION_OFFSETS = {"B": (5, 4), "M": (-12, -10), "V1": (-16, -10), "V2": (4, 6), "C": (-10, 5), "A": (5, -9)}


def _configure_rc() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 8.5,
        "axes.titlesize": 9.0,
        "axes.labelsize": 8.5,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "legend.fontsize": 8.0,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def _read_csv(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _save_fig(fig, fig_dir: Path, name: str) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_dir / f"{name}.png", dpi=300, bbox_inches="tight", pad_inches=0.06, facecolor="white")
    fig.savefig(fig_dir / f"{name}.pdf", bbox_inches="tight", pad_inches=0.06, facecolor="white")
    plt.close(fig)


def _hillshade_relief(surface) -> np.ndarray:
    dem = surface.prepared.arrays["dem_m"].copy()
    dem[~np.isfinite(dem)] = np.nanmedian(dem)
    shade = LightSource(azdeg=315, altdeg=40).hillshade(dem, vert_exag=2.4, dx=surface.cell, dy=surface.cell)
    lo, hi = np.percentile(shade, [2, 98])
    return 0.87 + 0.13 * np.clip((shade - lo) / max(hi - lo, 1e-6), 0, 1)


def _stations_box(surface, margin_km: float = 13.0, ratio: float = 1.28) -> tuple[float, float, float, float]:
    pts = cells_xy(surface.prepared, surface.nodes)
    low, high = pts.min(axis=0), pts.max(axis=0)
    w = max(high[0] - low[0] + 2 * margin_km, (high[1] - low[1] + 2 * margin_km) * ratio)
    x, y = (low + high) / 2.0
    return float(x - w / 2), float(x + w / 2), float(y - w / (2 * ratio)), float(y + w / (2 * ratio))


def _decorate_map_panel(ax, surface, box: tuple[float, float, float, float], scale_km: int = 25, title: str = "") -> None:
    ink = "#19343a"
    ax.set(xlim=box[:2], ylim=box[2:], xticks=[], yticks=[], aspect="equal")
    for spine in ax.spines.values():
        spine.set(color="#8d9da1", linewidth=0.6)
    if title:
        ax.set_title(title, loc="left", fontsize=9.0, fontweight="semibold", color=ink, pad=4)

    stations = dict(zip([t["id"] for t in surface.terminals], cells_xy(surface.prepared, surface.nodes)))
    for name, xy in stations.items():
        ax.scatter(*xy, s=22, marker="s" if name == "B" else "o", edgecolors=ink, facecolors="white", linewidth=1.0, zorder=8)
        ax.annotate(
            name, xy, xytext=STATION_OFFSETS.get(name, (4, 4)), textcoords="offset points",
            fontsize=8.0, fontweight="bold", color=ink, path_effects=HALO, zorder=9,
        )

    # Scale bar bottom-left
    x0 = box[0] + 0.045 * (box[1] - box[0])
    y0 = box[2] + 0.060 * (box[3] - box[2])
    ax.plot([x0, x0 + scale_km], [y0, y0], color=ink, linewidth=2.0, path_effects=HALO, zorder=9)
    ax.annotate(f"{scale_km} km", (x0 + scale_km / 2.0, y0), xytext=(0, 3.5), textcoords="offset points",
                fontsize=8.0, ha="center", color=ink, path_effects=HALO, zorder=9)

    # North arrow top-right using spherical Moon CRS
    nx_km = box[1] - 0.065 * (box[1] - box[0])
    ny_km = box[3] - 0.145 * (box[3] - box[2])
    inv = Transformer.from_crs(surface.prepared.crs, MOON, always_xy=True)
    fwd = Transformer.from_crs(MOON, surface.prepared.crs, always_xy=True)
    lon, lat = inv.transform(nx_km * 1000.0, ny_km * 1000.0)
    x2, y2 = fwd.transform(lon, lat + 0.28)
    ax.annotate(
        "N", xy=(nx_km, ny_km), xytext=(x2 / 1000.0, y2 / 1000.0), ha="center", va="center",
        color=ink, fontsize=8.0, fontweight="bold", path_effects=HALO, zorder=9,
        arrowprops={"arrowstyle": "<-", "color": ink, "linewidth": 1.6, "path_effects": HALO},
    )


def _draw_edges(ax, surface, edges, color: str, lw: float = 1.1, ls: str = "-", zorder: int = 4) -> None:
    edge_list = sorted(edges) if not isinstance(edges, np.ndarray) else edges
    if len(edge_list) == 0:
        return
    segs = cells_xy(surface.prepared, np.asarray(edge_list, dtype=np.int32))
    ax.add_collection(LineCollection(segs, colors=color, linewidths=lw, linestyles=ls, zorder=zorder))


def fig1_study_area(surface, config, fig_dir: Path) -> None:
    """Study plateau relief, slope >25 deg & geology exclusions, terminals, and <=5 km centre pool."""
    relief = _hillshade_relief(surface)
    bounds = extent(surface.prepared)
    hull_m = station_hull_distance(surface, surface.allowed)
    zone = surface.allowed & (hull_m <= 5000.0)
    steep = (surface.blocked & STEEP) != 0
    geol = (surface.blocked & GEOLOGY) != 0

    fig, ax = plt.subplots(figsize=(7.16, 4.4))
    ax.imshow(relief, extent=bounds, origin="upper", cmap="gray", vmin=0, vmax=1)
    # Hazard pool highlight
    z_rgba = np.zeros((*surface.shape, 4), dtype=float)
    z_rgba[zone] = [0.337, 0.706, 0.914, 0.28]
    z_rgba[steep] = [0.835, 0.369, 0.0, 0.55]
    z_rgba[geol] = [0.80, 0.475, 0.655, 0.50]
    ax.imshow(z_rgba, extent=bounds, origin="upper", interpolation="nearest", zorder=2)
    ax.contour(zone.astype(float), levels=[0.5], extent=bounds, origin="upper",
               colors=["#0072B2"], linewidths=1.1, linestyles="--", zorder=4)
    _decorate_map_panel(ax, surface, bounds, scale_km=40, title="Aristarchus Plateau Study Domain and Hazard Sampling Zone")
    handles = [
        Patch(facecolor="#D55E00", alpha=0.6, label="Slope > 25 deg"),
        Patch(facecolor="#CC79A7", alpha=0.55, label="Restricted geology"),
        Patch(facecolor="#56B4E9", edgecolor="#0072B2", linestyle="--", alpha=0.45, label="Hazard centre pool (<= 5 km from hull)"),
        Line2D([], [], marker="s", color="w", markerfacecolor="w", markeredgecolor="#19343a", markersize=6, label="Base B / Science stations"),
    ]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=2, frameon=False, fontsize=8.0)
    _save_fig(fig, fig_dir, "fig1_study_area")


def fig2_pipeline(surface, trace: np.ndarray, skeleton_edges, design_550, fig_dir: Path) -> None:
    """Four-stage PG_sel 550 km pipeline: trail -> skeleton -> tour ring legs -> full network."""
    if trace is None or design_550 is None or not design_550.ring_legs:
        return
    relief = _hillshade_relief(surface)
    bounds = extent(surface.prepared)
    box = _stations_box(surface, margin_km=13.0, ratio=1.28)
    mask = trace_mask(surface, trace, logarithmic=True)
    log_tr = np.log1p(trace)
    vals = log_tr[mask]
    vmin, vmax = np.percentile(vals, [2, 99.5]) if vals.size else (0, 1)

    fig, axes = plt.subplots(2, 2, figsize=(7.16, 5.5))
    fig.subplots_adjust(left=0.02, right=0.98, top=0.94, bottom=0.09, wspace=0.08, hspace=0.17)
    leg_colors = ["#009E73", "#0072B2", "#E69F00", "#CC79A7", "#D55E00", "#56B4E9"]
    titles = [
        "(a) Physarum trail (log density)",
        "(b) Extracted anchored skeleton_core",
        "(c) Exclusive 6-station tour ring (legs)",
        "(d) Final 550 km network (ring + PG pool)",
    ]
    for idx, (ax, ttl) in enumerate(zip(axes.flat, titles)):
        ax.imshow(relief, extent=bounds, origin="upper", cmap="gray", vmin=0, vmax=1)
        if idx == 0:
            ax.imshow(np.ma.masked_where(~mask, log_tr), extent=bounds, origin="upper",
                      cmap="YlGn", vmin=vmin, vmax=vmax, interpolation="nearest", zorder=2)
        elif idx == 1:
            ax.imshow(np.ma.masked_where(~mask, log_tr), extent=bounds, origin="upper",
                      cmap="YlGn", alpha=0.35, vmin=vmin, vmax=vmax, interpolation="nearest", zorder=2)
            _draw_edges(ax, surface, skeleton_edges, "#19343a", lw=0.75, zorder=4)
        elif idx == 2:
            for leg_i, leg in enumerate(design_550.ring_legs):
                _draw_edges(ax, surface, leg, leg_colors[leg_i % len(leg_colors)], lw=1.6, zorder=4)
        else:
            ring_all = set().union(*design_550.ring_legs)
            added = design_550.network.edges - ring_all
            _draw_edges(ax, surface, ring_all, METHODS_COLOR_PALETTE["PG"], lw=1.45, zorder=4)
            _draw_edges(ax, surface, added, "#555555", lw=1.1, ls="--", zorder=5)
        _decorate_map_panel(ax, surface, box, scale_km=25, title=ttl)

    handles = [
        Line2D([], [], color=METHODS_COLOR_PALETTE["PG"], lw=1.6, label="Tour ring edges"),
        Line2D([], [], color="#555555", lw=1.2, ls="--", label="Added PG-guided A* paths"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=8.0, bbox_to_anchor=(0.5, 0.01))
    _save_fig(fig, fig_dir, "fig2_pipeline")


def fig3_networks_550(surface, net_records: dict, pg_median_seed: int, t_hit_map: np.ndarray, fig_dir: Path) -> None:
    """550 km networks (AG, AD, TO, PG median seed) over T hazard map highlighting vulnerable ring segments."""
    specs = [
        ("AG", "", "(a) A*-guided (AG, 550 km)"),
        ("AD", "", "(b) Diversity-tuned A* (AD, 550 km)"),
        ("TO", "", "(c) Terrain-only (TO, 550 km)"),
        ("PG", pg_median_seed, f"(d) Physarum-guided (PG seed {pg_median_seed}, 550 km)"),
    ]
    relief = _hillshade_relief(surface)
    bounds = extent(surface.prepared)
    box = _stations_box(surface, margin_km=13.0, ratio=1.28)
    # Normalise T hazard map for clear underlying contrast
    hi = float(np.percentile(t_hit_map[t_hit_map > 0], 99)) if np.any(t_hit_map > 0) else 1.0

    fig, axes = plt.subplots(2, 2, figsize=(7.16, 5.55))
    fig.subplots_adjust(left=0.02, right=0.98, top=0.94, bottom=0.10, wspace=0.08, hspace=0.18)
    for ax, (method, seed, ttl) in zip(axes.flat, specs):
        rec = net_records.get((method, seed, 550))
        ax.imshow(relief, extent=bounds, origin="upper", cmap="gray", vmin=0, vmax=1)
        ax.imshow(
            np.ma.masked_where(t_hit_map <= 0, t_hit_map),
            extent=bounds, origin="upper", cmap="Oranges", vmin=0, vmax=hi, alpha=0.42, zorder=2,
        )
        if rec is not None:
            design = rec["design"]
            ring_edges = set().union(*design.ring_legs) if design.ring_legs else set()
            added = design.network.edges - ring_edges
            _draw_edges(ax, surface, added, "#5a6b73", lw=0.9, ls="--", zorder=3)
            _draw_edges(ax, surface, ring_edges, STYLE_MAP[method]["color"], lw=1.35, zorder=4)
            sep = ring_separation_metrics(surface, design.ring_legs, square_side_m=21 * surface.cell)
            vuln = sep.get("vulnerable_edges", set())
            _draw_edges(ax, surface, vuln, "#D55E00", lw=2.2, zorder=6)
            v_pct = 100.0 * float(sep["ring_vulnerable_share"] or 0.0)
            ttl_full = f"{ttl} (vuln {v_pct:.1f}%)"
        else:
            ttl_full = f"{ttl} (unavailable)"
        _decorate_map_panel(ax, surface, box, scale_km=25, title=ttl_full)

    handles = [
        Line2D([], [], color=METHODS_COLOR_PALETTE["PG"], lw=1.5, label="PG ring"),
        Line2D([], [], color=METHODS_COLOR_PALETTE["AG"], lw=1.5, label="Control ring"),
        Line2D([], [], color="#5a6b73", lw=1.0, ls="--", label="Added pool paths"),
        Line2D([], [], color="#D55E00", lw=2.2, label="Vulnerable ring (< 5.04 km)"),
        Patch(facecolor="#D95F02", alpha=0.45, label="T hazard density"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=8.0, bbox_to_anchor=(0.5, 0.0))
    _save_fig(fig, fig_dir, "fig3_networks_550")


def _plot_availability_for_budget(rows: list[dict], pg_ci_rows: list[dict], kmb_identical: bool, budget: int, fig_dir: Path, fname: str) -> None:
    models = ("U", "T", "R")
    model_names = {"U": "Uniform (U)", "T": "Terrain difficulty (T)", "R": "Rockiness (R)"}
    methods = ["PG", "AG", "AD", "MG", "TO"] if kmb_identical else ["PG", "AG", "AD", "MG", "KMB", "TO"]
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.95), sharey=True)
    fig.subplots_adjust(left=0.08, right=0.985, top=0.87, bottom=0.25, wspace=0.10)

    ci_lookup = {(r["hazard_model"], int(r["cuts"])): r for r in pg_ci_rows if int(float(r["budget_km"])) == budget}
    lows = []
    for idx, (ax, model) in enumerate(zip(axes, models)):
        for m in methods:
            sub = [
                r for r in rows
                if r["method"] == m
                and int(float(r["budget_km"])) == budget
                and int(r["square_side_cells"]) in (0, 21)
                and (r["damage"] == "intact" or r["hazard_model"] == model)
            ]
            if not sub:
                continue
            sub.sort(key=lambda r: int(r["cuts"]))
            xs = np.array([int(r["cuts"]) for r in sub], dtype=int)
            ys = np.array([100.0 * float(r["reachable_share"]) for r in sub], dtype=float)
            lows.append(float(ys.min()))
            st = STYLE_MAP[m]
            lbl = "MST/KMB-guided (MG)" if (m == "MG" and kmb_identical) else st["label"]
            ax.plot(xs, ys, label=lbl if idx == 0 else None, color=st["color"], ls=st["ls"],
                    marker=st["marker"], lw=st["lw"], markersize=4.0, zorder=st["zorder"])
            if m == "PG":
                lo_band, hi_band = [], []
                for x_val, y_val, rec in zip(xs, ys, sub):
                    ci_r = ci_lookup.get((model, int(x_val)))
                    if ci_r and ci_r.get("lo_95_pct") is not None:
                        lo_band.append(float(ci_r["lo_95_pct"]))
                        hi_band.append(float(ci_r["hi_95_pct"]))
                    elif rec.get("reachable_share_sd") is not None and rec["reachable_share_sd"] != "":
                        sd_pct = 100.0 * float(rec["reachable_share_sd"])
                        lo_band.append(max(0.0, y_val - sd_pct))
                        hi_band.append(min(100.0, y_val + sd_pct))
                    else:
                        lo_band.append(y_val)
                        hi_band.append(y_val)
                if lo_band:
                    lows.append(min(lo_band))
                    ax.fill_between(xs, lo_band, hi_band, color=st["color"], alpha=0.16, zorder=2)
        ax.set_title(model_names[model], fontsize=9.0, fontweight="semibold")
        ax.set_xticks(sorted({int(r["cuts"]) for r in rows if int(r["square_side_cells"]) in (0, 21)}))
        ax.grid(True, linestyle=":", linewidth=0.6, alpha=0.55)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        if idx == 0:
            ax.set_ylabel("Reachable station pairs (%)")
    ymin = max(0.0, math.floor(min(lows) - 3.0)) if lows else 0.0
    for ax in axes:
        ax.set_ylim(ymin, 100.8)
    fig.supxlabel("Number of 5.04 km square closures (k)", fontsize=8.5, y=0.12)
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=8.0, bbox_to_anchor=(0.5, -0.02))
    _save_fig(fig, fig_dir, fname)


def fig5_forest(c1_rows: list[dict], c2_rows: list[dict], kmb_identical: bool, fig_dir: Path) -> None:
    """Forest plot of H3, H4, H6 differences (pp) with 95% CIs side-by-side for C1 and C2."""
    if not c1_rows:
        return
    refs = ["AG", "AD", "MG", "TO"] if kmb_identical else ["AG", "AD", "MG", "KMB", "TO"]
    cells = [(m, k, b) for m in ("U", "T", "R") for k in (3, 10) for b in (500, 550)]
    c1_map = {(r["reference"], r["hazard_model"], int(r["cuts"]), int(r["budget_km"])): r for r in c1_rows}
    c2_map = {(r["reference"], r["hazard_model"], int(r["cuts"]), int(r["budget_km"])): r for r in c2_rows}

    fig, axes = plt.subplots(1, len(refs), figsize=(7.16, 4.6), sharey=True)
    if len(refs) == 1:
        axes = [axes]
    fig.subplots_adjust(left=0.14, right=0.98, top=0.84, bottom=0.14, wspace=0.12)
    y_pos = np.arange(len(cells), dtype=float)
    y_labels = [f"{m}-k{k} ({b})" for m, k, b in cells]

    for col_idx, (ax, ref) in enumerate(zip(axes, refs)):
        ax.axvline(0.0, color="#333333", linestyle="--", linewidth=0.9, zorder=1)
        for idx, cell in enumerate(cells):
            key = (ref, *cell)
            r1 = c1_map.get(key)
            r2 = c2_map.get(key)
            if r1 is not None:
                d1, lo1, hi1 = float(r1["difference_pp"]), float(r1["lower_95_pp"]), float(r1["upper_95_pp"])
                sig1 = float(r1.get("p_holm", 1.0)) < 0.05
                ax.errorbar(d1, idx + 0.14, xerr=[[d1 - lo1], [hi1 - d1]], fmt="o" if sig1 else "s",
                            ms=4.2, color=STYLE_MAP[ref]["color"], elinewidth=1.3, capsize=2,
                            markerfacecolor=STYLE_MAP[ref]["color"] if sig1 else "white", zorder=4,
                            label="C1 (* Holm p<0.05)" if (col_idx == 0 and idx == 0) else None)
            if r2 is not None:
                d2, lo2, hi2 = float(r2["difference_pp"]), float(r2["lower_95_pp"]), float(r2["upper_95_pp"])
                sig2 = float(r2.get("p_holm", 1.0)) < 0.05
                ax.errorbar(d2, idx - 0.14, xerr=[[d2 - lo2], [hi2 - d2]], fmt="^" if sig2 else "v",
                            ms=3.8, color="#19343a", elinewidth=1.0, ls="--", capsize=2,
                            markerfacecolor="#19343a" if sig2 else "white", zorder=3,
                            label="C2 replication" if (col_idx == 0 and idx == 0) else None)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(y_labels)
        ax.invert_yaxis()
        ax.grid(axis="x", linestyle=":", linewidth=0.6, alpha=0.55)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        title_ref = "MST/KMB" if (ref == "MG" and kmb_identical) else ref
        ax.set_title(f"PG - {title_ref}", fontsize=8.8, fontweight="semibold")
    fig.supxlabel("Reachable pair share difference (percentage points, 95% CI)", fontsize=8.5, y=0.05)
    handles, labels = [], []
    handles.extend([
        Line2D([], [], marker="o", color="#0072B2", linestyle="-", lw=1.2, markersize=4.5, label="C1 (filled = Holm p < 0.05)"),
        Line2D([], [], marker="^", color="#19343a", linestyle="--", lw=1.0, markersize=4.2, label="C2 replication (filled = Holm p < 0.05)"),
    ])
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False, fontsize=8.0, bbox_to_anchor=(0.54, 0.99))
    _save_fig(fig, fig_dir, "fig5_forest")


def fig6_scale_heatmaps(h5_rows: list[dict], fig_dir: Path) -> None:
    """Heatmaps of PG - AG (pp) over obstacle size (1,3,7,21) x k (1,3,5,10) for U, T, R."""
    sizes = [1, 3, 7, 21]
    counts = [1, 3, 5, 10]
    budgets = sorted({int(float(r["budget_km"])) for r in h5_rows if float(r.get("budget_km", 0)) in (500, 550)})
    if not budgets:
        return
    lookup = {
        (r["method"], int(float(r["budget_km"])), r["hazard_model"], int(r["square_side_cells"]), int(r["cuts"])): float(r["reachable_share"])
        for r in h5_rows
        if r["damage"] == "shared_squares" and r["method"] in ("PG", "AG")
    }
    models = ("U", "T", "R")
    fig, axes = plt.subplots(len(budgets), 3, figsize=(7.16, 2.35 * len(budgets) + 0.5), sharex=True, sharey=True, squeeze=False)
    fig.subplots_adjust(left=0.09, right=0.89, top=0.90, bottom=0.14, wspace=0.10, hspace=0.22)
    mats = {}
    vmax = 1.0
    for b in budgets:
        for m in models:
            arr = np.full((len(sizes), len(counts)), np.nan)
            for i, s in enumerate(sizes):
                for j, k in enumerate(counts):
                    pg_v = lookup.get(("PG", b, m, s, k))
                    ag_v = lookup.get(("AG", b, m, s, k))
                    if pg_v is not None and ag_v is not None:
                        arr[i, j] = 100.0 * (pg_v - ag_v)
            mats[(b, m)] = arr
            if np.isfinite(arr).any():
                vmax = max(vmax, float(np.nanmax(np.abs(arr))))

    im = None
    for row_i, b in enumerate(budgets):
        for col_i, m in enumerate(models):
            ax = axes[row_i, col_i]
            arr = mats[(b, m)]
            im = ax.imshow(arr, cmap="BrBG", vmin=-vmax, vmax=vmax, origin="lower")
            for i in range(len(sizes)):
                for j in range(len(counts)):
                    if np.isfinite(arr[i, j]):
                        val = arr[i, j]
                        txt_col = "white" if abs(val) > 0.65 * vmax else "#19343a"
                        ax.text(j, i, f"{val:+.1f}", ha="center", va="center", fontsize=8.0, color=txt_col)
            ax.set_xticks(range(len(counts)))
            ax.set_xticklabels([str(k) for k in counts])
            ax.set_yticks(range(len(sizes)))
            ax.set_yticklabels([f"{s} ({s*0.24:.2f} km)" for s in sizes])
            if row_i == 0:
                ax.set_title(f"Model {m}", fontsize=9.0, fontweight="semibold")
            if col_i == 0:
                ax.set_ylabel(f"{b} km\nSide (cells)", fontsize=8.2)
    if im is not None:
        cbar_ax = fig.add_axes([0.91, 0.16, 0.018, 0.70])
        fig.colorbar(im, cax=cbar_ax, label="PG - AG (pp)")
    fig.supxlabel("Number of square closures (k)", fontsize=8.5, y=0.04)
    _save_fig(fig, fig_dir, "fig6_scale_heatmaps")


def fig7_tradeoff(network_rows: list[dict], per_net_rows: list[dict], kmb_identical: bool, fig_dir: Path) -> None:
    """Intact mean shortest trip (km) vs reachable pair share (%) on U-k3 and T-k10."""
    specs = [("U", 3, "(a) Uniform, k = 3 (550 km)"), ("T", 10, "(b) Terrain-weighted, k = 10 (550 km)")]
    budget = 550
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 3.05))
    fig.subplots_adjust(left=0.09, right=0.985, top=0.88, bottom=0.22, wspace=0.18)

    trip_by_net = {
        (r["method"], str(r["seed"]), int(float(r["budget_km"]))): float(r["intact_mean_trip_km"])
        for r in network_rows
        if r.get("intact_mean_trip_km") not in (None, "")
    }
    methods = ["PG", "AG", "AD", "MG", "TO"] if kmb_identical else ["PG", "AG", "AD", "MG", "KMB", "TO"]

    for idx, (ax, (model, k, ttl)) in enumerate(zip(axes, specs)):
        pg_pts_x, pg_pts_y = [], []
        for r in per_net_rows:
            if (
                r["method"] == "PG"
                and int(float(r["budget_km"])) == budget
                and r["damage"] == "shared_squares"
                and int(r["square_side_cells"]) == 21
                and int(r["cuts"]) == k
                and r["hazard_model"] == model
            ):
                tx = trip_by_net.get(("PG", str(r["seed"]), budget))
                if tx is not None:
                    pg_pts_x.append(tx)
                    pg_pts_y.append(100.0 * float(r["reachable_share"]))
        if pg_pts_x:
            ax.scatter(pg_pts_x, pg_pts_y, s=16, alpha=0.45, color=STYLE_MAP["PG"]["color"],
                       edgecolors="none", label="PG seeds" if idx == 0 else None, zorder=3)
            ax.scatter([np.mean(pg_pts_x)], [np.mean(pg_pts_y)], s=65, marker="o",
                       color=STYLE_MAP["PG"]["color"], edgecolors="#19343a", lw=1.0,
                       label="PG mean" if idx == 0 else None, zorder=6)

        for m in methods:
            if m == "PG":
                continue
            pts = [
                r for r in per_net_rows
                if r["method"] == m
                and int(float(r["budget_km"])) == budget
                and r["damage"] == "shared_squares"
                and int(r["square_side_cells"]) == 21
                and int(r["cuts"]) == k
                and r["hazard_model"] == model
            ]
            if not pts:
                continue
            tx = trip_by_net.get((m, "", budget))
            if tx is None:
                continue
            ty = 100.0 * float(np.mean([float(p["reachable_share"]) for p in pts]))
            st = STYLE_MAP[m]
            lbl = "MST/KMB (MG)" if (m == "MG" and kmb_identical) else st["label"]
            ax.scatter([tx], [ty], s=60, marker=st["marker"], color=st["color"],
                       edgecolors="#19343a", lw=0.8, label=lbl if idx == 0 else None, zorder=5)
        ax.set_title(ttl, fontsize=9.0, fontweight="semibold")
        ax.set_xlabel("Mean intact shortest trip (km)")
        if idx == 0:
            ax.set_ylabel("Reachable station pairs (%)")
        ax.grid(True, linestyle=":", linewidth=0.6, alpha=0.55)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=8.0, bbox_to_anchor=(0.5, -0.08))
    _save_fig(fig, fig_dir, "fig7_tradeoff")


def fig8_mechanism(mech_rows: list[dict], kmb_identical: bool, fig_dir: Path) -> None:
    """D2 mechanism summary: exposure_T, parallel_share (%), and pairs_lost_per_hit at 550 km."""
    sub = [r for r in mech_rows if int(float(r["budget_km"])) == 550]
    if not sub:
        return
    methods = ["PG", "AG", "AD", "MG", "TO"] if kmb_identical else ["PG", "AG", "AD", "MG", "KMB", "TO"]
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.85))
    fig.subplots_adjust(left=0.08, right=0.985, top=0.86, bottom=0.24, wspace=0.28)
    metrics = [
        ("exposure_T", 1.0, "(a) Terrain exposure (x1000)"),
        ("parallel_share", 100.0, "(b) Parallel link share (%)"),
        ("pairs_lost_per_hit_T", 1.0, "(c) Pairs lost per T hit (k=1)"),
    ]
    for ax, (key, scale, ttl) in zip(axes, metrics):
        xs = np.arange(len(methods))
        means, sds, cols, xlbls = [], [], [], []
        for m in methods:
            vals = [scale * float(r[key]) for r in sub if r["method"] == m and r.get(key) not in (None, "")]
            means.append(float(np.mean(vals)) if vals else 0.0)
            sds.append(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0)
            cols.append(STYLE_MAP[m]["color"])
            xlbls.append("MG/KMB" if (m == "MG" and kmb_identical) else m)
        ax.bar(xs, means, yerr=sds, color=cols, capsize=3, edgecolor="#19343a", linewidth=0.6, alpha=0.88)
        ax.set_xticks(xs)
        ax.set_xticklabels(xlbls, fontsize=8.0)
        ax.set_title(ttl, fontsize=8.8, fontweight="semibold")
        ax.grid(axis="y", linestyle=":", linewidth=0.6, alpha=0.55)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    _save_fig(fig, fig_dir, "fig8_mechanism")


def fig9_exploration(exp_rows: list[dict], selected_id: str, fig_dir: Path) -> None:
    """Stage A1 48 PG variants: tuning score (mean PG-AG pp) vs intact trip (km)."""
    if not exp_rows:
        return
    fig, ax = plt.subplots(figsize=(3.5, 3.0))
    adm = [r for r in exp_rows if str(r["admissible"]).lower() == "true" and r["variant_id"] != selected_id]
    inadm = [r for r in exp_rows if str(r["admissible"]).lower() != "true" and r["variant_id"] != selected_id]
    sel = [r for r in exp_rows if r["variant_id"] == selected_id]

    if inadm:
        ax.scatter(
            [float(r["mean_trip_km"]) for r in inadm], [float(r["score_pp"]) for r in inadm],
            s=28, color="#BBBBBB", marker="x", label="Inadmissible", zorder=2,
        )
    if adm:
        ax.scatter(
            [float(r["mean_trip_km"]) for r in adm], [float(r["score_pp"]) for r in adm],
            s=32, color=METHODS_COLOR_PALETTE["AD"], edgecolors="#19343a", linewidth=0.5, label="Admissible", zorder=3,
        )
    if sel:
        r = sel[0]
        ax.scatter(
            [float(r["mean_trip_km"])], [float(r["score_pp"])],
            s=95, color=METHODS_COLOR_PALETTE["PG"], marker="*", edgecolors="#19343a", linewidth=0.8,
            label=f"Selected ({selected_id})", zorder=5,
        )
    ax.axhline(0.0, color="#555555", linestyle="--", linewidth=0.8, zorder=1)
    ax.set_xlabel("Mean intact shortest trip (km)")
    ax.set_ylabel("Tuning score PG - AG (pp)")
    ax.set_title("A1 Exploration Grid (Tuning Seeds)", fontsize=9.0, fontweight="semibold")
    ax.grid(True, linestyle=":", linewidth=0.6, alpha=0.55)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="best", frameon=True, facecolor="white", framealpha=0.88, fontsize=7.8)
    _save_fig(fig, fig_dir, "fig9_exploration")


def fig10_ablation(ablation_rows: list[dict], fig_dir: Path) -> None:
    """Pool ablation (PG own_guided vs PG shared vs AG vs TO vs PG_default) at 500 & 550 km."""
    if not ablation_rows:
        return
    cells = [("U", 3), ("U", 10), ("T", 3), ("T", 10), ("R", 3), ("R", 10)]
    arms = ["PG", "PG_shared", "PG_default", "AG", "TO"]
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 3.0), sharey=True)
    fig.subplots_adjust(left=0.08, right=0.985, top=0.87, bottom=0.25, wspace=0.10)
    lookup = {(r["method"], int(float(r["budget_km"])), r["hazard_model"], int(r["cuts"])): 100.0 * float(r["reachable_share"]) for r in ablation_rows}
    for idx, (ax, b) in enumerate(zip(axes, (500, 550))):
        xs = np.arange(len(cells))
        for m in arms:
            ys = [lookup.get((m, b, mod, k), np.nan) for mod, k in cells]
            if not any(np.isfinite(ys)):
                continue
            st = STYLE_MAP[m]
            ax.plot(xs, ys, label=st["label"] if idx == 0 else None, color=st["color"], ls=st["ls"],
                    marker=st["marker"], lw=st["lw"], markersize=4.2)
        ax.set_xticks(xs)
        ax.set_xticklabels([f"{mod}-k{k}" for mod, k in cells], fontsize=8.0)
        ax.set_title(f"Budget {b} km", fontsize=9.0, fontweight="semibold")
        ax.grid(True, linestyle=":", linewidth=0.6, alpha=0.55)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        if idx == 0:
            ax.set_ylabel("Reachable station pairs (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=8.0, bbox_to_anchor=(0.5, -0.02))
    _save_fig(fig, fig_dir, "fig10_ablation")


def fig11_native(native_rows: list[dict], comp_rows: list[dict], fig_dir: Path) -> None:
    """D3 native skeleton_core full and trace-trimmed (500/550) vs ring+pool PG and AG."""
    if not native_rows:
        return
    cells = [("U", 3), ("U", 10), ("T", 3), ("T", 10), ("R", 3), ("R", 10)]
    fig, ax = plt.subplots(figsize=(7.16, 2.95))
    fig.subplots_adjust(left=0.08, right=0.985, top=0.86, bottom=0.25)
    xs = np.arange(len(cells))
    series = [
        ("native_full", 0, "Native skeleton (untrimmed)", "#D55E00", "--", "^"),
        ("native_500", 500, "Native trimmed (<=500 km)", "#CC79A7", "-.", "v"),
        ("native_550", 550, "Native trimmed (<=550 km)", "#882255", ":", "D"),
    ]
    n_map = {(r["method"], int(float(r["budget_km"])), r["hazard_model"], int(r["cuts"])): 100.0 * float(r["reachable_share"]) for r in native_rows}
    c_map = {
        (r["method"], int(float(r["budget_km"])), r["hazard_model"], int(r["cuts"])): 100.0 * float(r["reachable_share"])
        for r in comp_rows if r["damage"] == "shared_squares" and int(r["square_side_cells"]) == 21
    }
    for m, b, lbl, col, ls, mk in series:
        ys = [n_map.get((m, b, mod, k), np.nan) for mod, k in cells]
        if any(np.isfinite(ys)):
            ax.plot(xs, ys, label=lbl, color=col, ls=ls, marker=mk, lw=1.5)
    for m, b in (("PG", 550), ("AG", 550)):
        ys = [c_map.get((m, b, mod, k), np.nan) for mod, k in cells]
        if any(np.isfinite(ys)):
            st = STYLE_MAP[m]
            ax.plot(xs, ys, label=f"{m} ring+pool ({b} km)", color=st["color"], ls=st["ls"], marker=st["marker"], lw=st["lw"])
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{mod}-k{k}" for mod, k in cells])
    ax.set_ylabel("Reachable station pairs (%)")
    ax.set_title("Native Physarum Skeleton vs Ring + Pool Designs", fontsize=9.0, fontweight="semibold")
    ax.grid(True, linestyle=":", linewidth=0.6, alpha=0.55)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower center", ncol=3, frameon=False, fontsize=8.0, bbox_to_anchor=(0.5, -0.34))
    _save_fig(fig, fig_dir, "fig11_native")


def fig12_separation(sep_rows: list[dict], kmb_identical: bool, fig_dir: Path) -> None:
    """D4 sensitivity to ring_separation_m {2400, 4000, 6000, 8000} under U-k3 and T-k3 (550 km)."""
    if not sep_rows:
        return
    methods = ["PG", "AG", "AD", "MG", "TO"] if kmb_identical else ["PG", "AG", "AD", "MG", "KMB", "TO"]
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 3.05))
    fig.subplots_adjust(left=0.08, right=0.985, top=0.87, bottom=0.30, wspace=0.22)
    panels = [
        ("U", "reachable_share", 100.0, "(a) U-k3 availability (%)"),
        ("T", "reachable_share", 100.0, "(b) T-k3 availability (%)"),
        ("U", "ring_vulnerable_share", 100.0, "(c) Vulnerable ring (%)"),
    ]
    xticks = sorted({float(r["ring_separation_m"]) / 1000.0 for r in sep_rows})
    for idx, (ax, (mod, col, scale, ttl)) in enumerate(zip(axes, panels)):
        for m in methods:
            sub = [
                r for r in sep_rows
                if r["method"] == m and int(float(r["budget_km"])) == 550 and r["hazard_model"] == mod and r.get(col) not in (None, "")
            ]
            if not sub:
                continue
            sub.sort(key=lambda r: float(r["ring_separation_m"]))
            xs = [float(r["ring_separation_m"]) / 1000.0 for r in sub]
            ys = [scale * float(r[col]) for r in sub]
            st = STYLE_MAP[m]
            lbl = "MST/KMB" if (m == "MG" and kmb_identical) else st["label"]
            ax.plot(xs, ys, label=lbl if idx == 0 else None, color=st["color"], ls=st["ls"], marker=st["marker"], lw=st["lw"], markersize=4.0)
        ax.axvline(5.04, color="#D55E00", linestyle=":", linewidth=1.0)
        if idx == 2:
            ymax = ax.get_ylim()[1]
            ax.text(5.16, ymax * 0.94, "5.04 km", color="#D55E00", fontsize=7.5, va="top")
        ax.set_xticks(xticks)
        ax.set_title(ttl, fontsize=8.8, fontweight="semibold")
        ax.grid(True, linestyle=":", linewidth=0.6, alpha=0.55)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.supxlabel("Ring arm separation threshold (km)", fontsize=8.5, y=0.14)
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=8.0, bbox_to_anchor=(0.5, -0.02))
    _save_fig(fig, fig_dir, "fig12_separation")


def fig13_adaptation(adapt_rows: list[dict], fig_dir: Path) -> None:
    """D5 post-closure adaptation (550 km): retained share, new km, and closed-map availability."""
    sub = [r for r in adapt_rows if int(float(r["budget_km"])) == 550]
    if not sub:
        return
    methods = ["AG_adapt", "TO_adapt", "PG_continue", "PG_restart"]
    labels = ["AG adapt", "TO adapt", "PG cont (+100)", "PG restart"]
    colors = [METHODS_COLOR_PALETTE["AG"], METHODS_COLOR_PALETTE["TO"], METHODS_COLOR_PALETTE["PG"], "#56B4E9"]
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.8))
    fig.subplots_adjust(left=0.08, right=0.985, top=0.86, bottom=0.22, wspace=0.28)
    metrics = [
        ("retained_length_share", 100.0, 100.0, "(a) Retained length (%)"),
        ("new_km", 1.0, None, "(b) Newly built road (km)"),
        ("reachable_share", 100.0, 100.0, "(c) Closed-map U-k3 (%)"),
    ]
    for ax, (key, scale, upper, ttl) in zip(axes, metrics):
        xs = np.arange(len(methods))
        means, sds = [], []
        for m in methods:
            vals = [scale * float(r[key]) for r in sub if r["method"] == m and r.get(key) not in (None, "") and str(r.get("feasible", "True")).lower() == "true"]
            means.append(float(np.mean(vals)) if vals else 0.0)
            sds.append(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0)
        lo_err = [min(sd, max(0.0, m)) for m, sd in zip(means, sds)]
        hi_err = [min(sd, max(0.0, upper - m)) if upper is not None else sd for m, sd in zip(means, sds)]
        ax.bar(xs, means, yerr=[lo_err, hi_err], color=colors, capsize=3, edgecolor="#19343a", lw=0.6, alpha=0.88)
        if upper is not None:
            ax.set_ylim(0, upper * 1.06)
        else:
            ax.set_ylim(bottom=0)
        ax.set_xticks(xs)
        ax.set_xticklabels(labels, fontsize=7.5, rotation=15, ha="right")
        ax.set_title(ttl, fontsize=8.8, fontweight="semibold")
        ax.grid(axis="y", linestyle=":", linewidth=0.6, alpha=0.55)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    _save_fig(fig, fig_dir, "fig13_adaptation")


def fig14_budgets(budgets_rows: list[dict], comp_rows: list[dict], kmb_identical: bool, fig_dir: Path) -> None:
    """D1 + main budget sweep {450, 500, 550, 600} km on U-k3 and T-k10."""
    combined = [
        r for r in comp_rows
        if r["damage"] == "shared_squares" and int(r["square_side_cells"]) == 21 and int(r["cuts"]) in (3, 10)
    ] + budgets_rows
    if not combined:
        return
    methods = ["PG", "AG", "AD", "MG", "TO"] if kmb_identical else ["PG", "AG", "AD", "MG", "KMB", "TO"]
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 3.05), sharey=False)
    fig.subplots_adjust(left=0.08, right=0.985, top=0.87, bottom=0.30, wspace=0.18)
    b_ticks = sorted({int(float(r["budget_km"])) for r in combined})
    for idx, (ax, (mod, k, ttl)) in enumerate(zip(axes, [("U", 3, "(a) U-k3 across budgets"), ("T", 10, "(b) T-k10 across budgets")])):
        for m in methods:
            pts = {
                int(float(r["budget_km"])): 100.0 * float(r["reachable_share"])
                for r in combined
                if r["method"] == m and r["hazard_model"] == mod and int(r["cuts"]) == k and r.get("reachable_share") not in (None, "")
            }
            if not pts:
                continue
            xs = sorted(pts)
            ys = [pts[x] for x in xs]
            st = STYLE_MAP[m]
            lbl = "MST/KMB" if (m == "MG" and kmb_identical) else st["label"]
            ax.plot(xs, ys, label=lbl if idx == 0 else None, color=st["color"], ls=st["ls"], marker=st["marker"], lw=st["lw"], markersize=4.2)
        ax.set_xticks(b_ticks)
        ax.set_title(ttl, fontsize=9.0, fontweight="semibold")
        ax.grid(True, linestyle=":", linewidth=0.6, alpha=0.55)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        if idx == 0:
            ax.set_ylabel("Reachable station pairs (%)")
    fig.supxlabel("Length budget (km)", fontsize=8.5, y=0.14)
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=8.0, bbox_to_anchor=(0.5, -0.02))
    _save_fig(fig, fig_dir, "fig14_budgets")


def generate_all_figures(
    surface,
    config,
    results_dir: Path,
    paper_dir: Path,
    meta: dict,
    kmb_identical: bool,
) -> list[str]:
    """Generate all paper/figures/*.png and *.pdf available from current stage outputs."""
    _configure_rc()
    fig_dir = paper_dir / "figures"
    generated: list[str] = []

    fig1_study_area(surface, config, fig_dir)
    generated.append("fig1_study_area")

    if meta.get("pg_pipeline_trace") is not None and meta.get("pg_pipeline_design_550") is not None:
        fig2_pipeline(surface, meta["pg_pipeline_trace"], meta["pg_pipeline_skeleton"], meta["pg_pipeline_design_550"], fig_dir)
        generated.append("fig2_pipeline")

    if meta.get("map_designs_550"):
        t_map = meta.get("t_hit_map")
        if t_map is None:
            t_map = hazard_hit_map(surface, "T", 21)
        fig3_networks_550(surface, meta["map_designs_550"], meta["pg_median_seed"], t_map, fig_dir)
        generated.append("fig3_networks_550")

    comp_rows = _read_csv(results_dir / "comparison.csv")
    if comp_rows:
        pg_ci = meta.get("pg_availability_ci", [])
        _plot_availability_for_budget(comp_rows, pg_ci, kmb_identical, 550, fig_dir, "fig4_availability")
        generated.append("fig4_availability")
        _plot_availability_for_budget(comp_rows, pg_ci, kmb_identical, 500, fig_dir, "fig4b_availability_500")
        generated.append("fig4b_availability_500")

    c1_forest = _read_csv(results_dir / "tests_H3_C1.csv") + _read_csv(results_dir / "tests_H4_C1.csv") + _read_csv(results_dir / "tests_H6_C1.csv")
    c2_forest = _read_csv(results_dir / "tests_H3_C2.csv") + _read_csv(results_dir / "tests_H4_C2.csv") + _read_csv(results_dir / "tests_H6_C2.csv")
    if c1_forest:
        fig5_forest(c1_forest, c2_forest, kmb_identical, fig_dir)
        generated.append("fig5_forest")

    h5_rows = _read_csv(results_dir / "h5_grid.csv")
    if h5_rows:
        fig6_scale_heatmaps(h5_rows, fig_dir)
        generated.append("fig6_scale_heatmaps")

    net_rows = _read_csv(results_dir / "networks.csv")
    per_net_rows = _read_csv(results_dir / "by_network.csv")
    if net_rows and per_net_rows:
        fig7_tradeoff(net_rows, per_net_rows, kmb_identical, fig_dir)
        generated.append("fig7_tradeoff")

    mech_rows = _read_csv(results_dir / "mechanism.csv")
    if mech_rows:
        fig8_mechanism(mech_rows, kmb_identical, fig_dir)
        generated.append("fig8_mechanism")

    exp_rows = _read_csv(results_dir / "exploration_PG.csv")
    if exp_rows and (results_dir / "selection_PG.json").is_file():
        sel_pg = json.loads((results_dir / "selection_PG.json").read_text(encoding="utf-8"))
        fig9_exploration(exp_rows, sel_pg["selected"]["variant_id"], fig_dir)
        generated.append("fig9_exploration")

    abl_rows = _read_csv(results_dir / "ablation_pool.csv")
    if abl_rows:
        fig10_ablation(abl_rows, fig_dir)
        generated.append("fig10_ablation")

    nat_rows = _read_csv(results_dir / "native.csv")
    if nat_rows:
        fig11_native(nat_rows, comp_rows, fig_dir)
        generated.append("fig11_native")

    sep_rows = _read_csv(results_dir / "sensitivity_separation.csv")
    if sep_rows:
        fig12_separation(sep_rows, kmb_identical, fig_dir)
        generated.append("fig12_separation")

    adp_rows = _read_csv(results_dir / "adaptation.csv")
    if adp_rows:
        fig13_adaptation(adp_rows, fig_dir)
        generated.append("fig13_adaptation")

    bud_rows = _read_csv(results_dir / "budgets_450_600.csv")
    if bud_rows:
        fig14_budgets(bud_rows, comp_rows, kmb_identical, fig_dir)
        generated.append("fig14_budgets")

    return generated
