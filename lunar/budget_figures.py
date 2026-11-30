"""Publication figures from the archived roads and 350-step trace of the first run."""

import csv
import json

import matplotlib
matplotlib.use("Agg")
from matplotlib import patheffects as pe, pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import LightSource, LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np

from pathlib import Path

from .budget_experiment import geographic_scenarios
from .network import Network, trace_mask
from .report import cells_xy, extent
from .resilience import RoadGraph


_METHOD_ORDER = ("physarum", "astar", "mst", "kmb", "terrain")
_METHOD_STYLES = {
    "physarum": {"label": "По скелету Physarum", "color": "#09684e", "ls": "-", "marker": "o", "lw": 2.0, "zorder": 5},
    "astar": {"label": "Сеть A*", "color": "#24557e", "ls": "-", "marker": "s", "lw": 1.65, "zorder": 4},
    "mst": {"label": "Дерево MST", "color": "#b86b15", "ls": "--", "marker": "^", "lw": 1.65, "zorder": 3},
    "kmb": {"label": "Дерево KMB", "color": "#7b4b94", "ls": ":", "marker": "v", "lw": 1.5, "zorder": 3},
    "terrain": {"label": "Только по рельефу", "color": "#4f5d63", "ls": "-.", "marker": "D", "lw": 1.65, "zorder": 4},
}


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    """Return all rows of a CSV file as dicts, or [] if the file does not exist."""
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _save_figure(fig, output: Path, name: str) -> None:
    """Save a figure at 300 dpi and close it."""
    fig.savefig(output / f"{name}.png", dpi=300, bbox_inches="tight", pad_inches=0.05, facecolor="white")
    plt.close(fig)


def _collapse_mst_kmb(rows: list[dict[str, str]], keys: tuple[str, ...]) -> tuple[tuple[str, ...], dict[str, str]]:
    """Collapse MST and KMB legend entries when all plotted numeric series coincide."""
    by_method = {m: [r for r in rows if r["method"] == m] for m in ("mst", "kmb")}
    labels = {m: _METHOD_STYLES[m]["label"] for m in _METHOD_ORDER}
    if not by_method["mst"] or len(by_method["mst"]) != len(by_method["kmb"]):
        return _METHOD_ORDER, labels
    same = all(
        np.isclose(float(a[k]), float(b[k]), rtol=1e-9, atol=1e-12)
        for a, b in zip(by_method["mst"], by_method["kmb"])
        for k in keys
    )
    if not same:
        return _METHOD_ORDER, labels
    labels["mst"] = "Деревья MST и KMB"
    return ("physarum", "astar", "mst", "terrain"), labels


def _fmt_ru(value: float, digits: int = 2) -> str:
    """Format a decimal number with a comma separator for Russian figure labels."""
    return f"{value:.{digits}f}".replace(".", ",")


def _plot_availability_by_squares(output: Path, budgets: list[int], square_side_m: float) -> None:
    """Plot reachable_share and all_connected_share vs closed geographic squares (0..3)."""
    rows = [
        r for r in _read_csv_rows(output / "comparison.csv")
        if r["method"] in _METHOD_ORDER and (
            (r["damage"] == "intact" and int(r["cuts"]) == 0)
            or (r["damage"] == "shared_squares" and int(r["cuts"]) in (1, 2, 3))
        )
    ]
    if not rows or not budgets:
        return
    rows.sort(key=lambda r: (int(float(r["budget_km"])), _METHOD_ORDER.index(r["method"]), int(r["cuts"])))
    methods, labels = _collapse_mst_kmb(rows, ("budget_km", "cuts", "reachable_share", "all_connected_share"))
    square_km = _fmt_ru(square_side_m / 1000.0, 2)
    metrics = (
        ("reachable_share", "Доступные пары станций, %"),
        ("all_connected_share", "Все 6 станций связны, %"),
    )
    fig, axes = plt.subplots(2, len(budgets), figsize=(7.6, 5.35), sharex=True, squeeze=False)
    fig.subplots_adjust(left=0.09, right=0.985, top=0.90, bottom=0.17, wspace=0.16, hspace=0.18)
    for row_idx, (metric, ylabel) in enumerate(metrics):
        row_lows = []
        for col_idx, budget in enumerate(budgets):
            ax = axes[row_idx, col_idx]
            for method in methods:
                sub = [
                    r for r in rows
                    if r["method"] == method and int(float(r["budget_km"])) == int(budget)
                ]
                if not sub:
                    continue
                xs = np.array([int(r["cuts"]) for r in sub], dtype=int)
                ys = np.array([100.0 * float(r[metric]) for r in sub], dtype=float)
                row_lows.append(float(ys.min()))
                st = _METHOD_STYLES[method]
                ax.plot(
                    xs, ys, label=labels[method] if (row_idx == 0 and col_idx == 0) else None,
                    color=st["color"], linestyle=st["ls"], marker=st["marker"],
                    linewidth=st["lw"], markersize=5.0, zorder=st["zorder"],
                )
                if method == "physarum" and metric == "reachable_share":
                    sds = np.array([
                        100.0 * float(r["reachable_share_network_sd"])
                        if r.get("reachable_share_network_sd") else 0.0
                        for r in sub
                    ])
                    lo_band = np.clip(ys - sds, 0.0, 100.0)
                    row_lows.append(float(lo_band.min()))
                    ax.fill_between(
                        xs, lo_band, np.clip(ys + sds, 0.0, 100.0),
                        color=st["color"], alpha=0.12, zorder=2,
                    )
            ax.set_xticks([0, 1, 2, 3])
            ax.set_xlim(-0.15, 3.15)
            ax.grid(True, linestyle=":", linewidth=0.6, alpha=0.55)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            if row_idx == 0:
                ax.set_title(f"Бюджет {budget:g} км", fontsize=10.5, fontweight="semibold", color="#19343a", pad=6)
            if col_idx == 0:
                ax.set_ylabel(ylabel, fontsize=9, color="#19343a")
        ymin = max(0.0, np.floor(min(row_lows) - 2.0)) if row_lows else 0.0
        for col_idx in range(len(budgets)):
            axes[row_idx, col_idx].set_ylim(ymin, 100.8)
    fig.supxlabel(f"Число общих закрытых квадратов ({square_km}×{square_km} км)", fontsize=9.2, color="#19343a", y=0.075)
    handles, legend_labels = axes[0, 0].get_legend_handles_labels()
    if handles:
        fig.legend(
            handles, legend_labels, loc="lower center", ncol=len(handles), frameon=False,
            fontsize=8.6, columnspacing=1.2, bbox_to_anchor=(0.5, -0.01),
        )
    _save_figure(fig, output, "availability_by_squares")


def _plot_sensitivity_separation(output: Path, budgets: list[int], square_side_m: float) -> None:
    """Plot sensitivity of availability and ring separation geometry to RING_SEPARATION_M."""
    rows = [
        r for r in _read_csv_rows(output / "sensitivity_separation.csv")
        if r["method"] in _METHOD_ORDER
    ]
    if not rows or not budgets:
        return
    rows.sort(key=lambda r: (
        float(r["ring_separation_m"]), int(float(r["budget_km"])), _METHOD_ORDER.index(r["method"])
    ))
    methods, labels = _collapse_mst_kmb(
        rows, ("ring_separation_m", "budget_km", "reachable_share", "ring_vulnerable_share")
    )
    square_km = square_side_m / 1000.0
    square_str = _fmt_ru(square_km, 2)
    upper_budget = max(budgets)
    fig, axes = plt.subplots(2, 2, figsize=(7.6, 5.5), sharex=True)
    fig.subplots_adjust(left=0.09, right=0.985, top=0.91, bottom=0.18, wspace=0.22, hspace=0.23)
    specs = [
        (axes[0, 0], budgets[0], "reachable_share", 100.0, f"а   Доступность при 3 кв. ({budgets[0]:g} км), %"),
        (axes[0, 1], upper_budget, "reachable_share", 100.0, f"б   Доступность при 3 кв. ({upper_budget:g} км), %"),
        (axes[1, 0], upper_budget, "ring_vulnerable_share", 100.0, f"в   Уязвимая доля кольца (<{square_str} км), %"),
        (axes[1, 1], upper_budget, "ring_sep_median_m", 0.001, "г   Медиана расстояния до др. звена, км"),
    ]
    xticks = sorted({float(r["ring_separation_m"]) / 1000.0 for r in rows})
    for panel_idx, (ax, budget, col_key, scale, title) in enumerate(specs):
        for method in methods:
            sub = [
                r for r in rows
                if r["method"] == method and int(float(r["budget_km"])) == int(budget) and r.get(col_key)
            ]
            if not sub:
                continue
            xs = np.array([float(r["ring_separation_m"]) / 1000.0 for r in sub], dtype=float)
            ys = np.array([scale * float(r[col_key]) for r in sub], dtype=float)
            feasible = [int(r["feasible_networks"]) for r in sub]
            expected = [int(r["expected_networks"]) for r in sub]
            st = _METHOD_STYLES[method]
            ax.plot(
                xs, ys, label=labels[method] if panel_idx == 0 else None,
                color=st["color"], linestyle=st["ls"], marker=st["marker"],
                linewidth=st["lw"], markersize=5.0, zorder=st["zorder"],
            )
            for x_val, y_val, feas, exp in zip(xs, ys, feasible, expected):
                if feas < exp:
                    ax.scatter(
                        [x_val], [y_val], s=58, facecolors="white", edgecolors=st["color"],
                        linewidth=1.7, zorder=st["zorder"] + 2,
                    )
                    ax.annotate(
                        f"{feas}/{exp}", (x_val, y_val), xytext=(-8, -13),
                        textcoords="offset points", fontsize=7.5, color=st["color"], fontweight="bold",
                    )
        ax.axvline(square_km, color="#ad3349", linestyle=":", linewidth=1.1, alpha=0.85, zorder=1)
        if panel_idx == 3:
            ax.axhline(square_km, color="#ad3349", linestyle=":", linewidth=1.1, alpha=0.85, zorder=1)
        ax.set_xticks(xticks)
        ax.set_xticklabels([f"{x:g}".replace(".", ",") for x in xticks])
        ax.grid(True, linestyle=":", linewidth=0.6, alpha=0.55)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.set_title(title, loc="left", fontsize=9.8, fontweight="semibold", color="#19343a", pad=5)
    fig.supxlabel("Порог разнесения плеч кольца RING_SEPARATION_M, км", fontsize=9.2, color="#19343a", y=0.085)
    handles, legend_labels = axes[0, 0].get_legend_handles_labels()
    if handles:
        boundary_label = f"Сторона квадрата ({square_str} км)"
        handles.append(Line2D([], [], color="#ad3349", linestyle=":", lw=1.2, label=boundary_label))
        legend_labels.append(boundary_label)
        fig.legend(
            handles, legend_labels, loc="lower center", ncol=3, frameon=False,
            fontsize=8.5, columnspacing=1.2, bbox_to_anchor=(0.5, -0.02),
        )
    _save_figure(fig, output, "sensitivity_separation")


def _plot_networks_550(output: Path, archive, example, panel, lines, box, seed: int, upper_budget: int, square_side_m: float, green: str, blue: str) -> None:
    """Plot upper-budget networks highlighting ring legs and vulnerable ring segments."""
    specs = [
        ("physarum", f"physarum_{seed}_{upper_budget:g}", "а   По скелету", green),
        ("astar", f"astar__{upper_budget:g}", "б   По сети A*", blue),
        ("terrain", f"terrain__{upper_budget:g}", "в   Только по рельефу", blue),
        ("mst", f"mst__{upper_budget:g}", "г   По MST", blue),
    ]
    vuln_keys = [f"vulnerable_{m}_{upper_budget:g}" for m, _, _, _ in specs]
    ring_keys = [f"ring_{m}_{upper_budget:g}" for m, _, _, _ in specs]
    if not (all(k in archive for _, k, _, _ in specs) and all(k in example for k in vuln_keys + ring_keys)):
        return
    kmb_key = f"kmb__{upper_budget:g}"
    if kmb_key in archive and np.array_equal(archive[f"mst__{upper_budget:g}"], archive[kmb_key]):
        specs[3] = ("mst", f"mst__{upper_budget:g}", "г   По MST и KMB", blue)
    net_stats = {}
    for row in _read_csv_rows(output / "networks.csv"):
        if row.get("budget_km") and int(float(row["budget_km"])) == int(upper_budget) and row.get("ring_vulnerable_share"):
            row_seed = int(row["seed"]) if row["seed"] else None
            if row["method"] != "physarum" or row_seed == seed:
                net_stats[row["method"]] = (
                    100.0 * float(row["ring_vulnerable_share"]),
                    float(row["ring_vulnerable_km"]) if row.get("ring_vulnerable_km") else None,
                )
    square_str = _fmt_ru(square_side_m / 1000.0, 2)
    fig, axes = plt.subplots(2, 2, figsize=(7.35, 5.75))
    fig.subplots_adjust(left=0.012, right=0.99, top=0.95, bottom=0.09, wspace=0.10, hspace=0.20)
    for ax, (method, net_key, title, ring_color), ring_key, vuln_key in zip(axes.flat, specs, ring_keys, vuln_keys):
        if method in net_stats:
            share_pct, vuln_km = net_stats[method]
            share_s = _fmt_ru(share_pct, 1)
            suffix = f" · {_fmt_ru(vuln_km, 1)} км ({share_s}%)" if vuln_km is not None else f" · уязв. {share_s}%"
            title = title + suffix
        panel(ax, title, box, 25)
        lines(ax, archive[net_key], "#8d9da1", 0.85, zorder=3)
        lines(ax, example[ring_key], ring_color, 1.15, zorder=4)
        vuln_edges = example[vuln_key]
        if len(vuln_edges):
            lines(ax, vuln_edges, "#d62828", 2.2, zorder=6)
    handles = [
        Line2D([], [], color=green, lw=1.4, label="Кольцо тура (Physarum)"),
        Line2D([], [], color=blue, lw=1.4, label="Кольцо (контроли)"),
        Line2D([], [], color="#8d9da1", lw=1.1, label="Добавленные пути A*"),
        Line2D([], [], color="#d62828", lw=2.2, label=f"Уязвимые участки кольца (<{square_str} км)"),
    ]
    fig.legend(
        handles=handles, loc="lower center", ncol=2, frameon=False,
        fontsize=8.6, columnspacing=1.5, bbox_to_anchor=(0.5, 0.0),
    )
    _save_figure(fig, output, f"networks_{upper_budget:g}")


def plot_budget(experiment, output):
    protocol = json.loads((output/"protocol.json").read_text())
    budgets = [int(b) for b in protocol["budget_km"]]
    budget, seed = budgets[0], int(protocol["first_seed"])
    s, prepared = experiment.base, experiment.prepared
    square_side_m = float(protocol.get("square_side_m", protocol["square_side_cells"] * s.cell))
    _plot_availability_by_squares(output, budgets, square_side_m)
    _plot_sensitivity_separation(output, budgets, square_side_m)
    bounds = extent(prepared)
    ink, green, blue, red = "#19343a", "#09684e", "#24557e", "#ad3349"
    halo = [pe.withStroke(linewidth=2.3, foreground="white")]
    dem = prepared.arrays["dem_m"].copy()
    dem[~np.isfinite(dem)] = np.nanmedian(dem)
    shade = LightSource(azdeg=315, altdeg=40).hillshade(dem, vert_exag=2.6, dx=s.cell, dy=s.cell)
    lo, hi = np.percentile(shade, [2,98])
    relief = .87+.13*np.clip((shade-lo)/(hi-lo),0,1)
    stations = dict(zip([t["id"] for t in s.terminals], cells_xy(prepared, s.nodes)))
    offsets = {"B":(4,4),"M":(-10,-8),"V1":(-15,-9),"V2":(3,5),"C":(-9,5),"A":(4,-8)}
    def panel(ax, title, box, scale, labels=stations):
        ax.imshow(relief, extent=bounds, origin="upper", cmap="gray", vmin=0, vmax=1)
        ax.set(xlim=box[:2], ylim=box[2:], xticks=[], yticks=[], aspect="equal")
        for spine in ax.spines.values():
            spine.set(color="#a6b1ae",linewidth=.6)
        ax.set_title(title, loc="left", fontsize=10.5, color=ink, fontweight="semibold", pad=4)
        for name in labels:
            xy = stations[name]
            ax.scatter(*xy,s=21,marker="s" if name=="B" else "o",edgecolors=ink,
                       facecolors="white",linewidth=1,zorder=7)
            ax.annotate(name,xy,xytext=offsets.get(name,(3,3)),textcoords="offset points",
                        color=ink,fontsize=8,fontweight="bold",path_effects=halo,zorder=8)
        x, y = box[0]+.045*(box[1]-box[0]), box[2]+.054*(box[3]-box[2])
        ax.plot([x,x+scale],[y,y],color=ink,linewidth=1.5,path_effects=halo,zorder=9)
        ax.annotate(f"{scale} км",(x+scale/2,y),xytext=(0,3),textcoords="offset points",
                    fontsize=7,ha="center",color=ink,path_effects=halo,zorder=9)
    def lines(ax, edges, color, lw, zorder=3):
        ax.add_collection(LineCollection(cells_xy(prepared,edges),colors=color,linewidths=lw,zorder=zorder))
    def print_figure(fig,name):
        fig.savefig(output/(name+".png"),dpi=300,bbox_inches="tight",pad_inches=.04,facecolor="white")
        plt.close(fig)
    def box_around(points, ratio, margin):
        low, high = points.min(axis=0), points.max(axis=0)
        w = max(high[0]-low[0]+2*margin, (high[1]-low[1]+2*margin)*ratio)
        x,y = (low+high)/2
        return x-w/2,x+w/2,y-w/(2*ratio),y+w/(2*ratio)
    def trace(ax, field):
        mask = trace_mask(s,field,logarithmic=True)
        ax.imshow(np.ma.masked_where(~mask,np.log1p(field)),extent=bounds,origin="upper",
                  cmap=cmap,vmin=vmin,vmax=vmax,interpolation="nearest",zorder=2)
    cmap=LinearSegmentedColormap.from_list("trail",["#cce9d8","#67b493","#166c58"])
    with np.load(output/"example.npz") as example, np.load(output/"networks.npz") as archive:
        fields = [example[m+"_skeleton_trace"] for m in ("global","local")]
        intensities = np.concatenate([np.log1p(f[trace_mask(s,f,True)]) for f in fields])
        vmin,vmax = np.percentile(intensities,[0,99.5]) if intensities.size else (0,1)
        fig, axes = plt.subplots(1,2,figsize=(7.4,3.25))
        fig.subplots_adjust(wspace=.065,left=.01,right=.99)
        for ax,field,label in zip(axes,fields,("а   Старт по всей карте","б   Локальный старт и штраф")):
            panel(ax,label,bounds,40)
            trace(ax,field)
        print_figure(fig,"growth")

        keys = [f"physarum_{seed}_{budget:g}",f"astar__{budget:g}",f"mst__{budget:g}",f"kmb__{budget:g}"]
        if not all(key in archive for key in keys):
            return
        box = box_around(np.array(list(stations.values())),1.28,14)
        fig, axes=plt.subplots(2,2,figsize=(7.35,5.5))
        fig.subplots_adjust(left=.012,right=.99,top=.95,bottom=.015,wspace=.10,hspace=.19)
        same_trees=np.array_equal(archive[keys[2]],archive[keys[3]])
        names=("а   След и его осевые линии","б   Дороги по скелету","в   Дороги по сети A*",
               "г   Дороги по MST и KMB" if same_trees else "г   Дороги по MST")
        for i,(ax,name) in enumerate(zip(axes.flat,names)):
            panel(ax,name,box,25)
            if i==0:
                trace(ax,fields[1])
                lines(ax,example["local_skeleton"],"#4e7368",.42)
            else:
                lines(ax,archive[keys[i-1]],green if i==1 else blue,1.05)
        print_figure(fig,"networks")
        upper_budget = max(budgets)
        pair = [(f"physarum_{seed}_{upper_budget:g}", "а   По скелету", green),
                (f"terrain__{upper_budget:g}", "б   Только по рельефу", blue)]
        if all(key in archive for key, _, _ in pair):
            with (output/"area_centres.csv").open() as f:
                first = next(csv.DictReader(f))
            centres = np.array([[int(first[f"cell_{i}"]) for i in (1, 2, 3)]])
            side = protocol["square_side_cells"] * s.cell / 1000
            fig, axes = plt.subplots(1, 2, figsize=(7.35, 2.95))
            fig.subplots_adjust(left=.012, right=.99, top=.90, bottom=.015, wspace=.10)
            for ax, (key, title, color) in zip(axes, pair):
                edges = archive[key]
                network = Network(set(map(tuple, edges.tolist())), set(s.nodes))
                scenarios = geographic_scenarios(
                    RoadGraph(s, network), s.w, centres, (), (protocol["square_side_cells"] - 1) // 2)
                sample = next(distances for _, cuts, distances, *_ in scenarios if cuts == 3)
                panel(ax, f"{title} · {np.isfinite(sample).sum()} из {sample.size} пар", box, 25)
                lines(ax, edges, color, 1.05)
                for x, y in cells_xy(prepared, centres[0]):
                    ax.add_patch(Rectangle((x-side/2, y-side/2), side, side, zorder=5,
                                           edgecolor=red, facecolor="#d7626b50", linewidth=1.5))
            print_figure(fig, "shared_squares")
        _plot_networks_550(output, archive, example, panel, lines, box, seed, upper_budget, square_side_m, green, blue)
        if not protocol.get("example"):
            return
        before,after,closed=(example[k] for k in ("ca_before","ca_after","ca_closed"))
        box=box_around(cells_xy(prepared,np.concatenate((before,after,closed))),1.32,4)
        fig,axes=plt.subplots(1,2,figsize=(7.35,3.24))
        fig.subplots_adjust(left=.01,right=.99,bottom=.15,top=.92,wspace=.075)
        for ax,path,color,title in zip(axes,(before,after),(blue,green),("а   Исходный путь","б   Объезд")):
            panel(ax,title,box,5,("C","A"))
            lines(ax,archive[keys[0]],"#76898c",.85)
            ax.plot(*cells_xy(prepared,path).T,color=color,lw=2.3,zorder=5,path_effects=halo)
        axes[1].plot(*cells_xy(prepared,closed).T,color=red,lw=2,ls=(0,(2,1.6)),
                     zorder=6,path_effects=[pe.withStroke(linewidth=3,foreground="white")])
        handles=[Line2D([],[],color=c,ls=ls,lw=2.3,label=label) for c,ls,label in
                 [(blue,"-","До закрытия"),(green,"-","После закрытия"),(red,(0,(2,1.6)),"Закрытая дорога")]]
        fig.legend(handles=handles,loc="lower center",ncol=3,frameon=False,fontsize=9,
                   columnspacing=1.4,bbox_to_anchor=(.5,-.01))
        print_figure(fig,"detour")
