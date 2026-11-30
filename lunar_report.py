"""Tables, article figures and opt-in video derived from saved experiment results."""

from collections import defaultdict
from contextlib import contextmanager
import json
import math
import warnings
from statistics import mean, stdev
from tempfile import TemporaryDirectory
from pathlib import Path

import imageio.v2 as imageio
import matplotlib
matplotlib.use("Agg")
from matplotlib import colors, pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
import numpy as np
from pyproj import Transformer

from lunar_network import SlimeMoldSimulation, load_edges, simulate
from lunar_surface import MOON, write_csv, zone_geometries


STYLES = {"astar": ("#e4af37", "--", "^", "A*"),
          "mst": ("#3fc9ba", "-.", "s", "MST"),
          "kmb": ("#b89cfa", ":", "D", "KMB"),
          "physarum": ("#1674b7", "-", "o", "Physarum")}


def collect(experiment):
    folder = experiment.config.file("results")
    folder.mkdir(parents=True, exist_ok=True)
    runs, trips = [], []
    signatures = experiment.scenario_surfaces()
    for path in sorted(experiment.runs.glob("*/metrics.json")):
        record = experiment.load_metrics(path.parent)
        if record["config_sha256"] != experiment.sha256:
            continue
        inputs = json.loads((path.parent / "inputs.json").read_text(encoding="utf-8"))
        if inputs["key"]["sources_sha256"] != experiment.source_hash:
            continue
        if inputs["key"]["versions"] != experiment.versions:
            continue
        key = inputs["key"]
        scenario = record["scenario"]
        if scenario in signatures and signatures[scenario] != (key["surface"], key["preparation_key"]):
            continue
        for trip in json.loads((path.parent / "trips.json").read_text(encoding="utf-8")):
            fields = ("id", "scenario", "method", "seed", "decay_rate")
            trips.append(dict({key: record[key] for key in fields}, **trip))
        runs.append(record)
    if not runs:
        warnings.warn("Нет подходящих запусков. Проверьте конфигурацию, входные данные и версии библиотек. Существующие таблицы сохранены.")
        return [], []
    sort_key = lambda r: (r["scenario"], r["method"], r["decay_rate"] or 0, r["seed"] if r["seed"] is not None else -1)
    runs.sort(key=sort_key)
    trips.sort(key=lambda r: (*sort_key(r), r["target"]))
    write_csv(folder / "runs.csv", runs)
    write_csv(folder / "trips.csv", trips)
    groups = defaultdict(list)
    for r in runs:
        groups[r["scenario"], r["method"], r["decay_rate"]].append(r)
    summary = []
    for (scenario, method, decay), records in groups.items():
        count = len(records)
        row = {"scenario": scenario, "method": method, "decay_rate": decay, "n": count,
               "connected_share": sum(r["connected"] for r in records) / count,
               "converged_share": sum(r["status"] == "converged" for r in records) / count
               if method == "physarum" else "",
               "step_limit_count": sum(r["status"] == "step_limit" for r in records)}
        for name in ("TL_km", "C", "Q", "E", "FT"):
            values = [float(r[name]) for r in records]
            row[f"{name}_mean"] = mean(values)
            row[f"{name}_sd"] = stdev(values) if count > 1 else ""
        for name in ("weighted_path_C", "weighted_energy_kWh", "weighted_work_J_per_kg", "tour_C",
                     "delta_C", "edge_jaccard", "affected_edge_share", "affected_length_share",
                     "steps", "relocated_agents", "build_s", "extract_s", "evaluate_s", "total_s"):
            if not any(name in r for r in records):
                continue
            values = [float(r.get(name, math.nan)) for r in records]
            successes = [value for value in values if math.isfinite(value)]
            row[f"{name}_finite_n"] = len(successes)
            row[f"{name}_nonfinite_n"] = count - len(successes)
            row[f"{name}_finite_mean"] = mean(successes) if successes else ""
            row[f"{name}_finite_sd"] = stdev(successes) if len(successes) > 1 else ""
        summary.append(row)
    write_csv(folder / "summary.csv", summary)
    return runs, summary


def extent(prepared):
    bbox = prepared.bounds
    return tuple(v / 1000 for v in (bbox.left, bbox.right, bbox.bottom, bbox.top))


def cells_xy(prepared, nodes):
    r, c = np.divmod(np.asarray(nodes), prepared.shape[1])
    t = prepared.affine
    return np.stack(((t.c + t.a * (c + 0.5)) / 1000, (t.f + t.e * (r + 0.5)) / 1000), axis=-1)


def draw_edges(ax, prepared, edges, color, linestyle="-", linewidth=1.4):
    if len(edges):
        segments = cells_xy(prepared, np.asarray(sorted(edges)))
        ax.add_collection(LineCollection(segments, colors=color, linestyles=linestyle, linewidths=linewidth))


def decorate_map(ax, prepared, labels=True):
    left, right, bottom, top = extent(prepared)
    ax.set(xlim=(left, right), ylim=(bottom, top), xlabel="Восток, км", ylabel="Север, км", aspect="equal")
    x, y = left + (right - left) * 0.055, bottom + (top - bottom) * 0.06
    length = 20 if right - left >= 100 else 1
    ax.plot([x, x + length], [y, y], color="white", linewidth=4, solid_capstyle="butt")
    ax.plot([x, x + length], [y, y], color="#111", linewidth=1.5, solid_capstyle="butt")
    ax.text(x + length / 2, y + (top - bottom) * 0.02, f"{length} км", ha="center", fontsize=8,
            bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "none", "pad": 1.5})
    x = right - (right - left) * 0.07
    y = top - (top - bottom) * 0.14
    inv = Transformer.from_crs(prepared.crs, MOON, always_xy=True)
    fwd = Transformer.from_crs(MOON, prepared.crs, always_xy=True)
    lon, lat = inv.transform(x * 1000, y * 1000)
    x2, y2 = fwd.transform(lon, lat + 0.25)
    ax.annotate("С", xy=(x, y), xytext=(x2 / 1000, y2 / 1000), ha="center", va="center",
                color="#161616", fontsize=9, bbox={"facecolor": "white", "edgecolor": "none", "pad": 1},
                arrowprops={"arrowstyle": "<-", "color": "#161616", "linewidth": 1.8})
    if labels:
        nodes = [t["row"] * prepared.shape[1] + t["col"] for t in prepared.terminals]
        for (x, y), term in zip(cells_xy(prepared, nodes), prepared.terminals):
            ax.scatter(x, y, marker="s" if term["id"] == "B" else "o", s=20, c="white", edgecolor="#171717",
                       zorder=5)
            ax.annotate(term["id"], (x, y), xytext=(4, 4), textcoords="offset points", fontsize=8, zorder=6,
                        bbox={"facecolor": "white", "alpha": 0.8, "edgecolor": "none", "pad": 1})


def background(ax, prepared):
    ax.imshow(prepared.arrays["dem_m"], extent=extent(prepared), origin="upper", cmap="Greys",
              vmin=-2500, vmax=3000, interpolation="nearest")


def draw_zones(ax, zones, color, label=None):
    for geometry in zones:
        polygons = [geometry["coordinates"]] if geometry["type"] == "Polygon" else geometry["coordinates"]
        for exterior, *_ in polygons:
            vertices = np.asarray(exterior) / 1000
            ax.fill(vertices[:, 0], vertices[:, 1], facecolor=color, edgecolor=color,
                    linewidth=1.1, alpha=0.5, label=label)
            label = None


def save_figure(fig, directory, name):
    fig.savefig(directory / f"{name}.png", dpi=180, facecolor="white", bbox_inches="tight")
    fig.savefig(directory / f"{name}.pdf", facecolor="white", bbox_inches="tight")
    plt.close(fig)


def plot_resilience(summary, output):
    from lunar_resilience import METHOD_NAMES
    measures = (("reachable_share", "Доля доступных пар"), ("geometric_efficiency", "Эффективность по длине"),
                ("mean_reachable_km", "Средний путь доступных пар, км"))
    styles = {"astar": ("#ad5a13", "-", "s"), "mst": ("#555a60", "-", "x"), "kmb": ("#78669e", ":", "d"),
              "physarum_reserve": ("#00705e", "-", "o"), "physarum_primary": ("#3986a3", "--", "^"),
              "astar_reserve": ("#a16c37", "--", "+")}
    methods = list(dict.fromkeys(r["method"] for r in summary))
    names = dict(METHOD_NAMES)
    palette = plt.get_cmap("tab10")
    for i, method in enumerate(m for m in methods if m.startswith(("skeleton_", "growth_"))):
        stage = " роста" if method.startswith("growth_") else ""
        names[method] = f"Physarum · {method.split('_')[1]} шагов{stage}"
        styles[method] = (palette((2 + i) % 10), ("-", "--", ":")[i % 3], ("o", "^", "v")[i % 3])
    series = {m: {(r["damage"], r["requested_cuts"]): r for r in summary if r["method"] == m}
              for m in methods}
    tree_keys = [key for key in series["mst"] if key[0] != "shared_site"]
    same_trees = all(series["mst"][k][field] == series["kmb"][k][field] for k in tree_keys for field, _ in measures)
    scenarios = (("random_roads", "Число потерянных дорог"), ("random_cells", "Число закрытых ячеек"))
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.8), sharey="col")
    for panels, (scenario, xlabel) in zip(axes, scenarios):
        keys = [("intact", 0)] + sorted(k for k in series["astar"] if k[0] == scenario)
        counts = [k for _, k in keys]
        for ax, (field, ylabel) in zip(panels, measures):
            for method, rows in series.items():
                if method == "kmb" and same_trees:
                    continue
                color, line, marker = styles[method]
                ax.plot(counts, [rows[k][field] for k in keys], color=color, linestyle=line, marker=marker,
                        markersize=5, label="MST / KMB" if method == "mst" and same_trees else names[method])
            ax.set(xlabel=xlabel, ylabel=ylabel, xticks=counts)
            if field != "mean_reachable_km":
                ax.set_ylim(-0.03, 1.04)
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", alpha=0.25)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=5, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.94), w_pad=1.5)
    save_figure(fig, output, "resilience")


def report(experiment):
    runs, summary = collect(experiment)
    if not runs:
        raise ValueError("Для отчёта нет подходящих запусков.")
    config, prep = experiment.config, experiment.prepared
    output = config.file("results")
    artifacts = config.file("figures")
    artifacts.mkdir(parents=True, exist_ok=True)
    limit = prep.metadata["slope_limit_deg"]
    sw, rw, tw = config.settings["terrain"]["coefficients"]
    low, high = config.settings["terrain"]["slope_ramp_deg"]
    layers = [
        {"слой": "SLDEM2015", "параметр": "z, м", "преобразование": "1000 × DN",
         "источник": prep.metadata["sources"]["dem"]["image"]["url"]},
        {"слой": "SLDEM2015", "параметр": "уклон s, градусы",
         "преобразование": f"Максимум 4×4, предел {limit}°, коэффициент {sw}, переход {low}–{high}°"},
        {"слой": "SLDEM2015", "параметр": "TRI, м",
         "преобразование": f"Среднее абсолютных перепадов, P95={prep.metadata['tri_p95_m']:.3f} м, коэффициент {tw}"},
        {"слой": "Diviner V6.0", "параметр": "RA, доля", "преобразование": f"0,001 × DN, коэффициент {rw}",
         "источник": prep.metadata["sources"]["ra"]["image"]["url"]},
        {"слой": "Геологические полигоны", "параметр": "запрет", "преобразование": "Любое пересечение"},
    ]
    if any(r["scenario"].startswith("closure") for r in runs):
        layers.append({"слой": "Полигон закрытия", "параметр": "запрет сценария", "преобразование": "Любое пересечение"})
    for name, spec in config.settings.get("auxiliary", {}).items():
        if any(r["scenario"] == f"{name}_penalty" for r in runs):
            layers.append({"слой": name, "параметр": "добавка к стоимости", "источник": spec["url"],
                           "преобразование": f"{spec['coefficient']} × clip((x − {spec['interval'][0]}) / "
                                            f"({spec['interval'][1]} − {spec['interval'][0]}), 0, 1)"})
    if "local_dtm" in config.settings and (output / "dtm_check.csv").is_file():
        layers.append({"слой": "LROC NAC DTM", "параметр": "локальная проверка уклона",
                       "преобразование": "Центральные разности на сетке 2 м",
                       "источник": config.settings["local_dtm"].get("url", "")})
    write_csv(output / "table_I_layers.csv", layers)
    write_csv(output / "table_II_methods.csv", summary)
    fig, ax = plt.subplots(figsize=(8, 7), layout="constrained")
    background(ax, prep)
    geology = zone_geometries(config.file("zones"), prep.crs, "geology")
    draw_zones(ax, geology, "#c06131", "Геологический запрет")
    closed = zone_geometries(config.file("zones"), prep.crs, "closure")
    draw_zones(ax, closed, "#a52391", "Закрываемый участок")
    if closed:
        center = np.mean(np.asarray(closed[0]["coordinates"][0]), axis=0) / 1000
        ax.scatter(*center, marker="x", s=48, c="#a52391")
    decorate_map(ax, prep)
    ax.set_title("Район моделирования и научные станции")
    if geology or closed:
        ax.legend(loc="lower right", fontsize=8)
    save_figure(fig, artifacts, "01_map")

    fig, ax = plt.subplots(figsize=(11, 3.4))
    ax.axis("off")
    for i, (title, detail) in enumerate((
        ("PDS3", "SLDEM2015\nDiviner RA"),
        ("240 м", "Уклон, TRI, RA\nМаска и стоимость"),
        ("Граф", "Physarum, A*\nMST, KMB"),
        ("Оценка", "Пары, выезды\nОтказ ребра"),
    )):
        x = (i + 0.5) / 4
        ax.text(x, 0.63, title, ha="center", va="center", fontsize=14, fontweight="bold", transform=ax.transAxes)
        ax.text(x, 0.34, detail, ha="center", va="center", transform=ax.transAxes)
        if i < 3:
            ax.annotate("", ((i + 1.12) / 4, 0.5), ((i + 0.9) / 4, 0.5), xycoords="axes fraction",
                        arrowprops={"arrowstyle": "->", "color": "#666"})
    save_figure(fig, artifacts, "02_pipeline")

    pilot = next((r for r in runs if r["scenario"] == "pilot"), None)
    if pilot:
        steps = sorted((experiment.runs / pilot["id"]).glob("growth_*.npz"))
        if steps:
            refs = {r["method"]: load_edges(experiment.runs / r["id"]) for r in runs
                    if r["scenario"] == "base" and r["method"] in ("astar", "mst", "kmb")}
            fig, axs = plt.subplots(1, len(steps), figsize=(5.5 * len(steps), 5), squeeze=False, layout="constrained")
            for path, ax in zip(steps, axs.flat):
                with np.load(path, allow_pickle=False) as frame:
                    trace = frame["trace"]
                    step = frame["step"].item()
                background(ax, prep)
                trace_map = np.ma.masked_less_equal(np.log1p(trace), 0)
                ax.imshow(trace_map, extent=extent(prep), origin="upper", cmap="Blues", alpha=0.8,
                          vmin=0, vmax=max(1, float(np.percentile(np.log1p(trace), 99.5))))
                for method, edges in refs.items():
                    color, line, _, _ = STYLES[method]
                    draw_edges(ax, prep, edges, color, line, linewidth=1)
                decorate_map(ax, prep)
                ax.set_title(f"Шаг {step}")
            handles = [Line2D([], [], color=STYLES[m][0], linestyle=STYLES[m][1], label=STYLES[m][3]) for m in refs]
            if handles:
                axs.flat[-1].legend(handles=handles, loc="lower right", fontsize=8)
            save_figure(fig, artifacts, "03_growth")

    base = [r for r in runs if r["scenario"] == "base"]
    if base:
        fig, ax = plt.subplots(figsize=(8.2, 5.4), layout="constrained")
        rates = sorted({r["decay_rate"] for r in base if r["method"] == "physarum"})
        palette = plt.get_cmap("tab10")
        for index, rate in enumerate(rates):
            same = [r for r in base if r["decay_rate"] == rate]
            for connected in (True, False):
                group = [r for r in same if r["connected"] == connected]
                if group:
                    ax.scatter([r["C"] for r in group], [r["FT"] for r in group], c=[palette(index)],
                               marker="o" if connected else "x", alpha=0.65, s=29,
                               label=f"Physarum δ={rate:g}" + ("" if connected else " · разрыв"))
        for method in ("astar", "mst", "kmb"):
            matches = [r for r in base if r["method"] == method]
            if matches:
                color, _, marker, label = STYLES[method]
                ax.scatter([r["C"] for r in matches], [r["FT"] for r in matches],
                           marker=marker, label=label, s=90 if method == "kmb" else 55,
                           facecolors="none" if method == "kmb" else color, edgecolors=color,
                           linewidth=1.6, zorder=5)
        ax.set(xlabel="C, взвешенные метры", ylabel="FT, доля длины", ylim=(-0.035, 1.035))
        ax.grid(alpha=0.26)
        ax.legend(fontsize=8, loc="best")
        save_figure(fig, artifacts, "04_cost_ft")

    continuations = [r for r in runs if r["scenario"] == "closure_continue"]
    rebuild = next((r for r in continuations if r["affected_edge_share"] > 0), None)
    if rebuild is None and continuations:
        rebuild = continuations[0]
    if rebuild is None:
        rebuild = next((r for r in runs if r["scenario"] == "closure" and r["method"] == "mst"), None)
    if rebuild:
        before = load_edges(experiment.runs / rebuild["comparison_id"])
        after = load_edges(experiment.runs / rebuild["id"])
        fig, ax = plt.subplots(figsize=(8, 7), layout="constrained")
        background(ax, prep)
        draw_zones(ax, geology, "#b5836d")
        draw_zones(ax, closed, "#a52391")
        if closed:
            center = np.mean(np.asarray(closed[0]["coordinates"][0]), axis=0) / 1000
            ax.scatter(*center, marker="x", s=48, c="#a52391")
        styles = ((before & after, "#595959", "-", "Сохранённые"),
                  (before - after, "#df6942", "--", "Удалённые"),
                  (after - before, "#2189ba", "-.", "Новые"))
        for edges, color, line, _ in styles:
            draw_edges(ax, prep, edges, color, line)
        decorate_map(ax, prep)
        label = STYLES[rebuild["method"]][3]
        seed = rebuild["seed"]
        ax.set_title(f"Сеть после закрытия участка · {label}" + (f" · seed={seed}" if seed is not None else ""))
        ax.legend(handles=[Line2D([], [], color=color, linestyle=line, label=label)
                           for _, color, line, label in styles], loc="lower right", fontsize=8)
        save_figure(fig, artifacts, "05_rebuild")


@contextmanager
def video_frames(path, surface, beginning):
    prep = surface.prepared
    suffix = f"_from_{beginning:04}" if beginning else ""
    out = path / f"trace{suffix}.mp4"
    fig, ax = plt.subplots(figsize=(8, 6), dpi=100)
    background(ax, prep)
    image = ax.imshow(np.zeros(prep.shape), extent=extent(prep), origin="upper", cmap="Blues",
                      norm=colors.Normalize(0, 8), alpha=0.85)
    decorate_map(ax, prep)
    title = ax.set_title("")
    try:
        with imageio.get_writer(out, fps=12, codec="libx264", macro_block_size=8) as writer:
            def frame(trace, step):
                image.set_data(np.ma.masked_less_equal(np.log1p(trace), 0))
                title.set_text(f"Physarum · шаг {step}")
                fig.canvas.draw()
                writer.append_data(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
            yield frame
    finally:
        plt.close(fig)


def video_for_saved_run(experiment, surface, path, seed, decay):
    model = SlimeMoldSimulation(surface, experiment.config.settings["agents"], np.random.default_rng(seed),
                                decay, food_cache=experiment.food_cache)
    with TemporaryDirectory() as folder, video_frames(path, surface, 0) as frame:
        simulate(model, Path(folder) / "state.npz", frame=frame)
