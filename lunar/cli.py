"""CLI for the Aristarchus plateau rover network experiment."""

import argparse
from contextlib import nullcontext
import importlib.metadata
import itertools
import json
import math
from pathlib import Path
import sys
from time import perf_counter

import fiona
import numpy as np
import rasterio
from rasterio.warp import Resampling, transform_geom

from .network import (Network, SlimeMoldSimulation, Surface, baseline_edges,
                           evaluate, jaccard, load_edges, reference_paths, save_npz, simulate)
from .surface import (CLOSURE, COVERAGE, Config, Prepared, config_digest, digest,
                           make_mask, prepare, prepared_dir, terminal_issues, warp, windows_array,
                           write_csv, write_json, write_raster, zone_geometries)


METHODS = ("astar", "mst", "kmb")
RUN_SCHEMA = 1
LIBRARIES = ("numpy", "scipy", "scikit-image", "numba", "rasterio", "pyproj",
             "fiona", "PyYAML", "matplotlib", "imageio", "imageio-ffmpeg")


def library_versions():
    versions = {name: importlib.metadata.version(name) for name in LIBRARIES}
    versions["python"] = sys.version.split()[0]
    versions["gdal"] = rasterio.__gdal_version__
    return versions


def coordinates(prepared, node):
    row, col = divmod(node, prepared.shape[1])
    return prepared.affine * (col + 0.5, row + 0.5)


def write_network(path, surface, network, trips):
    """Persist the individual physical edges and original terminal positions."""
    temp = path.with_name(f".{path.name}.tmp.gpkg")
    temp.unlink(missing_ok=True)
    crs = surface.prepared.crs.to_wkt()
    edge_schema = {"geometry": "LineString", "properties": {
        "u": "int", "v": "int", "length_m": "float", "cost": "float", "connector": "int"}}
    with fiona.open(temp, "w", driver="GPKG", layer="edges", crs_wkt=crs, schema=edge_schema) as output:
        output.writerecords({
            "geometry": {"type": "LineString", "coordinates": [coordinates(surface.prepared, n) for n in (u, v)]},
            "properties": {"u": u, "v": v, "length_m": surface.length(u, v), "cost": surface.edge_cost(u, v),
                           "connector": int((u, v) in (network.connectors or set()))},
        } for u, v in sorted(network.edges))
    terminal_schema = {"geometry": "Point", "properties": {
        "target": "str", "role": "str", "row": "int", "col": "int", "lon_e_deg": "float",
        "lat_n_deg": "float", "offset_m": "float", "weight": "float", "attached": "int", "base_access": "int"}}
    reached = {t["target"]: t["reached"] for t in trips}
    with fiona.open(temp, "w", driver="GPKG", layer="terminals", crs_wkt=crs, schema=terminal_schema) as output:
        for node, t in zip(surface.nodes, surface.terminals):
            props = {key: t[key] for key in ("role", "row", "col", "lon_e_deg", "lat_n_deg", "offset_m", "weight")}
            props.update(target=t["id"], attached=int(node in network.attached),
                         base_access=int(reached.get(t["id"], node in network.attached)))
            output.write({"geometry": {"type": "Point", "coordinates": coordinates(surface.prepared, node)},
                          "properties": props})
    temp.replace(path)


def json_value(value):
    if isinstance(value, dict):
        return {key: json_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [json_value(item) for item in value]
    if isinstance(value, (np.integer, np.bool_)):
        return value.item()
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else str(float(value))
    return value


def closure_surface(config, base):
    geometries = zone_geometries(config.file("zones"), base.prepared.crs, "closure")
    if len(geometries) != 1:
        raise ValueError(f"{config.file('zones')}: нужен один полигон closure; запустите experiment для выбора в пилоте")
    raster = make_mask(geometries, base.shape, base.prepared.affine)
    blocked = base.blocked.copy()
    blocked[raster] |= CLOSURE
    issues = terminal_issues(blocked, base.terminals)
    if issues:
        raise ValueError(f"{config.file('zones')}: закрытие изолирует терминалы: {issues}")
    return Surface(base.prepared, blocked=blocked)


def select_closure(base, edges, half_side):
    centers = np.array([coordinates(base.prepared, u) for u in base.nodes])
    def midpoint(pair):
        return np.mean([coordinates(base.prepared, u) for u in pair], axis=0)

    for pair in sorted(edges, key=lambda e: (-np.min(np.linalg.norm(centers - midpoint(e), axis=1)), e)):
        x, y = midpoint(pair)
        corners = [(x - half_side, y - half_side), (x + half_side, y - half_side),
                   (x + half_side, y + half_side), (x - half_side, y + half_side)]
        polygon = {"type": "Polygon", "coordinates": [[*corners, corners[0]]]}
        mask = make_mask([polygon], base.shape, base.prepared.affine)
        blocked = base.blocked.copy()
        blocked[mask] |= CLOSURE
        if not terminal_issues(blocked, base.terminals):
            return pair, polygon, blocked, int(mask.sum())
    return None


def choose_closure(config, base, pilot_dir, mst_dir):
    path = config.file("zones")
    geometries = zone_geometries(path, base.prepared.crs, "closure")
    output_dir = config.file("prepared")
    if geometries:
        closed = closure_surface(config, base)
        metadata_path = output_dir / "closure.json"
        if not metadata_path.is_file():
            with fiona.open(path, layer="closure") as layer:
                properties = dict(next(iter(layer)).properties)
            write_json(metadata_path, {"geometry": geometries[0], **properties,
                                      "grid_cells_touched": int(np.count_nonzero(closed.blocked & CLOSURE))})
        write_raster(output_dir / "closure_blocked.tif", closed.blocked, base.prepared.affine, base.prepared.crs)
        return
    pilot_edges, mst_edges = load_edges(pilot_dir), load_edges(mst_dir)
    step = config.settings["experiment"]["closure_half_side_m"]
    settings = config.settings["experiment"]
    seed = settings["pilot_seed"]
    rule = settings.get("closure_rule", "pilot_first")
    if rule == "pilot_mst_overlap":
        sources = [(f"Physarum seed={seed} ∩ MST", pilot_edges & mst_edges)]
    elif rule == "pilot_first":
        sources = [(f"Physarum seed={seed}", pilot_edges), ("terminal MST", mst_edges)]
    else:
        raise ValueError(f"Неизвестное правило выбора закрытия: {rule}")
    for source, edges in sources:
        selected = select_closure(base, edges, step)
        if selected is None:
            continue
        pair, geometry, blocked, touched = selected
        metadata = {"pilot_run": pilot_dir.name, "source": source, "source_edge": list(pair),
                    "half_side_m": step, "grid_cells_touched": touched, "geometry": geometry}
        write_json(output_dir / "closure.json", metadata)
        write_raster(output_dir / "closure_blocked.tif", blocked, base.prepared.affine, base.prepared.crs)
        with fiona.open(path, "a", layer="closure") as output:
            projected = transform_geom(base.prepared.crs, output.crs_wkt, geometry)
            output.write({"geometry": projected, "properties": {
                "name": "pilot_closure", "source": source,
                "rationale": "Пересекает ребро пилотной сети. Все терминалы связаны на поверхности.",
                "date": config.settings["experiment"]["design_date"], "scale": f"{base.cell:g} m/cell"}})
        print(f"Полигон закрытия зафиксирован в {path} ({source})", flush=True)
        return
    raise ValueError("Пилот не дал участка, который можно закрыть при доступности всех терминалов")


def auxiliary_surfaces(config, base, spec):
    path = config.root / spec["path"]
    with rasterio.open(path) as ds:
        vals, source_affine, source_crs = windows_array(ds, base.prepared.bounds, base.prepared.crs)
    vals = (vals * spec["scale"] + spec["offset"]).astype(np.float32)
    aligned = warp(vals, source_affine, source_crs, base.prepared.affine, base.prepared.crs,
                   base.shape, Resampling.average)
    coverage = warp(np.isfinite(vals).astype(np.float32), source_affine, source_crs,
                    base.prepared.affine, base.prepared.crs, base.shape, Resampling.average, fill=-1)
    blocked = base.blocked.copy()
    blocked[(coverage < 1 - 1e-6) | ~np.isfinite(aligned)] |= COVERAGE
    low, high = spec["interval"]
    if high <= low or spec["coefficient"] < 0:
        raise ValueError(f"{path}: неверный интервал или коэффициент дополнительного штрафа")
    penalty = spec["coefficient"] * np.clip((aligned - low) / (high - low), 0, 1)
    new_cost = base.cost.copy()
    np.add(new_cost, penalty, out=new_cost, where=blocked == 0)
    return Surface(base.prepared, blocked=blocked), Surface(base.prepared, blocked=blocked, cost=new_cost)


class Experiment:
    def __init__(self, config):
        self.config = config
        self.prepared = Prepared(config)
        self.base = Surface(self.prepared)
        self.versions = library_versions()
        self.food_cache = {}
        self.runs = config.file("runs")
        self.cache = config.file("prepared") / "path_cache"
        self.sha256 = config.sha256
        self.source_hash = config_digest({key: [src["image"]["sha256"], src["label"]["sha256"]]
                                          for key, src in self.prepared.metadata["sources"].items()})

    def run(self, surface, scenario, method, seed=None, decay=None, comparison=None,
            continuation=False, video=False, growth=None, mst=None, extra=None):
        config = self.config
        params = config.settings["agents"]
        if method == "physarum" and decay is None:
            decay = params["decay_rate"]
        key = {"schema": RUN_SCHEMA, "config_sha256": self.sha256, "sources_sha256": self.source_hash,
               "surface": surface.signature(), "preparation_key": surface.prepared.metadata["preparation_key"],
               "scenario": scenario, "method": method, "seed": seed, "decay_rate": decay,
               "comparison_run": comparison.name if comparison else None,
               "continuation": continuation, "versions": self.versions, "auxiliary": extra}
        run_id = config_digest(key)[:20]
        path = self.runs / run_id
        result = path / "metrics.json"
        if result.is_file():
            return path
        path.mkdir(parents=True, exist_ok=True)
        (path / "config.yml").write_bytes(config.path.read_bytes())
        write_json(path / "inputs.json", {"key": key, "prepared": surface.prepared.metadata,
                   "terminal_issues": surface.issues})
        cache_init = perf_counter()
        routes, reference = reference_paths(surface, self.cache)
        reference_s = perf_counter() - cache_init
        checkpoint = path / "state.npz"
        steps = relocated = 0
        init_s = 0.0
        if method == "physarum":
            init_start = perf_counter()
            checkpoint_exists = checkpoint.exists()
            initial = checkpoint if checkpoint_exists else comparison / "state.npz" if continuation else None
            rng = np.random.default_rng(seed)
            model = SlimeMoldSimulation(surface, params, rng, decay, initial,
                                        closure=continuation and not checkpoint_exists, food_cache=self.food_cache)
            init_s = perf_counter() - init_start
            if not model.component.any():
                network, status, times = Network(set(), set()), "surface_unreachable", {"build_s": 0, "extract_s": 0}
            else:
                if video:
                    from .report import video_frames
                    frames = video_frames(path, surface, model.step_count)
                else:
                    frames = nullcontext(None)
                with frames as frame:
                    network, status, times = simulate(model, checkpoint, frame, growth)
            steps, relocated = model.step_count, model.relocated
        else:
            start = perf_counter()
            edges = baseline_edges(method, surface, routes, reference)
            network = Network(edges, {n for n in surface.nodes if surface.allowed.flat[n]})
            times = {"build_s": perf_counter() - start, "extract_s": 0.0}
            status = "surface_unreachable" if surface.issues else "complete"
        start = perf_counter()
        metrics, trips = evaluate(surface, network, reference, config.settings["rover"])
        if mst is None and method != "mst":
            m = baseline_edges("mst", surface, routes, reference)
            ref_metrics, _ = evaluate(surface, Network(m, {n for n in surface.nodes if surface.allowed.flat[n]}),
                                      reference, config.settings["rover"])
        else:
            ref_metrics = self.load_metrics(mst) if mst is not None else metrics
        for field in ("C", "TL_km", "E"):
            denominator = float(ref_metrics[field])
            metrics[f"{field}_over_MST"] = metrics[field] / denominator if denominator else math.nan
        if comparison:
            before = self.load_metrics(comparison)
            before_edges = load_edges(comparison)
            lengths = {e: surface.length(*e) for e in sorted(before_edges)}
            total = sum(lengths.values())
            metrics.update(delta_C=metrics["C"] - float(before["C"]), edge_jaccard=jaccard(before_edges, network.edges),
                           affected_edge_share=sum(not surface.valid(*e) for e in before_edges) / len(before_edges)
                           if before_edges else 0,
                           affected_length_share=sum(l for e, l in lengths.items() if not surface.valid(*e)) / total
                           if total else 0)
        metrics.update(times, id=run_id, config_sha256=self.sha256, scenario=scenario, method=method,
                       seed=seed, decay_rate=decay, status=status, steps=steps, relocated_agents=relocated,
                       init_s=init_s, reference_s=reference_s, evaluate_s=perf_counter() - start,
                       total_s=init_s + reference_s + sum(times.values()) + perf_counter() - start,
                       surface_issues=surface.issues, comparison_id=comparison.name if comparison else None)
        write_network(path / "network.gpkg", surface, network, trips)
        save_npz(path / "edges.npz", edges=np.array(sorted(network.edges), dtype=np.int32).reshape(-1, 2))
        if network.skeleton is not None:
            write_raster(path / "skeleton.tif", network.skeleton.astype(np.uint8),
                         surface.prepared.affine, surface.prepared.crs)
        write_json(path / "trips.json", json_value(trips))
        write_json(result, json_value(metrics))
        print(f"{run_id} {scenario:22s} {method:8s} seed={seed} {status}, "
              f"шаги={steps} Q={metrics['Q']:.3f} C={metrics['C']:.0f} [{metrics['total_s']:.1f} с]", flush=True)
        return path

    @staticmethod
    def load_metrics(path):
        return json.loads((path / "metrics.json").read_text(encoding="utf-8"))

    def baselines(self, surface, scenario="base", previous=None, extra=None):
        runs = {}
        for method in ("mst", "astar", "kmb"):
            runs[method] = self.run(surface, scenario, method, comparison=previous.get(method) if previous else None,
                                    mst=runs.get("mst"), extra=extra)
        return runs

    def pilot(self):
        settings = self.config.settings["experiment"]
        baseline = self.baselines(self.base)
        run = self.run(self.base, "pilot", "physarum", seed=settings["pilot_seed"],
                       growth=set(settings["growth_steps"]), mst=baseline["mst"])
        choose_closure(self.config, self.base, run, baseline["mst"])
        return run

    def all(self, pilot_only=False):
        config = self.config
        p = config.settings["experiment"]
        decay = config.settings["agents"]["decay_rate"]
        if decay not in p["decay_rates"]:
            raise ValueError("Основное значение decay_rate должно входить в experiment.decay_rates")
        self.pilot()
        if pilot_only:
            return
        baseline = self.baselines(self.base)
        closed = closure_surface(config, self.base)
        closed_baselines = self.baselines(closed, "closure", baseline)
        seeds = range(p["seed_count"])
        base_runs = {}
        for rate, seed in itertools.product(p["decay_rates"], seeds):
            path = self.run(self.base, "base", "physarum", seed=seed, decay=rate, mst=baseline["mst"])
            if rate == decay:
                base_runs[seed] = path
        equal = Surface(self.prepared, equal_weights=True)
        slope = p["sensitivity_slope_deg"]
        prepare(config, slope_limit=slope, allow_unreachable=True, reuse=self.prepared)
        strict = Surface(Prepared(config, slope_limit=slope))
        strict_baselines = self.baselines(strict, f"slope_{slope:g}", baseline)
        for seed, before in base_runs.items():
            for continuation, name in ((True, "closure_continue"), (False, "closure_restart")):
                self.run(closed, name, "physarum", seed, comparison=before, continuation=continuation,
                         mst=closed_baselines["mst"])
            self.run(equal, "equal_weights", "physarum", seed, comparison=before, mst=baseline["mst"])
            self.run(strict, f"slope_{slope:g}", "physarum", seed, comparison=before, mst=strict_baselines["mst"])
        for kind, spec in config.settings.get("auxiliary", {}).items():
            if kind not in ("cpr", "h"):
                raise ValueError(f"Неизвестный дополнительный слой: {kind}")
            control, penalty = auxiliary_surfaces(config, self.base, spec)
            path = config.root / spec["path"]
            extra = dict(spec, sha256=digest(path))
            control_refs = self.baselines(control, f"{kind}_coverage", extra=extra)
            penalty_refs = self.baselines(penalty, f"{kind}_penalty", control_refs, extra=extra)
            for seed in seeds:
                before = self.run(control, f"{kind}_coverage", "physarum", seed, mst=control_refs["mst"], extra=extra)
                self.run(penalty, f"{kind}_penalty", "physarum", seed, comparison=before,
                         mst=penalty_refs["mst"], extra=extra)

    def scenario_surfaces(self):
        base_key = (self.base.signature(), self.prepared.metadata["preparation_key"])
        signatures = {name: base_key for name in ("base", "pilot", "equal_weights")}
        closure_key = None
        if len(zone_geometries(self.config.file("zones"), self.prepared.crs, "closure")) == 1:
            closed = closure_surface(self.config, self.base)
            closure_key = (closed.signature(), base_key[1])
        for name in ("closure", "closure_restart", "closure_continue"):
            signatures[name] = closure_key
        limit = self.config.settings["experiment"]["sensitivity_slope_deg"]
        metadata = prepared_dir(self.config, limit) / "provenance.json"
        strict_key = None
        if metadata.is_file():
            key = json.loads(metadata.read_text(encoding="utf-8"))["preparation_key"]
            if key == self.config.prep_key(limit):
                strict = Prepared(self.config, slope_limit=limit)
                strict_key = (Surface(strict).signature(), key)
        signatures[f"slope_{limit:g}"] = strict_key
        return signatures

    def local_dtm_check(self):
        spec = self.config.settings.get("local_dtm")
        if not spec:
            return
        from .surface import terrain_derivatives
        path = self.config.root / spec["path"]
        rows = []
        for terminal in self.prepared.terminals:
            lon, lat = terminal["lon_e_deg"], terminal["lat_n_deg"]
            if not (310.96 <= lon <= 311.12 and 24.34 <= lat <= 25.29):
                continue
            with rasterio.open(path) as source:
                x, y = coordinates(self.prepared, self.base.node(terminal["row"], terminal["col"]))
                half = self.base.cell / 2
                bounds = (x - half - 2, y - half - 2, x + half + 2, y + half + 2)
                raw, transform, crs = windows_array(source, bounds, self.prepared.crs)
                affine = rasterio.transform.from_origin(bounds[0], bounds[3], 2, 2)
                side = round(self.base.cell / 2) + 2
                z = warp(raw * spec["scale_to_m"], transform, crs, affine, self.prepared.crs,
                         (side, side), Resampling.bilinear)
            _, slopes, _ = terrain_derivatives(z, 2)
            finite = slopes[np.isfinite(slopes)]
            rows.append({"target": terminal["id"], "dtm_file": str(path), "dtm_sha256": digest(path),
                         "dtm_url": spec.get("url", ""), "coverage": finite.size / slopes.size,
                         "dtm_max_slope_deg": float(finite.max()) if finite.size else math.nan,
                         "dtm_p95_slope_deg": float(np.percentile(finite, 95)) if finite.size else math.nan,
                         "dtm_share_slope_gt_25": float(np.mean(finite > 25)) if finite.size else math.nan,
                         "model_max_slope_deg": self.prepared.arrays["slope_deg"][terminal["row"], terminal["col"]]})
        output = self.config.file("results")
        output.mkdir(parents=True, exist_ok=True)
        write_csv(output / "dtm_check.csv", rows)


def cli(argv=None):
    parser = argparse.ArgumentParser(description="Сети маршрутов ровера для плато Аристарха")
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("prepare", "baselines", "simulate", "experiment", "report", "resilience", "budget", "paper"):
        sub = commands.add_parser(command)
        sub.add_argument("--config", type=Path, required=(command != "paper"), default=Path("config.yml") if command == "paper" else None)
        if command in ("baselines", "simulate"):
            sub.add_argument("--scenario", choices=("base", "closure"), default="base")
        if command == "simulate":
            sub.add_argument("--seed", type=int, required=True)
            sub.add_argument("--decay-rate", type=float)
            sub.add_argument("--video", action="store_true")
        if command == "experiment":
            sub.add_argument("--pilot-only", action="store_true")
        if command == "budget":
            sub.add_argument("--budgets-km", type=float, nargs="+", default=None)
            sub.add_argument("--area-seed", type=int, default=73103)
            sub.add_argument("--guide-mode", choices=("static", "exclusive"), default=None)
            sub.add_argument("--ring-separation-m", type=float, default=None)
            sub.add_argument("--sensitivity", action="store_true",
                             help="дополнительно рассчитать sensitivity_separation.csv")
        if command == "paper":
            sub.add_argument("--smoke", action="store_true")
            sub.add_argument("--stages", type=str, default=None)
            sub.add_argument("--skip-optional", action="store_true")
            sub.add_argument("--workers", type=int, default=None)
            sub.add_argument("--fresh", action="store_true")
            sub.add_argument("--pack", action="store_true")
            sub.add_argument("--check-only", action="store_true")
        if command == "resilience":
            sub.add_argument("--skeleton-steps", type=int, nargs="+", metavar="STEP",
                             help="проверить скелет на этих шагах и обычный A* без резервирования")
            sub.add_argument("--extended-growth", action="store_true",
                             help="также продлить фазу исследования до последнего шага скелета")
            sub.add_argument("--cuts", type=int, nargs="+", default=[1, 2, 3],
                             help="числа потерянных дорог или закрытых ячеек в двух сценариях отказа")
        if command in ("budget", "resilience"):
            sub.add_argument("--first-seed", type=int, default=10100 if command == "budget" else 60,
                             help="первый seed проверочной серии")
            sub.add_argument("--seeds", type=int, help="число сетей Physarum (по умолчанию experiment.seed_count)")
            sub.add_argument("--trials", type=int, default=512, help="испытаний на сеть и уровень отказов")
            sub.add_argument("--failure-seed", type=int, default=2711, help="seed выбора повреждений")
            sub.add_argument("--output", type=Path, help="каталог таблиц и рисунка")
    args = parser.parse_args(argv)
    if args.command == "paper":
        from scripts.paper_v3.pipeline import run_pipeline, pack_results
        from scripts.paper_v3.protocol import verify_seed_disjointness
        verify_seed_disjointness(smoke=args.smoke)
        repo_root = Path(__file__).resolve().parents[1]
        results_dir = repo_root / ("results/budget_v3_smoke" if args.smoke else "results/budget_v3")
        paper_dir = repo_root / ("paper_smoke" if args.smoke else "paper")
        if args.pack and args.stages is None and not args.check_only and not args.fresh:
            zip_path = pack_results(repo_root, results_dir, paper_dir, smoke=args.smoke)
            print(f"Packed: {zip_path}", flush=True)
            return 0
        stages = [s.strip() for s in args.stages.split(",") if s.strip()] if args.stages else None
        rc = run_pipeline(args.config, smoke=args.smoke, stages=stages, skip_optional=args.skip_optional,
                          workers=args.workers, fresh=args.fresh, check_only=args.check_only)
        if rc == 0 and args.pack:
            zip_path = pack_results(repo_root, results_dir, paper_dir, smoke=args.smoke)
            print(f"Packed: {zip_path}", flush=True)
        return rc
    try:
        config = Config(args.config)
        if args.command == "prepare":
            prepare(config)
            return 0
        experiment = Experiment(config)
        if args.command == "budget":
            from .budget_experiment import run, run_sensitivity
            from .budget_figures import plot_budget
            count = args.seeds if args.seeds is not None else config.settings["experiment"]["seed_count"]
            budget_cfg = config.settings.get("budget") or {}
            default_subdir = budget_cfg.get("output_subdir", "skeleton/budget")
            output = args.output or config.file("results") / default_subdir
            res = run(experiment, output, args.budgets_km, args.first_seed, count, args.trials,
                      args.failure_seed, args.area_seed, guide_mode=args.guide_mode,
                      ring_separation_m=args.ring_separation_m)
            if args.sensitivity:
                run_sensitivity(experiment, output, args.budgets_km, args.first_seed, count, args.trials,
                                args.failure_seed, args.area_seed, guide_mode=args.guide_mode,
                                cached_skeletons=res["skeletons"], base_result=res)
            plot_budget(experiment, output)
            return 0
        if args.command == "resilience":
            from .resilience import compare
            from .report import plot_resilience
            directory = "skeleton" if args.skeleton_steps is not None else "resilience"
            output = args.output or config.file("results") / directory
            count = args.seeds if args.seeds is not None else config.settings["experiment"]["seed_count"]
            summary = compare(experiment, output, args.first_seed, count, args.trials, args.cuts,
                              args.failure_seed, args.skeleton_steps, args.extended_growth)
            plot_resilience(summary, output)
            print(f"Сравнение сетей: {output / 'comparison.csv'}", flush=True)
            return 0
        from .report import collect, report, video_for_saved_run
        if args.command == "report":
            report(experiment)
            return 0
        if args.command == "experiment":
            experiment.local_dtm_check()
            try:
                experiment.all(args.pilot_only)
            finally:
                collect(experiment)
            return 0
        surface = experiment.base if args.scenario == "base" else closure_surface(config, experiment.base)
        if args.command == "baselines":
            previous = experiment.baselines(experiment.base) if args.scenario == "closure" else None
            experiment.baselines(surface, args.scenario, previous)
        else:
            if args.seed < 0:
                parser.error("--seed должен быть неотрицательным")
            if args.decay_rate is not None and not (0 <= args.decay_rate <= 1):
                parser.error("--decay-rate должен быть между 0 и 1")
            decay = args.decay_rate if args.decay_rate is not None else config.settings["agents"]["decay_rate"]
            scenario = args.scenario
            settings = config.settings["experiment"]
            growth = set(settings["growth_steps"])
            comparison = None
            if args.scenario == "closure":
                comparison = experiment.run(experiment.base, "base", "physarum", args.seed, decay)
                scenario = "closure_restart"
            elif args.seed == settings["pilot_seed"] and decay == config.settings["agents"]["decay_rate"]:
                scenario = "pilot"
            run = experiment.run(surface, scenario, "physarum", args.seed, decay, comparison=comparison,
                                 video=args.video, growth=growth)
            if args.video and not list(run.glob("trace*.mp4")):
                video_for_saved_run(experiment, surface, run, args.seed, decay)
        collect(experiment)
        return 0
    except (ValueError, OSError, KeyError, rasterio.errors.RasterioError, fiona.errors.FionaError) as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(cli())
