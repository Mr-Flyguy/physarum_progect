"""Paired extraction diagnostics for the archived Aristarchus experiment."""
import argparse
import json
from pathlib import Path

import numpy as np
from pyproj import Transformer
from scipy.ndimage import distance_transform_edt, label

from lunar.cli import Experiment, closure_surface, select_closure, write_network
from lunar.network import (Network, SlimeMoldSimulation, Surface, baseline_edges,
                           evaluate, extract_network, load_edges,
                           reference_paths, trace_mask, trip_roads)
from lunar.surface import MOON, Config, Prepared, read_csv, write_csv, write_json


def compare(ex, reference, rows, seed, step, trace, modes, closed):
    surface = ex.base
    for mode in modes:
        mask = trace_mask(surface, trace, mode.startswith("log_"))
        group, _ = label(mask)
        components = group.flat[surface.nodes]
        network = extract_network(surface, trace, ex.config.settings["agents"]["connector_m"], mode)
        distance = distance_transform_edt(~network.skeleton).flat[surface.nodes] * surface.cell
        entry = dict(seed=seed, step=step, extraction=mode, mask_share=mask.sum()/surface.allowed.sum(),
                     terminals_in_mask=int(mask.flat[surface.nodes].sum()),
                     foreground_components=len(set(components) - {0}), attached=len(network.attached),
                     skeleton_distance_lower_bound_m=" ".join(str(round(d)) for d in distance))
        variants = [("skeleton", network)]
        if mode == "log_otsu_anchored":
            variants.append(("pair_paths_on_skeleton", trip_roads(surface, network)))
        for name, graph in variants:
            metrics, _ = evaluate(surface, graph, reference, ex.config.settings["rover"])
            affected = sum(not closed.valid(*e) for e in graph.edges)
            rows.append(dict(entry, roads=name, edges=len(graph.edges), alternative_blocked=affected,
                             **{k: metrics[k] for k in
                             ("Q", "C", "FT", "connected", "weighted_energy_kWh", "TL_km")}))


def closure_trial(ex, records, out):
    base = ex.base
    pilot = next(r for r in records if r["scenario"] == "pilot")
    baselines = {r["method"]: ex.runs/r["id"] for r in records if
                 r["scenario"] == "base" and r["method"] in ("mst", "astar", "kmb")}
    shared = load_edges(ex.runs/pilot["id"]) & load_edges(baselines["mst"])
    if not shared:
        raise ValueError("У пилота и MST нет общего ребра для альтернативного закрытия")
    selected = select_closure(base, shared, ex.config.settings["experiment"]["closure_half_side_m"])
    if selected is None:
        raise ValueError("Каждый испытанный полигон изолирует терминал на поверхности")
    pair, polygon, blocked, _ = selected
    closed = Surface(ex.prepared, blocked=blocked)
    paths, distances = reference_paths(closed, out/"path_cache")
    rows = []
    for method, path in baselines.items():
        old = load_edges(path)
        new = baseline_edges(method, closed, paths, distances)
        metrics, _ = evaluate(closed, Network(new, set(closed.nodes)), distances, ex.config.settings["rover"])
        before = ex.load_metrics(path)
        rows.append(dict(method=method, before_C=before["C"], after_C=metrics["C"],
                         delta_C=metrics["C"]-before["C"], Q=metrics["Q"],
                         before_kWh=before["weighted_energy_kWh"], after_kWh=metrics["weighted_energy_kWh"],
                         affected_edges=sum(not closed.valid(*e) for e in old), original_edges=len(old)))
    write_csv(out/"closure_comparison.csv",rows)
    original = closure_surface(ex.config, base)
    impacts = []
    for record in records:
        if (record["scenario"] == "base" and record["method"] == "physarum"
                and float(record["decay_rate"]) == ex.config.settings["agents"]["decay_rate"]):
            edges = load_edges(ex.runs / record["id"])
            impacts.append(dict(seed=int(record["seed"]), edges=len(edges),
                                original_blocked=sum(not original.valid(*e) for e in edges),
                                alternative_blocked=sum(not closed.valid(*e) for e in edges)))
    write_csv(out / "closure_seeds.csv", impacts)
    write_json(out/"alternative_closure.json",dict(crs_wkt=ex.prepared.crs.to_wkt(), geometry=polygon,
               selected_edge=pair, shared_edge_count=len(shared), pilot_id=pilot["id"]))
    return closed


def slope_trial(ex, out):
    strict = Prepared(ex.config, ex.config.settings["experiment"]["sensitivity_slope_deg"])
    labels, _ = label(strict.arrays["blocked"] == 0)
    base = labels.flat[ex.base.nodes[0]]
    if not base:
        raise ValueError("База заблокирована на строгой карте уклонов")
    distance, nearest = distance_transform_edt(labels != base, return_indices=True)
    inverse = Transformer.from_crs(strict.crs, MOON, always_xy=True)
    rows = []
    for t in strict.terminals:
        r, c = t["row"], t["col"]
        if labels[r,c] != base:
            nr, nc = nearest[:,r,c]
            x,y = strict.affine*(nc+0.5,nr+0.5)
            lon,lat = inverse.transform(x,y)
            rows.append(dict(target=t["id"], slope_deg=float(strict.arrays["slope_deg"][r,c]),
                             candidate_lon_e_deg=lon%360, candidate_lat_n_deg=lat,
                             distance_between_centers_m=distance[r,c]*strict.affine.a,
                             candidate_slope_deg=float(strict.arrays["slope_deg"][nr,nc])))
    write_csv(out/"slope_access.csv",rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--seeds", type=int, default=30)
    args=parser.parse_args()
    ex=Experiment(Config(args.config))
    settings=ex.config.settings["agents"]
    early=settings["exploration_steps"]
    rate=settings["decay_rate"]
    out=ex.config.file("results")/"diagnostics"
    out.mkdir(exist_ok=True, parents=True)
    records=read_csv(ex.config.file("results")/"runs.csv")
    records=[r for r in records if r["config_sha256"] == ex.sha256]
    pilot=next(r for r in records if r["scenario"]=="pilot")
    base={int(r["seed"]):r for r in records if r["scenario"]=="base" and r["method"]=="physarum"
          and float(r["decay_rate"])==rate}
    if not 1 <= args.seeds <= len(base):
        parser.error("--seeds должен соответствовать числу доступных базовых запусков")
    _, reference=reference_paths(ex.base,ex.cache)
    rows=[]
    closed = closure_trial(ex, records, out)
    pilot_dir = ex.runs / pilot["id"]
    for path in sorted(pilot_dir.glob("growth_*.npz")):
        with np.load(path) as data:
            compare(ex,reference,rows,int(pilot["seed"]),int(data["step"]),data["trace"],
                    ("otsu","log_otsu","otsu_anchored","log_otsu_anchored"), closed)
    with np.load(pilot_dir / f"growth_{early:04}.npz") as data:
        network = extract_network(ex.base, data["trace"], settings["connector_m"], "log_otsu_anchored")
        routed = trip_roads(ex.base, network)
        _, trips = evaluate(ex.base, routed, reference, ex.config.settings["rover"])
        write_network(out / "pilot_trip_roads.gpkg", ex.base, routed, trips)
    for seed in sorted(base)[:args.seeds]:
        model=SlimeMoldSimulation(ex.base,settings,np.random.default_rng(seed),rate,food_cache=ex.food_cache)
        for _ in range(early):
            model.step()
        compare(ex,reference,rows,seed,early,model.trace,("otsu","log_otsu_anchored"), closed)
        with np.load(ex.runs/base[seed]["id"]/"state.npz") as data:
            step=json.loads(data["metadata"].item())["step"]
            compare(ex,reference,rows,seed,step,data["trace"],("otsu","log_otsu_anchored"), closed)
    write_csv(out/"extraction.csv",rows)
    slope_trial(ex,out)


if __name__=="__main__":
    main()
