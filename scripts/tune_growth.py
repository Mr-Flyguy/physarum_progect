"""Paired parameter search and independent validation on the lunar road skeleton."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import os
from pathlib import Path

import numpy as np
import yaml
from lunar.network import Network, SlimeMoldSimulation, baseline_edges, reference_paths
from lunar.resilience import RoadGraph
from lunar.surface import Config, write_csv, write_json
from lunar.cli import Experiment

# All candidates use the same terrain, agents' travel rules and skeleton extraction.
DESIGNS = {
    "control": {},
    "long_sensor": {"sensor_distance_cells": 18},
    "broad_food": {"food_range_m": 25000, "food_gain": 4},
    "fast_decay": {"decay_rate": 0.006},
    "early_consolidation": {"exploration_steps": 240},
    "more_diffusion": {"diffusion": 0.18},
    "small_turn": {"sensor_angle_deg": 25, "exploration_noise_rad": 0.4},
}
for margin in (6000, 14000, 26000):
    for name, changes in {
        "base": {}, "long_sensor": {"sensor_distance_cells": 18},
        "short_sensor": {"sensor_distance_cells": 8},
        "early": {"exploration_steps": 240},
        "wide_food": {"food_range_m": 25000, "food_gain": 4},
        "diffusion": {"diffusion": 0.18},
        "fading": {"exploration_steps": 240, "decay_rate": 0.006},
    }.items():
        DESIGNS[f"local_{margin}_{name}"] = dict(changes, spawn_hull_margin_m=margin)

for margin in (14000, 20000, 26000):
    for name, changes in {
        "few_agents": {"agents": 2600},
        "many_agents": {"agents": 5800},
        "wide_spawn": {"spawn_radius_cells": 16},
        "slow_steps": {"step_cells": 1.0, "sensor_distance_cells": 8},
        "wide_turn": {"sensor_angle_deg": 55, "exploration_noise_rad": 0.45},
        "narrow_trail": {"diffusion": 0.04, "decay_rate": 0.0015},
        "short_fan": {"sensor_distance_cells": 8, "sensor_angle_deg": 55, "diffusion": 0.15},
        "short_consolidation": {"exploration_steps": 285, "pruning_noise_rad": 0.30},
    }.items():
        DESIGNS[f"local_{margin}_{name}"] = dict(changes, spawn_hull_margin_m=margin)

STEPS = 350
STAGES = {"screen": (range(210, 216), 96, 3101),
          "selection": (range(220, 236), 256, 3102),
          "validation": (range(1300, 1330), 512, 4103)}
TOLERANCE = 0.005
LATE_STEPS = (450, 600)


def settings_for(config, variant):
    return config.settings["agents"] | DESIGNS[variant] | {
        "max_steps": STEPS, "extraction": "skeleton_core"}


def initialize(config):
    global experiment
    experiment = Experiment(Config(config))


def save_config(config, variant, directory):
    selected = deepcopy(config.settings)
    selected["agents"] = settings_for(config, variant)
    selected["paths"] = {name: os.path.relpath(config.file(name), directory) for name in selected["paths"]}
    selected["paths"].update(results=".", runs="runs", figures="figures")
    layers = list(selected.get("auxiliary", {}).values())
    if "local_dtm" in selected:
        layers.append(selected["local_dtm"])
    for layer in layers:
        layer["path"] = os.path.relpath(config.root / layer["path"], directory)
    (directory / "selected.yml").write_text(yaml.safe_dump(selected, sort_keys=False), encoding="utf-8")


def measure(job):
    variant, stage, seed = job
    settings = settings_for(experiment.config, variant)
    model = SlimeMoldSimulation(experiment.base, settings, np.random.default_rng(seed),
                                settings["decay_rate"], food_cache=experiment.food_cache)
    growth = {}
    for step in range(1, STEPS + 1):
        model.step()
        if stage == "validation" and step in (150, 250):
            graph = RoadGraph(experiment.base, model.extract())
            growth[f"step_{step}_length_km"] = float(graph.lengths.sum())
            growth[f"step_{step}_all"] = float(np.isfinite(graph.distances()).all())
    network = model.extract()
    graph = RoadGraph(experiment.base, network)
    return dict(variant=variant, stage=stage, seed=seed, **growth, **outage_metrics(graph, stage, seed))


def late_checkpoints(job):
    variant, seed = job
    settings = settings_for(experiment.config, variant)
    model = SlimeMoldSimulation(experiment.base, settings, np.random.default_rng(seed),
                                settings["decay_rate"], food_cache=experiment.food_cache)
    rows = []
    for step in LATE_STEPS:
        while model.step_count < step:
            model.step()
        graph = RoadGraph(experiment.base, model.extract())
        rows.append(dict(variant=f"step_{step}", seed=seed, **outage_metrics(graph, "validation", seed)))
    return rows


def check_duration(pool, winner, directory):
    # Diagnostic after selecting the settings. These outcomes do not enter the ranking.
    jobs = [(winner, seed) for seed in STAGES["validation"][0]]
    rows = [r for sequence in pool.map(late_checkpoints, jobs) for r in sequence]
    write_csv(directory / "duration_by_seed.csv", rows)
    write_csv(directory / "duration.csv", averages(rows))


def outage_metrics(graph, stage, seed):
    _, trials, failure_seed = STAGES[stage]
    # Pair the seed of the damage generator across designs, vary it across networks.
    result = dict(length_km=float(graph.lengths.sum()))
    for scenario, _, distances, _, failed_km in graph.scenarios([3], trials, failure_seed + seed, None):
        finite = np.isfinite(distances)
        result[f"{scenario}_all"] = float(finite.all(axis=1).mean())
        result[f"{scenario}_pairs"] = float(finite.mean())
        result[f"{scenario}_surviving_km_sum"] = float(distances[finite].sum())
        result[f"{scenario}_surviving_n"] = int(finite.sum())
        result[f"{scenario}_failed_km"] = float(failed_km)
    return result


def averages(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["variant"]].append(row)
    summary = []
    for name, records in groups.items():
        metrics = {key: float(np.mean([r[key] for r in records]))
                   for key in records[0] if key.endswith(("_all", "_pairs", "_failed_km", "length_km"))}
        for sc in ("intact", "random_roads", "random_cells"):
            n = sum(r[f"{sc}_surviving_n"] for r in records)
            metrics[f"{sc}_mean_path_km"] = sum(r[f"{sc}_surviving_km_sum"] for r in records) / n if n else None
        summary.append(dict(variant=name, networks=len(records), **metrics))
    return summary


def classical_references(experiment, directory):
    surface = experiment.base
    routes, distances = reference_paths(surface, experiment.cache)
    rows = []
    seeds, trials, _ = STAGES["validation"]
    for method in ("astar", "mst", "kmb"):
        edges = baseline_edges(method, surface, routes, distances)
        attached = {u for u in surface.nodes if surface.allowed.flat[u]}
        graph = RoadGraph(surface, Network(edges, attached))
        samples = [dict(variant=method, **outage_metrics(graph, "validation", seed)) for seed in seeds]
        row = averages(samples)[0]
        row.update(networks=1, trials_per_damage=len(seeds) * trials)
        rows.append(row)
    write_csv(directory / "references.csv", rows)


def robustness(row):
    return min(row["random_roads_all"], row["random_cells_all"])


def shortlist(summary):
    # A six-seed screen can misorder close candidates. Carry several on to a
    # larger selection cohort, including compact designs near the front.
    control = next(row for row in summary if row["variant"] == "control")
    pool = [r for r in summary if r["intact_all"] >= control["intact_all"]
            and r["length_km"] < control["length_km"]]
    ordered = sorted(pool, key=lambda r: (-robustness(r), r["length_km"]))
    near = [r for r in ordered if robustness(r) >= robustness(control) - 0.025]
    compact = sorted(near, key=lambda r: r["length_km"])
    return list(dict.fromkeys(["control", *(r["variant"] for r in (ordered[:7] + compact[:3]))]))


def select_variant(summary):
    control = next(row for row in summary if row["variant"] == "control")
    eligible = [row for row in summary
                if row["intact_all"] >= control["intact_all"]
                and row["length_km"] <= control["length_km"]
                and all(row[k] >= control[k] for k in ("random_roads_all", "random_cells_all"))]
    # Prioritize intact connectivity, then worst of the two damage mechanisms.
    # Within half a percentage point of the best, prefer a shorter built network.
    most_connected = max(row["intact_all"] for row in eligible)
    pool = [row for row in eligible if row["intact_all"] == most_connected]
    best = max(map(robustness, pool))
    band = (row for row in pool if robustness(row) >= best - TOLERANCE)
    return min(band, key=lambda r: (r["length_km"], r["variant"]))["variant"]


def paired_differences(rows, winner):
    """Resample paired initial conditions; outage draws within a network are not independent networks."""
    by_seed = {(r["variant"], r["seed"]): r for r in rows}
    seeds = list(STAGES["validation"][0])
    draws = np.random.default_rng(45119).integers(len(seeds), size=(10000, len(seeds)))
    result = []
    for key in ("intact_all", "random_roads_all", "random_cells_all", "random_roads_pairs",
                "random_cells_pairs", "length_km"):
        delta = np.array([by_seed[winner, seed][key] - by_seed["control", seed][key] for seed in seeds])
        low, high = np.quantile(delta[draws].mean(axis=1), [0.025, 0.975])
        result.append(dict(metric=key, tuned_minus_control=float(delta.mean()),
                           lower_95=float(low), upper_95=float(high), paired_seeds=len(seeds)))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config.yml"))
    parser.add_argument("--output", type=Path, default=Path("results/growth_tuning"))
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    config = Config(args.config)
    args.output.mkdir(parents=True, exist_ok=True)
    selected = list(DESIGNS)
    stages = {stage: dict(seeds=list(seeds), trials=trials, damage_seed_offset=offset)
              for stage, (seeds, trials, offset) in STAGES.items()}
    base = Experiment(config)
    protocol = dict(config_sha256=config.sha256, steps=STEPS, extraction="skeleton_core",
                    candidates=DESIGNS, stages=stages, tolerance=TOLERANCE,
                    primary="all stations connected after three road and three cell failures, separately",
                    surface=base.base.signature(), environment=base.versions,
                    screening="top 7 by worst full connectivity plus 3 shortest within 0.025 of control",
                    selection="no longer, no lower intact or damaged full connectivity in either scenario; then intact, worst scenario, length within 0.005",
                    paired_bootstrap=dict(draws=10000, seed=45119), duration_sensitivity=list(LATE_STEPS),
                    status="running")
    write_json(args.output / "protocol.json", protocol)
    with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize, initargs=(args.config,)) as pool:
        for stage, (seeds, _, _) in STAGES.items():
            rows = []
            jobs = [(name, stage, seed) for name in selected for seed in seeds]
            for i, row in enumerate(pool.map(measure, jobs), 1):
                rows.append(row)
                if i % len(seeds) == 0:
                    avg = averages(rows[-len(seeds):])[0]
                    print(stage, row["variant"], f'{avg["intact_all"]:.3f} {robustness(avg):.3f} {avg["length_km"]:.0f} km', flush=True)
            summary = averages(rows)
            write_csv(args.output / (stage + "_by_seed.csv"), rows)
            write_csv(args.output / (stage + ".csv"), summary)
            if stage == "screen":
                selected = shortlist(summary)
                protocol["shortlist"] = selected
            if stage == "selection":
                winner = select_variant(summary)
                protocol["selected"] = winner
                protocol["selected_agents"] = settings_for(config, winner)
                save_config(config, winner, args.output)
                selected = list(dict.fromkeys(["control", winner]))
            if stage == "validation":
                write_csv(args.output / "paired_differences.csv", paired_differences(rows, protocol["selected"]))
                classical_references(base, args.output)
                check_duration(pool, protocol["selected"], args.output)
                protocol["status"] = "complete"
            write_json(args.output / "protocol.json", protocol)


if __name__ == "__main__":
    main()
