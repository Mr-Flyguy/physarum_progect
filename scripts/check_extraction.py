"""Compare three graph extraction rules on identical fields, using fresh seeds."""
import argparse
from pathlib import Path
import numpy as np
from lunar.cli import Experiment
from lunar.surface import Config, write_csv
from lunar.network import SlimeMoldSimulation, evaluate, extract_network, reference_paths

MODES = ("otsu", "log_otsu_anchored_routes", "log_otsu_anchored_routes_8")


def run(config, output, first_seed=30, count=30):
    ex = Experiment(Config(config))
    surface = ex.base
    settings = ex.config.settings["agents"]
    output.mkdir(parents=True, exist_ok=True)
    _, reference = reference_paths(surface, output / "reference_cache")
    rows = []
    for seed in range(first_seed, first_seed + count):
        model = SlimeMoldSimulation(surface, settings, np.random.default_rng(seed),
                                    settings["decay_rate"], food_cache=ex.food_cache)
        for _ in range(settings["exploration_steps"]):
            model.step()
        for mode in MODES:
            graph = extract_network(surface, model.trace, settings["connector_m"], mode)
            metrics, _ = evaluate(surface, graph, reference, ex.config.settings["rover"])
            diagonals = sum(u // surface.w != v // surface.w and u % surface.w != v % surface.w
                            for u, v in graph.edges)
            rows.append(dict(seed=seed, step=model.step_count, mode=mode,
                             diagonal_edges=diagonals, **metrics))
        print(f"seed {seed} complete", flush=True)
    write_csv(output / "extraction_paired.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--first-seed", type=int, default=30)
    parser.add_argument("--count", type=int, default=30)
    args = parser.parse_args()
    if args.first_seed < 0 or args.count <= 0:
        parser.error("first-seed must be nonnegative and count positive")
    run(args.config, args.output, args.first_seed, args.count)
