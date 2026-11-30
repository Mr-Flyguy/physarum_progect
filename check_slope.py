"""Separate the changed slope mask from renormalization of the roughness penalty."""
import argparse
from pathlib import Path
from lunar_surface import Config, Prepared, write_csv
from lunar_network import Network, Surface, baseline_edges, evaluate, reference_paths


def run(config_path, output):
    config = Config(config_path)
    base = Prepared(config)
    strict = Prepared(config, config.settings["experiment"]["sensitivity_slope_deg"])
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for label, grid in (("original_normalization", strict), ("base_normalization", base)):
        surface = Surface(strict, cost=grid.arrays["cost"])
        paths, reference = reference_paths(surface, output / "reference_cache")
        for mode in ("astar", "mst", "kmb"):
            edges = baseline_edges(mode, surface, paths, reference)
            attached = {u for u in surface.nodes if surface.allowed.flat[u]}
            metrics, _ = evaluate(surface, Network(edges, attached), reference, config.settings["rover"])
            rows.append(dict(normalization=label, method=mode, p95_m=grid.metadata["tri_p95_m"], **metrics))
    write_csv(output / "slope_control.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.config, args.output)
