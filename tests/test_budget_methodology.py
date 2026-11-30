import math
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np
from rasterio import Affine

from lunar.budget import (
    BUDGET_TOLERANCE,
    GUIDE_PENALTY,
    GUIDE_RANGE_M,
    SCOUT_MARGIN_M,
    TERRITORY_FALLOFF_M,
    budget_networks,
    build_ring_legs,
    guided_surface,
    ring_separation_metrics,
    station_tour,
)
from lunar.budget_experiment import (
    STEPS,
    bootstrap_pvalue,
    holm_adjust,
    own_path_site_scenario,
    pack_edges,
)
from lunar.network import (
    Network,
    SlimeMoldSimulation,
    Surface,
    adjacency_for,
    baseline_edges,
    critical_bridges,
    extract_network,
    path_edges,
    reference_paths,
)
from lunar.resilience import RoadGraph
from lunar.surface import Config, Prepared


def make_grid(shape, nodes, cell=1000.0, blocked=None, cost=None):
    terminals = [dict(id=name, row=u // shape[1], col=u % shape[1], weight=1.0)
                 for name, u in zip(["B", "C", "V1", "V2", "A", "M"], nodes)]
    arrays = {
        "blocked": np.zeros(shape, dtype=np.uint8) if blocked is None else blocked,
        "cost": np.ones(shape, dtype=np.float32) if cost is None else cost,
    }
    affine = Affine(cell, 0.0, 0.0, 0.0, -cell, float(shape[0] * cell))
    return Surface(SimpleNamespace(arrays=arrays, terminals=terminals, affine=affine))


class BudgetMethodologyTests(unittest.TestCase):
    def test_ring_is_two_edge_connected_and_in_budget_band(self):
        # 40x40 grid at 1 km resolution gives plenty of room around a 4-station tour (~88.8 km ring).
        surface = make_grid((40, 40), [8 * 40 + 8, 8 * 40 + 30, 30 * 40 + 30, 30 * 40 + 8])
        routes, reference = reference_paths(surface)
        options = [routes[k] for k in sorted(routes)]
        budgets = [90, 120]
        tol = 0.05
        for mode in ("static", "exclusive"):
            designs = budget_networks(surface, None, reference, options, budgets,
                                      tolerance=tol, ring_separation_m=6000, guide_mode=mode)
            for b in budgets:
                design = designs[b]
                self.assertIsNotNone(design)
                self.assertGreaterEqual(design.length_km, b * (1 - tol) - 1e-9)
                self.assertLessEqual(design.length_km, b + 1e-9)
                graph = RoadGraph(surface, design.network)
                self.assertEqual(graph.two_route_share(surface, design.network.attached), 1.0)
                self.assertFalse(critical_bridges(adjacency_for(design.network.edges),
                                                  design.network.attached, surface.nodes[0]))
                self.assertTrue(all(np.isfinite(graph.distances([i])).all() for i in range(len(graph.chains))))

    def test_ring_arms_separated_on_open_grid_and_bottleneck_documented(self):
        # Open grid: 1 km cells, 4 stations separated by 22 km; beyond 6 km from stations arms stay >= 6 km apart.
        surface = make_grid((40, 40), [8 * 40 + 8, 8 * 40 + 30, 30 * 40 + 30, 30 * 40 + 8], cell=1000.0)
        _, reference = reference_paths(surface)
        legs = build_ring_legs(surface, None, station_tour(reference),
                               ring_separation_m=6000, guide_mode="exclusive")
        self.assertIsNotNone(legs)
        sep_6k = ring_separation_metrics(surface, legs, square_side_m=6000.0, station_margin_m=6000.0)
        self.assertGreaterEqual(sep_6k["ring_sep_median_m"], 6000.0)
        self.assertEqual(sep_6k["ring_vulnerable_share"], 0.0)
        sep_5k = ring_separation_metrics(surface, legs, square_side_m=5000.0, station_margin_m=5000.0)
        self.assertEqual(sep_5k["ring_vulnerable_share"], 0.0)

        # Bottleneck grid: a wall with a single 2-cell-wide gap forces outbound and return legs through <6 km.
        blocked = np.zeros((35, 35), dtype=np.uint8)
        blocked[:, 17] = 1
        blocked[16:19, 17] = 0
        narrow = make_grid((35, 35), [17 * 35 + 4, 17 * 35 + 30], cell=1000.0, blocked=blocked)
        _, ref_narrow = reference_paths(narrow)
        legs_narrow = build_ring_legs(narrow, None, station_tour(ref_narrow),
                                      ring_separation_m=6000, guide_mode="exclusive")
        self.assertIsNotNone(legs_narrow)
        sep_narrow = ring_separation_metrics(narrow, legs_narrow, square_side_m=6000.0, station_margin_m=5000.0)
        self.assertGreater(sep_narrow["ring_vulnerable_share"], 0.0)

        # Real Aristarchus surface: 6000 m exclusive achieves >= 6000 m median separation,
        # while terrain corridors / station geometry leave a small bounded vulnerable fraction (< 0.15).
        cfg = Config(Path("config.yml"))
        surface_real = Surface(Prepared(cfg))
        routes_real, ref_real = reference_paths(surface_real, cfg.file("prepared") / "path_cache")
        options_real = [routes_real[k] for k in sorted(routes_real)]
        for method in ("terrain", "astar"):
            guide = None if method == "terrain" else baseline_edges(method, surface_real, routes_real, ref_real)
            designs = budget_networks(surface_real, guide, ref_real, options_real, [500, 550],
                                      tolerance=0.005, ring_separation_m=6000, guide_mode="exclusive")
            for b in (500, 550):
                d = designs[b]
                self.assertIsNotNone(d)
                self.assertGreaterEqual(d.length_km, b * 0.995 - 1e-9)
                self.assertLessEqual(d.length_km, b + 1e-9)
                self.assertEqual(RoadGraph(surface_real, d.network).two_route_share(
                    surface_real, d.network.attached), 1.0)
                sep_real = ring_separation_metrics(surface_real, d.ring_legs, square_side_m=21 * 240.0)
                self.assertGreaterEqual(sep_real["ring_sep_median_m"], 6000.0)
                self.assertLess(sep_real["ring_vulnerable_share"], 0.15)

    def test_exclusive_guide_switches_to_alternate_corridor_and_falls_back_to_uniform(self):
        # Stations at (10, 2) and (10, 28) (26 km apart), with two guide corridors at row 6 and row 14 (8 km apart).
        surface = make_grid((22, 31), [10 * 31 + 2, 10 * 31 + 28], cell=1000.0)
        top = path_edges([10 * 31 + 2] + [6 * 31 + c for c in range(2, 29)] + [10 * 31 + 28])
        bottom = path_edges([10 * 31 + 2] + [14 * 31 + c for c in range(2, 29)] + [10 * 31 + 28])
        guide = top | bottom
        legs = build_ring_legs(surface, guide, (0, 1, 0),
                               guide_range_m=3000, guide_penalty=0.6,
                               ring_separation_m=6000, guide_mode="exclusive")
        self.assertIsNotNone(legs)
        leg0_rows = {u // 31 for e in legs[0] for u in e}
        leg1_rows = {u // 31 for e in legs[1] for u in e}
        # One leg uses the top corridor (row 6) and the return leg switches to the bottom corridor (row 14).
        self.assertTrue((min(leg0_rows) <= 6 and max(leg1_rows) >= 14)
                        or (min(leg1_rows) <= 6 and max(leg0_rows) >= 14))
        # Excluding all guide cells leaves uniform factor (1 + guide_penalty) equivalent to terrain.
        full_mask = np.ones(surface.shape, dtype=bool)
        fallback = guided_surface(surface, guide, guide_range_m=3000, guide_penalty=0.6, exclude_mask=full_mask)
        np.testing.assert_allclose(fallback.cost, surface.cost * (1 + 0.6))

    def test_same_seed_gives_identical_networks_and_determinism(self):
        surface = make_grid((25, 25), [5 * 25 + 5, 5 * 25 + 19, 19 * 25 + 19, 19 * 25 + 5], cell=1000.0)
        settings = dict(agents=200, spawn_radius_cells=2, food_range_m=8000, food_gain=2,
                        sensor_angle_deg=35, sensor_distance_cells=6, step_cells=1.5,
                        exploration_noise_rad=0.6, pruning_noise_rad=0.15,
                        exploration_deposit=40, pruning_deposit=10, diffusion=0.10,
                        decay_rate=0.003, exploration_steps=40, connector_m=2000,
                        spawn_hull_margin_m=3000, territory_falloff_m=2000)
        routes, reference = reference_paths(surface)
        options = [routes[k] for k in sorted(routes)]
        nets = []
        for _ in range(2):
            sim = SlimeMoldSimulation(surface, settings, np.random.default_rng(20000), settings["decay_rate"])
            for _ in range(40):
                sim.step()
            skel = extract_network(surface, sim.trace, settings["connector_m"], "skeleton_core")
            designs = budget_networks(surface, skel.edges, reference, options, [65],
                                      tolerance=0.1, ring_separation_m=6000, guide_mode="exclusive")
            nets.append((skel.edges, designs[65].network.edges, designs[65].route_mask))
        self.assertEqual(nets[0], nets[1])

    def test_static_mode_with_legacy_constants_reproduces_archived_networks(self):
        archived = Path("results/skeleton/budget/networks.npz")
        if not archived.exists():
            self.skipTest("Archived networks.npz not present")
        cfg = Config(Path("config.yml"))
        prepared = Prepared(cfg)
        surface = Surface(prepared)
        routes, reference = reference_paths(surface, cfg.file("prepared") / "path_cache")
        options = [routes[k] for k in sorted(routes)]
        budgets = [500, 550]
        with np.load(archived) as npz:
            for method in ("astar", "mst", "terrain"):
                guide = None if method == "terrain" else baseline_edges(method, surface, routes, reference)
                designs = budget_networks(surface, guide, reference, options, budgets,
                                          tolerance=BUDGET_TOLERANCE, guide_range_m=GUIDE_RANGE_M,
                                          guide_penalty=GUIDE_PENALTY, ring_separation_m=2400,
                                          guide_mode="static")
                for b in budgets:
                    np.testing.assert_array_equal(pack_edges(designs[b].network), npz[f"{method}__{b}"])
                    self.assertGreaterEqual(designs[b].length_km, b * (1 - BUDGET_TOLERANCE) - 1e-9)
                    self.assertLessEqual(designs[b].length_km, b + 1e-9)
            # Also verify one stochastic Physarum seed (10100) bit-for-bit.
            local = dict(cfg.settings["agents"], exploration_steps=STEPS,
                         spawn_hull_margin_m=SCOUT_MARGIN_M, territory_falloff_m=TERRITORY_FALLOFF_M)
            sim = SlimeMoldSimulation(surface, local, np.random.default_rng(10100), local["decay_rate"])
            for _ in range(STEPS):
                sim.step()
            skel = extract_network(surface, sim.trace, local["connector_m"], "skeleton_core")
            designs = budget_networks(surface, skel.edges, reference, options, budgets,
                                      tolerance=BUDGET_TOLERANCE, guide_range_m=GUIDE_RANGE_M,
                                      guide_penalty=GUIDE_PENALTY, ring_separation_m=2400,
                                      guide_mode="static")
            for b in budgets:
                np.testing.assert_array_equal(pack_edges(designs[b].network), npz[f"physarum_10100_{b}"])

    def test_own_path_site_hits_midpoint_and_holm_bootstrap_helpers(self):
        surface = make_grid((5, 9), [2 * 9 + 0, 2 * 9 + 8], cell=1000.0)
        edges = path_edges([2 * 9 + c for c in range(9)]) | path_edges(
            [2 * 9 + 0, 0 * 9 + 0, 0 * 9 + 8, 2 * 9 + 8])
        net = Network(edges, set(surface.nodes))
        roads = RoadGraph(surface, net)
        name, cuts, distances, lost, lost_km, hit = own_path_site_scenario(
            surface, net, roads, surface.nodes[0], surface.nodes[1], half_side_m=95.0)
        self.assertEqual((name, cuts, hit, lost), ("own_path_site", 1, 1, 1))
        self.assertAlmostEqual(lost_km, 8.0)
        self.assertTrue(np.isfinite(distances).all())
        self.assertAlmostEqual(float(distances[0, 0]), 12.0)

        adj = holm_adjust([0.01, 0.04, 0.03, 0.20])
        np.testing.assert_allclose(adj, [0.04, 0.09, 0.09, 0.20])
        self.assertEqual(holm_adjust([]), [])
        self.assertAlmostEqual(bootstrap_pvalue(np.ones(5000)), 2.0 / 5001.0)
        self.assertEqual(bootstrap_pvalue(np.zeros(5000)), 1.0)


if __name__ == "__main__":
    unittest.main()
