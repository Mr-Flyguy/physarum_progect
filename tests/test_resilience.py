from copy import deepcopy
from pathlib import Path
import unittest
from types import SimpleNamespace

import numpy as np

from lunar.network import (Network, SlimeMoldSimulation, Surface, adjacency_for, extract_network, graph_distances,
                           path_edges, reference_paths, terminal_path_core, trace_mask)
from lunar.resilience import Observation, RoadGraph, summarize
from lunar.budget import budget_networks
from lunar.budget_experiment import geographic_scenarios
from lunar.surface import Config, Prepared


def grid(shape, nodes):
    terminals = [dict(id=str(u), row=u // shape[1], col=u % shape[1], weight=1.0) for u in nodes]
    arrays = {"blocked": np.zeros(shape, dtype=np.uint8), "cost": np.ones(shape)}
    return Surface(SimpleNamespace(arrays=arrays, terminals=terminals, affine=SimpleNamespace(a=1000.0)))


class OutageTests(unittest.TestCase):
    def test_budgeted_ring_meets_physical_length_and_survives_every_road(self):
        surface = grid((13, 17), [35, 48, 165, 155])
        routes, costs = reference_paths(surface)
        options = list(routes.values())
        result = budget_networks(surface, None, costs, options, [1, 50], tolerance=.18)
        self.assertIsNone(result[1])
        design = result[50]
        self.assertIsNotNone(design)
        self.assertGreaterEqual(design.length_km, 41)
        self.assertLessEqual(design.length_km, 50)
        graph = RoadGraph(surface, design.network)
        self.assertTrue(all(np.isfinite(graph.distances([i])).all() for i in range(len(graph.chains))))
        self.assertAlmostEqual(design.length_km, sum(surface.length(*e) for e in design.network.edges)/1000)

    def test_common_square_can_hit_two_separate_roads_and_can_miss(self):
        surface = grid((40, 50), [51, 56])
        net = Network(path_edges([51,52,53,54,55,56]) | path_edges([51,101,102,103,104,105,106,56]), {51,56})
        roads = RoadGraph(surface, net)
        centres = np.array([[53, 1900, 1901], [1900, 1901, 1902]])
        result = list(geographic_scenarios(roads, surface.w, centres, np.array([53])))
        np.testing.assert_allclose(result[0][2].ravel(), [np.inf, 5])
        np.testing.assert_allclose(result[-1][2].ravel(), [7])
        self.assertEqual(result[0][-1], 1)

    def test_local_scouts_start_near_stations_and_can_leave(self):
        surface = grid((11, 11), [48, 50, 72])
        settings = dict(agents=100, spawn_radius_cells=0, food_range_m=10000, food_gain=2,
                        spawn_hull_margin_m=0)
        local = SlimeMoldSimulation(surface, settings, np.random.default_rng(1), 0.003)
        rc = local.agents[:50, :2].astype(int)
        self.assertTrue(np.all((rc >= 4) & (rc <= 6)))
        self.assertTrue(surface.valid(48, 47))  # Legal move outside the starting region.
        del settings["spawn_hull_margin_m"]
        wide = SlimeMoldSimulation(surface, settings, np.random.default_rng(1), 0.003)
        rc = wide.agents[:50, :2].astype(int)
        self.assertTrue(np.any((rc < 4) | (rc > 6)))

    def test_territorial_penalty_reduces_remote_signal_with_passable_ground(self):
        surface = grid((15, 15), [80, 84, 140])
        settings = dict(agents=30, spawn_radius_cells=1, food_range_m=10000, food_gain=2,
                        spawn_hull_margin_m=1000)
        base = SlimeMoldSimulation(surface, settings, np.random.default_rng(2), .003)
        local = SlimeMoldSimulation(surface, dict(settings, territory_falloff_m=2000),
                                    np.random.default_rng(2), .003)
        expected = np.maximum(base.hull_distance_m - 1000, 0) / 2000
        np.testing.assert_allclose(base.attraction-local.attraction, expected, atol=1e-6)
        np.testing.assert_equal(base.agents, local.agents)
        self.assertTrue(np.all(local.surface.allowed))

    def test_skeleton_keeps_routes_and_excludes_pendant_cycles(self):
        paths = path_edges([0, 1, 2, 3]) | path_edges([1, 4, 5, 2])
        pendant = path_edges([1, 6, 7, 8, 6]) | {(2, 9), (10, 11)}
        network = Network(paths | pendant, {0, 3, 10}, connectors={(0, 1), (2, 9)})
        core = terminal_path_core(network)
        self.assertEqual(core.edges, paths)
        self.assertEqual(core.connectors, {(0, 1)})
        self.assertEqual(core.attached, network.attached)

    def test_skeleton_retains_real_loop_and_detects_bridge(self):
        surface = grid((9, 11), [24, 30])
        trail = np.zeros(surface.shape, dtype=np.float32)
        trail[2, 2:9] = trail[6, 2:9] = 10
        trail[2:7, 2] = trail[2:7, 8] = 10
        net = extract_network(surface, trail, 0, "skeleton_core")
        roads = RoadGraph(surface, net)
        self.assertEqual(roads.two_route_share(surface, net.attached), 1)
        np.testing.assert_allclose(roads.distances(), [6])
        np.testing.assert_allclose(sorted(roads.distances([i])[0] for i in range(len(roads.chains))), [6, 14])
        trail[6, 5] = 0
        net = extract_network(surface, trail, 0, "skeleton_core")
        roads = RoadGraph(surface, net)
        self.assertEqual(roads.two_route_share(surface, net.attached), 0)
        self.assertEqual(len(roads.chains), 1)
        self.assertTrue(np.isinf(roads.distances([0])[0]))

    def test_tree_split_at_terminal_and_disconnected_mean(self):
        surface = grid((1, 5), [0, 2, 4])
        graph = RoadGraph(surface, Network(path_edges(range(5)), set(surface.nodes)))
        self.assertEqual(graph.chains, [[0, 1, 2], [2, 3, 4]])
        intact = graph.distances()
        np.testing.assert_allclose(intact, [2, 4, 2])
        damaged = graph.distances([0])
        np.testing.assert_allclose(damaged, [np.inf, np.inf, 2])
        sample = Observation({"weighted_energy_kWh": 1}, damaged[None, :], intact, 1, 2)
        row = summarize([sample], intact)
        self.assertEqual(row["mean_reachable_km"], 2)
        self.assertEqual(row["reachable_share"], 1 / 3)
        self.assertEqual(row["geometric_efficiency"], 1 / 3)
        self.assertEqual(row["mean_all_pairs_km"], np.inf)
        self.assertEqual(row["all_connected_share"], 0)
        self.assertEqual(row["mean_detour_reachable_km"], 0)

    def test_parallel_roads_survive_independently(self):
        surface = grid((2, 3), [0, 2])
        edges = path_edges([0, 1, 2]) | path_edges([0, 3, 4, 5, 2])
        graph = RoadGraph(surface, Network(edges, {0, 2}))
        short = graph.chains.index([0, 1, 2])
        self.assertEqual(graph.distances()[0], 2)
        self.assertEqual(graph.distances([short])[0], 4)
        sample = Observation({"weighted_energy_kWh": 1}, graph.distances([short])[None, :], graph.distances(), 1, 2)
        self.assertEqual(summarize([sample], np.array([2]))["mean_detour_reachable_km"], 2)
        self.assertEqual(graph.distances([0, 1])[0], np.inf)
        self.assertEqual(graph.distances()[0], 2)

    def test_cell_outage_matches_deleting_invalid_grid_edges(self):
        surface = grid((3, 3), [0, 2, 8])
        edges = path_edges([0, 4, 8]) | path_edges([0, 1, 2, 5, 8]) | {(2, 4)}
        graph = RoadGraph(surface, Network(edges, set(surface.nodes)))
        # This checks both flanking cells of diagonals and the closure of a terminal.
        for cell in range(surface.size):
            blocked = surface.blocked.copy()
            blocked.flat[cell] = 1
            closed = Surface(surface.prepared, blocked=blocked)
            failed = graph.spatial_failures(closed)
            self.assertEqual(set(failed), graph.cell_roads.get(cell, set()))
            available = {e for e in edges if closed.valid(*e)}
            adjacent = adjacency_for(available)
            lengths = {e: surface.length(*e) / 1000 for e in available}
            expected = []
            for i, u in enumerate(surface.nodes):
                distances, _ = graph_distances(adjacent, lengths, u)
                expected.extend(distances.get(v, np.inf) for v in surface.nodes[i+1:])
            np.testing.assert_allclose(graph.distances(failed), expected)

    def test_empty_unattached_and_nested_reproducible_failures(self):
        surface = grid((2, 3), [0, 2, 5])
        empty = RoadGraph(surface, Network(set(), set()))
        for _, _, distances, roads_lost, lost_km in empty.scenarios([1, 3], 5, 7, None):
            self.assertTrue(np.isinf(distances).all())
            self.assertEqual((roads_lost, lost_km), (0, 0))
        edges = path_edges([0, 1, 2, 5]) | path_edges([0, 3, 4, 5])
        graph = RoadGraph(surface, Network(edges, {0, 5}))
        self.assertTrue(np.isinf(graph.distances()[[0, 2]]).all())
        first = list(graph.scenarios([1, 2, 3], 24, 17, None))
        second = list(graph.scenarios([1, 2, 3], 24, 17, None))
        for a, b in zip(first, second):
            np.testing.assert_array_equal(a[2], b[2])
        for scenario in ("random_roads", "random_cells"):
            levels = [r[2] for r in first if r[0] == scenario]
            self.assertTrue(all(np.all(a <= b) for a, b in zip(levels, levels[1:])))

    def test_reserves_stay_inside_trail_and_leave_gaps_disconnected(self):
        surface = grid((9, 17), [69, 83])
        trail = np.zeros(surface.shape, dtype=np.float32)
        trail[1:-1, 1:-1] = 10
        primary = extract_network(surface, trail, 0, "trace_routes")
        reserve = extract_network(surface, trail, 0, "trace_routes_reserve")
        self.assertTrue(primary.edges < reserve.edges)
        mask = trace_mask(surface, trail, logarithmic=True)
        self.assertTrue(all(mask.flat[u] and mask.flat[v] for u, v in reserve.edges))
        trail[:, 8] = 0
        gap = extract_network(surface, trail, 0, "trace_routes_reserve")
        self.assertTrue(np.isinf(RoadGraph(surface, gap).distances()).all())

    def test_prepared_loads_archived_grid_and_rejects_modified_terrain(self):
        cfg = Config(Path("config.yml"))
        prepared = Prepared(cfg)
        self.assertEqual(Surface(prepared).signature(),
                         "32bc161177c5fbb5dea1b949e2d2cd1c686f3ff85f6090fe0e99c2d768c25e2d")
        bad = deepcopy(cfg)
        bad.settings["terrain"]["coefficients"] = [1, 1, 1]
        with self.assertRaises(ValueError):
            Prepared(bad)


if __name__ == "__main__":
    unittest.main()
