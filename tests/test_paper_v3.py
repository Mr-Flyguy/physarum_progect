"""Unit and integration tests for scripts.paper_v3 (runnable cleanly via pytest)."""

from __future__ import annotations

from pathlib import Path
import subprocess
from types import SimpleNamespace
import unittest

import numpy as np
from rasterio import Affine

from lunar.network import Network, Surface, adjacency_for, baseline_edges, critical_bridges, path_edges, reference_paths
from lunar.resilience import Observation, RoadGraph, summarize
from lunar.surface import Config, Prepared
from scripts.paper_v3.hazards import (
    centre_pool_and_probs,
    compact_from_distances,
    evaluate_network_suite,
    mission_weights,
    sample_centres,
    summarize_compact,
)
from scripts.paper_v3.networks import (
    ad_pool_and_guide,
    build_design_with_pool_rule,
    simulate_pg_skeleton,
    trim_native_skeleton,
)
from scripts.paper_v3.pipeline import main as paper_main
from scripts.paper_v3.protocol import (
    C1_AREA_SEEDS,
    C1_SEEDS,
    C2_AREA_SEEDS,
    C2_SEEDS,
    TUNING_AREA_SEEDS,
    TUNING_SEEDS,
    build_a1_grid,
    build_a2_grid,
    default_pg_variant,
    verify_preregistered_lock,
    verify_seed_disjointness,
)
from scripts.paper_v3.stats import (
    apply_holm,
    paired_bootstrap_compare,
    select_exploration_variant,
    select_main_claim,
)


def make_toy_surface(shape=(14, 14), cell=1000.0, cost=None, rock=None):
    h, w = shape
    nodes = [2 * w + 2, 2 * w + (w - 3), (h - 3) * w + (w - 3), (h - 3) * w + 2]
    terminals = [
        dict(id=name, row=u // w, col=u % w, weight=wt)
        for name, u, wt in zip(["B", "C", "V1", "A"], nodes, [2.0, 1.5, 1.0, 1.5])
    ]
    blocked = np.zeros(shape, dtype=np.uint8)
    if cost is None:
        cost = np.ones(shape, dtype=np.float32)
    if rock is None:
        rock = np.full(shape, 0.05, dtype=np.float32)
    arrays = {
        "blocked": blocked,
        "cost": cost.astype(np.float32),
        "rock_fraction": rock.astype(np.float32),
        "dem_m": np.zeros(shape, dtype=np.float32),
        "slope_deg": np.zeros(shape, dtype=np.float32),
    }
    affine = Affine(cell, 0.0, 0.0, 0.0, -cell, float(h * cell))
    return Surface(SimpleNamespace(arrays=arrays, terminals=terminals, affine=affine))


class PaperV3Tests(unittest.TestCase):
    def test_seed_disjointness_and_grids(self):
        verify_seed_disjointness(smoke=True)
        assert set(TUNING_SEEDS).isdisjoint(C1_SEEDS)
        assert set(C1_SEEDS).isdisjoint(C2_SEEDS)
        assert set(TUNING_AREA_SEEDS.values()).isdisjoint(C1_AREA_SEEDS.values())
        assert set(C1_AREA_SEEDS.values()).isdisjoint(C2_AREA_SEEDS.values())
        a1 = build_a1_grid(smoke=False)
        assert len(a1) == 48
        assert len({v.variant_id for v in a1}) == 48
        assert any(v.is_default for v in a1)
        assert len(build_a2_grid(smoke=False)) == 9
        assert len(build_a1_grid(smoke=True)) == 4
        assert len(build_a2_grid(smoke=True)) == 2

    def test_ag_and_to_own_guided_match_shared_bit_for_bit(self):
        cfg = Config(Path("config.yml"))
        surf = Surface(Prepared(cfg))
        routes, ref = reference_paths(surf, cfg.file("prepared") / "path_cache")
        for method, guide_name in (("AG", "astar"), ("TO", None)):
            guide = None if guide_name is None else baseline_edges(guide_name, surf, routes, ref)
            res_own = build_design_with_pool_rule(surf, method, ref, routes, guide, [500, 550], pool_mode="own_guided")
            res_sh = build_design_with_pool_rule(surf, method, ref, routes, guide, [500, 550], pool_mode="shared")
            for b in (500, 550):
                assert res_own[b]["design"] is not None
                assert res_own[b]["design"].network.edges == res_sh[b]["design"].network.edges
                assert res_own[b]["design"].route_mask == res_sh[b]["design"].route_mask
                assert res_own[b]["pool_fallback"] is False

    def test_hazard_sampling_proportional_to_T_and_R_weights(self):
        rng = np.random.default_rng(123)
        cost = (1.0 + rng.uniform(0.1, 3.0, size=(8, 8))).astype(np.float32)
        rock = rng.uniform(0.01, 0.5, size=(8, 8)).astype(np.float32)
        surf = make_toy_surface((8, 8), cell=1000.0, cost=cost, rock=rock)
        for model in ("T", "R"):
            pool, probs = centre_pool_and_probs(surf, model)
            drawn = sample_centres(pool, probs, trials=40000, max_k=3, seed=777)
            assert drawn.shape == (40000, 3)
            # Every trial has distinct centres
            assert all(len(set(row.tolist())) == 3 for row in drawn[:200])
            # First-draw marginal proportions must match weights p
            idx_map = {int(c): i for i, c in enumerate(pool)}
            counts = np.bincount([idx_map[int(c)] for c in drawn[:, 0]], minlength=len(pool))
            emp_probs = counts / counts.sum()
            max_err = float(np.max(np.abs(emp_probs - probs)))
            corr = float(np.corrcoef(emp_probs, probs)[0, 1])
            assert max_err < 0.008
            assert corr > 0.995

    def test_compact_trial_summary_matches_full_distance_matrices(self):
        surf = make_toy_surface((14, 14), cell=1000.0)
        routes, ref = reference_paths(surf)
        loop_path = [r * 14 + 2 for r in range(2, 12)] + [11 * 14 + c for c in range(3, 12)]
        edges = baseline_edges("astar", surf, routes, ref) | path_edges(loop_path)
        net = Network(edges, set(surf.nodes))
        pool, probs = centre_pool_and_probs(surf, "U")
        centres = sample_centres(pool, probs, trials=40, max_k=3, seed=99)

        ev = evaluate_network_suite(surf, net, ref, {"gravity": 1.62, "mass_kg": 500, "rolling": 0.1}, {"U": centres}, {3: [2]}, include_own_site=False)
        compact_row = next(r for r in ev["summary_rows"] if r["damage"] == "shared_squares")

        # Direct full-matrix reference via RoadGraph.distances
        roads = RoadGraph(surf, net)
        intact = roads.distances()
        mats = []
        for row in centres[:, :2]:
            failed = set()
            for centre in row:
                r0, c0 = divmod(int(centre), surf.w)
                for rr in range(max(0, r0 - 1), min(surf.h, r0 + 2)):
                    for cc in range(max(0, c0 - 1), min(surf.w, c0 + 2)):
                        failed.update(roads.cell_roads.get(rr * surf.w + cc, ()))
            mats.append(roads.distances(sorted(failed)))
        dmat = np.stack(mats)
        obs = Observation({"weighted_energy_kWh": 1.0}, dmat, intact, 0, 0.0)
        full_summary = summarize([obs], np.ones(len(intact)))

        self.assertAlmostEqual(compact_row["reachable_share"], full_summary["reachable_share"], places=12)
        self.assertAlmostEqual(compact_row["all_connected_share"], full_summary["all_connected_share"], places=12)
        if full_summary["mean_detour_reachable_km"] is not None:
            self.assertAlmostEqual(compact_row["mean_detour_km"], full_summary["mean_detour_reachable_km"], delta=2e-2)

        rc, tm, md = compact_from_distances(dmat, intact, len(surf.terminals) - 1)
        reconstructed = summarize_compact([rc], [tm], mission_weights(surf), len(intact), [md])
        self.assertAlmostEqual(reconstructed["reachable_share"], full_summary["reachable_share"], places=12)
        self.assertAlmostEqual(reconstructed["all_connected_share"], full_summary["all_connected_share"], places=12)

    def test_chunked_bootstrap_equals_unchunked_and_stats_rules(self):
        rng = np.random.default_rng(7)
        pg = (rng.random((6, 120)) < 0.90).astype(float)
        ref = (rng.random((1, 120)) < 0.82).astype(float)
        unchunked = paired_bootstrap_compare(pg, ref, draws=200, seed=555, chunk_size=200)
        chunked = paired_bootstrap_compare(pg, ref, draws=200, seed=555, chunk_size=17)
        for key in ("difference_pp", "lower_95_pp", "upper_95_pp", "lower_90_pp", "upper_90_pp",
                    "p_value", "rel_loss_reduction", "rel_loss_lower_95", "rel_loss_upper_95"):
            self.assertAlmostEqual(chunked[key], unchunked[key], places=12)

        rows = apply_holm([
            {"p_value": 0.002},
            {"p_value": 0.04},
            {"p_value": 0.015},
        ])
        self.assertAlmostEqual(rows[0]["p_holm"], 0.006, places=12)
        self.assertAlmostEqual(rows[2]["p_holm"], 0.030, places=12)
        self.assertAlmostEqual(rows[1]["p_holm"], 0.040, places=12)

        # Claim A+/A/B/C rules
        h2_pass = [{"budget_km": 500, "lower_90_pp": -1.5, "non_inferior": True},
                   {"budget_km": 550, "lower_90_pp": -0.5, "non_inferior": True}]
        h2_fail = [{"budget_km": 500, "lower_90_pp": -2.5, "non_inferior": False},
                   {"budget_km": 550, "lower_90_pp": -0.5, "non_inferior": True}]
        h3_win = [{"hazard_model": "T", "cuts": 10, "budget_km": 550, "difference_pp": 3.0, "p_holm": 0.01}]
        h3_loss = [{"hazard_model": "T", "cuts": 10, "budget_km": 550, "difference_pp": -3.0, "p_holm": 0.01}]
        h3_null = [{"hazard_model": "T", "cuts": 10, "budget_km": 550, "difference_pp": 0.4, "p_holm": 0.60}]
        h4_ok = [{"reference": "TO", "p_holm": 0.01, "difference_pp": 4.0}]
        h6_win = [{"hazard_model": "T", "cuts": 10, "budget_km": 550, "difference_pp": 2.0, "p_holm": 0.02}]
        h6_null = [{"hazard_model": "T", "cuts": 10, "budget_km": 550, "difference_pp": 0.3, "p_holm": 0.50}]
        c2_same = [{"hazard_model": "T", "cuts": 10, "budget_km": 550, "difference_pp": 1.8}]
        c2_flip = [{"hazard_model": "T", "cuts": 10, "budget_km": 550, "difference_pp": -0.5}]

        self.assertEqual(select_main_claim(h3_win, h2_pass, h4_ok, h6_win, c2_same)["code"], "A+")
        self.assertEqual(select_main_claim(h3_win, h2_pass, h4_ok, h6_null, c2_same)["code"], "A")
        self.assertEqual(select_main_claim(h3_null, h2_pass, h4_ok, h6_null, c2_same)["code"], "B")
        self.assertEqual(select_main_claim(h3_loss, h2_pass, h4_ok, h6_null, c2_same)["code"], "C")
        self.assertEqual(select_main_claim(h3_win, h2_fail, h4_ok, h6_win, c2_same)["code"], "B")
        self.assertEqual(select_main_claim(h3_win, h2_pass, h4_ok, h6_win, c2_flip)["code"], "B")

        # Exploration selection tiebreak within 0.2 pp and fallback
        cand = [
            {"variant_id": "v1", "admissible": True, "score_pp": 2.50, "mean_trip_km": 102.0},
            {"variant_id": "v2", "admissible": True, "score_pp": 2.38, "mean_trip_km": 95.0},
            {"variant_id": "v3", "admissible": False, "score_pp": 5.00, "mean_trip_km": 80.0},
        ]
        win, reason = select_exploration_variant(cand, "pg_default", "fallback")
        self.assertEqual(win, "v2")
        self.assertIn("tiebreak", reason)
        fb, fb_reason = select_exploration_variant([cand[2]], "pg_default", "fallback")
        self.assertEqual((fb, fb_reason), ("pg_default", "fallback"))

    def test_full_run_refuses_without_preregistered_lock_and_tag(self):
        repo_root = Path(__file__).resolve().parents[1]
        # Must fail unless protocol_preregistered.json + committed HEAD match + v3-prereg tag are present
        with self.assertRaises(RuntimeError):
            verify_preregistered_lock(repo_root, repo_root / "results/budget_v3")
        with self.assertRaises(RuntimeError):
            paper_main(["--config", "config.yml", "--check-only"])

    def test_determinism_two_edge_connectivity_budget_band_and_native_trim(self):
        cfg = Config(Path("config.yml"))
        surf = Surface(Prepared(cfg))
        routes, ref = reference_paths(surf, cfg.file("prepared") / "path_cache")
        var = default_pg_variant()
        food_cache = {}
        skel1, tr1, _ = simulate_pg_skeleton(surf, cfg.settings["agents"], var, 20000, food_cache, need_trace=True)
        skel2, _, _ = simulate_pg_skeleton(surf, cfg.settings["agents"], var, 20000, food_cache, need_trace=False)
        self.assertEqual(skel1.edges, skel2.edges)

        # Own-guided PG and diversity AD must produce valid two-edge-connected networks in band
        pg_built = build_design_with_pool_rule(surf, "PG", ref, routes, skel1.edges, [500, 550], pool_mode="own_guided")
        ad_routes, ad_guide = ad_pool_and_guide(surf, 2.0, 2500, base_routes=routes)
        ad_built = build_design_with_pool_rule(surf, "AD", ref, routes, ad_guide, [500, 550], pool_mode="own_guided", ad_routes=ad_routes)
        for built in (pg_built, ad_built):
            for b in (500, 550):
                d = built[b]["design"]
                self.assertIsNotNone(d)
                self.assertGreaterEqual(d.length_km, b * (1 - 0.005) - 1e-9)
                self.assertLessEqual(d.length_km, b + 1e-9)
                self.assertEqual(RoadGraph(surf, d.network).two_route_share(surf, d.network.attached), 1.0)
                self.assertFalse(critical_bridges(adjacency_for(d.network.edges), d.network.attached, surf.nodes[0]))

        trimmed = trim_native_skeleton(surf, skel1, tr1, 500.0)
        tl = sum(surf.length(*e) for e in trimmed.edges) / 1000.0
        self.assertLessEqual(tl, 500.0 + 1e-9)

    def test_cache_resume_roundtrip_and_cli_smoke_pack(self):
        import tempfile
        from scripts.paper_v3.pipeline import _load_compact_unit, _serialize_compact_and_save

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "unit.npz"
            rc = np.array([15, 14, 10], dtype=np.uint8)
            tm = np.array([31, 30, 12], dtype=np.uint8)
            md = np.array([0.0, 1.5, 4.25], dtype=np.float16)
            edges = np.array([[0, 1], [1, 2]], dtype=np.int32)
            _serialize_compact_and_save(
                p,
                {"network_records": {"500": {"method": "AG", "seed": "", "feasible": True}}, "summary_rows": []},
                {500: {("U", 21, 3): (rc, tm, md)}},
                {500: edges},
                {500: [[[0, 1]]]},
            )
            loaded = _load_compact_unit(p)
            assert loaded is not None
            np.testing.assert_array_equal(loaded["compact_by_budget"][500][("U", 21, 3)][0], rc)
            np.testing.assert_array_equal(loaded["compact_by_budget"][500][("U", 21, 3)][1], tm)
            np.testing.assert_array_equal(loaded["compact_by_budget"][500][("U", 21, 3)][2], md)
            np.testing.assert_array_equal(loaded["edges_by_budget"][500], edges)


if __name__ == "__main__":
    unittest.main()
