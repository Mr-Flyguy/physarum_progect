"""Unit tests for paper_v5: Tero flux conservation/convergence, S1-S3 sampling, verdicts, geometry, and lock."""

from __future__ import annotations

from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
from rasterio import Affine

from lunar.network import Surface, edge
from scripts.paper_v5.helpers import (
    assert_v5_summary_matches_csv,
    compute_geometry_v5,
    s1_pool_and_probs,
    sample_s1_near_station_centres,
    sample_s2_clustered_centres,
    sample_s3_elongated_centres,
    select_tero_variants,
    station_distance_map,
    write_csv_rows,
)
from scripts.paper_v5.protocol_v5 import (
    TERO_FALLBACK,
    TERO_STRIDE_CELLS,
    build_protocol_v5_dict,
    build_tero_grid,
    verify_v5_protocol_lock,
    verify_v5_seed_disjointness,
)
from scripts.paper_v5.tero import (
    build_tero_coarse_graph,
    build_tero_solver_cache,
    extract_tero_guide_edges,
    run_tero_dynamics,
)


def _make_toy_surface(shape=(36, 36), cell=500.0):
    h, w = shape
    nodes = [
        4 * w + 4,
        4 * w + (w - 5),
        (h - 5) * w + (w - 5),
        (h - 5) * w + 4,
        (h // 2) * w + 6,
        (h // 2) * w + (w - 7),
    ]
    names = ["B", "C", "V1", "A", "M", "V2"]
    weights = [0.0, 1.5, 1.0, 1.5, 1.0, 1.0]
    terminals = [dict(id=nm, row=u // w, col=u % w, weight=wt) for nm, u, wt in zip(names, nodes, weights)]
    blocked = np.zeros(shape, dtype=np.uint8)
    cost = 1.0 + np.linspace(0.0, 1.0, h * w, dtype=np.float32).reshape(shape)
    rock = np.linspace(0.05, 0.85, h * w, dtype=np.float32).reshape(shape)
    arrays = {
        "blocked": blocked,
        "cost": cost,
        "rock_fraction": rock,
        "dem_m": np.zeros(shape, dtype=np.float32),
        "slope_deg": np.zeros(shape, dtype=np.float32),
    }
    affine = Affine(cell, 0.0, 0.0, 0.0, -cell, float(h * cell))
    return Surface(SimpleNamespace(arrays=arrays, terminals=terminals, affine=affine))


class PaperV5Tests(unittest.TestCase):
    def test_tero_flux_conservation_and_convergence_small_graph(self):
        # Small 4-node diamond + cross-link graph with 2 stations (node 0=source/ground, node 3=sink)
        # Edge lengths: 0-1 (1.0), 1-3 (1.0) shorter than 0-2 (3.0), 2-3 (3.0)
        u = np.array([0, 1, 0, 2, 1], dtype=np.int32)
        v = np.array([1, 3, 2, 3, 2], dtype=np.int32)
        L = np.array([1.0, 1.0, 3.0, 3.0, 1.5], dtype=np.float64)
        graph = build_tero_solver_cache({
            "stride": 1,
            "n_nodes": 4,
            "n_edges": 5,
            "node_rc": np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.int32),
            "station_nodes": np.array([0, 3], dtype=np.int32),
            "u": u,
            "v": v,
            "L": L,
            "fine_segments": [[(0, 1)], [(1, 3)], [(0, 2)], [(2, 3)], [(1, 2)]],
        })
        D, steps_run, conv, Q = run_tero_dynamics(graph, mu=1.5, I0=1.0, seed=42, steps=1500, dt=0.05, tol=1e-5)
        self.assertTrue(conv, f"Tero small graph should converge cleanly (steps={steps_run})")
        # Conservation of Kirchhoff flow: internal intermediate nodes 1 & 2 have net flux ~ 0, |Q| at terminal is 1.0
        div = np.zeros(4, dtype=np.float64)
        for idx, (a, b) in enumerate(zip(u.tolist(), v.tolist())):
            div[a] += Q[idx]
            div[b] -= Q[idx]
        self.assertAlmostEqual(abs(div[0]), 1.0, places=9)
        self.assertAlmostEqual(abs(div[3]), 1.0, places=9)
        self.assertAlmostEqual(div[1], 0.0, places=9)
        self.assertAlmostEqual(div[2], 0.0, places=9)
        # Shorter branch (0-1-3) retains high D (~0.5), longer branch (0-2-3) decays near 0
        self.assertGreater(D[0], 0.4)
        self.assertGreater(D[1], 0.4)
        self.assertLess(D[2], 5e-4)
        self.assertLess(D[3], 5e-4)

    def test_tero_rasterized_edges_match_surface_format(self):
        surf = _make_toy_surface((30, 30), cell=500.0)
        graph = build_tero_coarse_graph(surf, stride=5, max_nodes=200)
        D, _, _, _ = run_tero_dynamics(graph, mu=1.0, I0=1.0, seed=20000, steps=50, dt=0.05, tol=1e-6)
        ge = extract_tero_guide_edges(graph, D, d_th=0.01)
        self.assertTrue(len(ge) > 0)
        for a, b in ge:
            self.assertLess(a, b)
            self.assertTrue(surf.valid(a, b))

    def test_s1_s2_s3_hazard_sampling_and_station_protection(self):
        surf = _make_toy_surface((40, 40), cell=1000.0)
        d_st = station_distance_map(surf)
        # Check S1 protects every terminal square for side=21 (half=10)
        pool, _ = s1_pool_and_probs(surf, lambda_m=2500.0, square_side=21, d_st_m=d_st)
        c1 = sample_s1_near_station_centres(surf, lambda_m=2500.0, square_side=21, trials=25, max_k=10, seed=51002, d_st_m=d_st)
        self.assertEqual(c1.shape, (25, 10))
        for cell in c1.ravel().tolist():
            r, c = divmod(int(cell), surf.w)
            self.assertLessEqual(float(d_st[r, c]), 6.0 * 2500.0 + 1e-6)
            for t in surf.terminals:
                self.assertGreater(max(abs(r - int(t["row"])), abs(c - int(t["col"]))), 10)
        # Pool membership check
        self.assertTrue(np.isin(c1, pool).all())

        # Check S2 clustered ordering and map bounds
        c2 = sample_s2_clustered_centres(surf, "U", trials=20, max_events=3, seed=52001)
        self.assertEqual(c2.shape, (20, 9))
        self.assertTrue((c2 >= 0).all() and (c2 < surf.size).all())

        # Check S3 elongated ordering and map bounds
        c3 = sample_s3_elongated_centres(surf, "T", trials=20, max_events=3, seed=53002)
        self.assertEqual(c3.shape, (20, 18))
        self.assertTrue((c3 >= 0).all() and (c3 < surf.size).all())

    def test_selection_fallback_geometry_and_csv_assert(self):
        rows_none = [
            {"arm_type": "TR", "variant_id": "tr_mu1_i1_d0.1", "score5_pp": 2.0, "score20_pp": 1.0, "mean_trip_km": 95.0, "admissible": False},
        ]
        sel = select_tero_variants(rows_none)
        self.assertEqual(sel["role_to_variant"]["TR_sel"], TERO_FALLBACK["variant_id"])
        self.assertEqual(sel["role_to_variant"]["TR_bal"], TERO_FALLBACK["variant_id"])
        self.assertTrue(sel["coincident_tr_sel_tr_bal"])

        surf = _make_toy_surface((24, 24), cell=1000.0)
        geom = compute_geometry_v5(surf)
        self.assertAlmostEqual(geom["d5_inside_hull_share"] + geom["d5_in_5km_belt_share"], 1.0, places=10)
        self.assertGreater(geom["hull_polygon_area_km2"], 0.0)
        self.assertGreaterEqual(geom["station_max_geodesic_weighted_km"], geom["station_max_euclidean_km"] - 1e-6)
        self.assertLess(geom["station_max_geodesic_weighted_km"], 500.0)

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "tests_v5.csv"
            cols = [
                "family", "part", "arm", "variant_id", "control", "scenario_or_zone", "model_or_param",
                "square_side_cells", "k", "budget_km", "metric", "pg_or_tr_mean", "control_mean",
                "difference_pp", "lower_95_pp", "upper_95_pp", "lower_90_pp", "upper_90_pp",
                "ci_95", "p_value", "p_holm", "significant_05", "non_inferior", "rel_loss_reduction", "trials", "seeds",
            ]
            trows = [
                {"family": "S1_PG_v3", "part": "S", "arm": "PG_v3", "variant_id": "v", "control": "AG", "scenario_or_zone": "S1", "model_or_param": "L1000", "square_side_cells": 7, "k": 3, "budget_km": 500, "metric": "reachable_share", "pg_or_tr_mean": 0.9, "control_mean": 0.8, "difference_pp": 10.0, "lower_95_pp": 5.0, "upper_95_pp": 15.0, "lower_90_pp": 6.0, "upper_90_pp": 14.0, "ci_95": "[+5, +15]", "p_value": 0.001, "p_holm": 0.01, "significant_05": True, "non_inferior": "", "rel_loss_reduction": 0.5, "trials": 64, "seeds": 2},
                {"family": "DESC_S", "part": "S", "arm": "PG_default", "variant_id": "d", "control": "AG", "scenario_or_zone": "S1", "model_or_param": "L1000", "square_side_cells": 7, "k": 3, "budget_km": 500, "metric": "reachable_share", "pg_or_tr_mean": 0.85, "control_mean": 0.8, "difference_pp": 5.0, "lower_95_pp": -1.0, "upper_95_pp": 11.0, "lower_90_pp": 0.0, "upper_90_pp": 10.0, "ci_95": "[-1, +11]", "p_value": 0.1, "p_holm": "", "significant_05": "", "non_inferior": "", "rel_loss_reduction": 0.25, "trials": 64, "seeds": 2},
            ]
            write_csv_rows(p, cols, trows)
            good_sum = {"part_s_families": {"S1_PG_v3": {"sig_total": 1}}, "part_t_families": {}}
            assert_v5_summary_matches_csv(p, good_sum)
            bad_sum = {"part_s_families": {"S1_PG_v3": {"sig_total": 2}}, "part_t_families": {}}
            with self.assertRaises(AssertionError):
                assert_v5_summary_matches_csv(p, bad_sum)

    def test_protocol_v5_and_lock(self):
        verify_v5_seed_disjointness(smoke=True)
        self.assertEqual(len(build_tero_grid(smoke=False)), 12)
        self.assertEqual(len(build_tero_grid(smoke=True)), 2)
        if Path("prepared/surface.npz").is_file() and Path("config.yml").is_file():
            proto = build_protocol_v5_dict()
            self.assertEqual(proto["part_t"]["coarse_grid"]["stride_cells"], TERO_STRIDE_CELLS)
            self.assertLessEqual(proto["part_t"]["coarse_grid"]["connected_nodes"], 15000)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            p = root / "scripts/paper_v5/protocol_v5.json"
            p.parent.mkdir(parents=True)
            p.write_bytes(b'{"schema_version": 5}\n')
            subprocess.run(["git", "init"], cwd=tmp, check=True, capture_output=True)
            subprocess.run(["git", "config", "user.email", "t@t.local"], cwd=tmp, check=True)
            subprocess.run(["git", "config", "user.name", "t"], cwd=tmp, check=True)
            subprocess.run(["git", "add", "."], cwd=tmp, check=True)
            subprocess.run(["git", "commit", "-m", "init"], cwd=tmp, check=True, capture_output=True)
            with self.assertRaises(RuntimeError):
                verify_v5_protocol_lock(root, smoke=False)
            subprocess.run(["git", "tag", "v5-prereg"], cwd=tmp, check=True)
            p.write_bytes(b'{"schema_version": 5}\r\n')
            info = verify_v5_protocol_lock(root, smoke=False)
            self.assertEqual(info["git_tag"], "v5-prereg")


if __name__ == "__main__":
    unittest.main()
