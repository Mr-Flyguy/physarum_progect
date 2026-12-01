"""Unit tests for paper_v4 radius pools, out-of-reach/exposure, selection, F2 verdicts, CSV typing, and lock."""

from __future__ import annotations

from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
from rasterio import Affine

from lunar.network import Network, Surface, station_hull_distance
from lunar.resilience import RoadGraph
from scripts.paper_v3.hazards import centre_pool_and_probs, hazard_hit_map
from scripts.paper_v4.helpers import (
    assert_radius5_matches_v3,
    assert_test_summary_matches_csv,
    centre_pool_and_probs_radius,
    compute_exposure_metrics,
    evaluate_stage_b_hypotheses,
    hazard_hit_map_radius,
    out_of_reach_share,
    read_csv_typed,
    select_v4_variants,
    write_csv_rows,
)
from scripts.paper_v4.protocol_v4 import (
    build_protocol_v4_dict,
    sha256_lf_bytes,
    stage_a_variants,
    verify_v4_protocol_lock,
    verify_v4_seed_disjointness,
)


def _make_toy_surface(shape=(14, 14), cell=1000.0):
    h, w = shape
    nodes = [2 * w + 2, 2 * w + (w - 3), (h - 3) * w + (w - 3), (h - 3) * w + 2]
    terminals = [
        dict(id=name, row=u // w, col=u % w, weight=wt)
        for name, u, wt in zip(["B", "C", "V1", "A"], nodes, [2.0, 1.5, 1.0, 1.5])
    ]
    blocked = np.zeros(shape, dtype=np.uint8)
    cost = 1.0 + np.linspace(0.1, 1.5, h * w, dtype=np.float32).reshape(shape)
    rock = np.linspace(0.05, 0.9, h * w, dtype=np.float32).reshape(shape)
    arrays = {
        "blocked": blocked,
        "cost": cost,
        "rock_fraction": rock,
        "dem_m": np.zeros(shape, dtype=np.float32),
        "slope_deg": np.zeros(shape, dtype=np.float32),
    }
    affine = Affine(cell, 0.0, 0.0, 0.0, -cell, float(h * cell))
    return Surface(SimpleNamespace(arrays=arrays, terminals=terminals, affine=affine))


class PaperV4Tests(unittest.TestCase):
    def test_radius5_matches_v3_identically_on_toy_and_real(self):
        surf = _make_toy_surface((24, 24), cell=1000.0)
        hull_m = station_hull_distance(surf, surf.allowed)
        assert_radius5_matches_v3(surf, hull_m=hull_m)

        p5, pr5 = centre_pool_and_probs(surf, "T", hull_m=hull_m)
        p20, pr20 = centre_pool_and_probs_radius(surf, "T", 20000.0, hull_m=hull_m)
        self.assertGreaterEqual(p20.size, p5.size)
        self.assertAlmostEqual(float(pr20.sum()), 1.0, places=12)

        h5 = hazard_hit_map(surf, "R", 5, hull_m=hull_m)
        h5_v4 = hazard_hit_map_radius(surf, "R", 5000.0, 5, hull_m=hull_m)
        np.testing.assert_allclose(h5, h5_v4, rtol=0.0, atol=1e-15)

        if Path("prepared/surface.npz").is_file() and Path("config.yml").is_file():
            from lunar.surface import Config, Prepared
            from lunar.network import Surface

            real_surf = Surface(Prepared(Config(Path("config.yml"))))
            assert_radius5_matches_v3(real_surf)

    def test_seed_disjointness_and_protocol_v4(self):
        verify_v4_seed_disjointness(smoke=True)
        self.assertEqual(len(stage_a_variants(smoke=False)), 48)
        self.assertEqual(len(stage_a_variants(smoke=True)), 3)
        proto = build_protocol_v4_dict()
        self.assertEqual(proto["schema_version"], 4)
        self.assertEqual(proto["status"], "preregistered")
        self.assertIn("k_eq", proto["zones"])
        self.assertEqual(proto["zones"]["k_eq"]["3"], round(3 * proto["zones"]["A20_cells"] / proto["zones"]["A5_cells"]))
        self.assertEqual(proto["zones"]["k_eq"]["10"], round(10 * proto["zones"]["A20_cells"] / proto["zones"]["A5_cells"]))

    def test_out_of_reach_and_exposure_math(self):
        surf = _make_toy_surface((14, 14), cell=1000.0)
        hull_m = station_hull_distance(surf, surf.allowed)
        hull_flat = hull_m.ravel()
        # Pick one interior edge at hull_dist == 0 and one boundary edge far outside hull
        u0, v0 = 2 * 14 + 2, 2 * 14 + 3
        u1, v1 = 12 * 14 + 12, 12 * 14 + 13
        net = Network({(min(u0, v0), max(u0, v0)), (min(u1, v1), max(u1, v1))}, set(surf.nodes))
        # At small threshold, far edge exceeds thr; near edge stays inside
        share = out_of_reach_share(surf, net.edges, radius_m=0.0, buffer_m=2000.0, hull_flat=hull_flat)
        self.assertGreater(share, 0.3)
        self.assertLess(share, 0.7)
        # At huge threshold, zero length exceeds
        self.assertEqual(out_of_reach_share(surf, net.edges, radius_m=50000.0, buffer_m=2520.0, hull_flat=hull_flat), 0.0)

        roads = RoadGraph(surf, net)
        uniform_map = np.full(surf.shape, 0.25, dtype=np.float64)
        exp = compute_exposure_metrics(roads, uniform_map)
        self.assertAlmostEqual(exp["exposure"], 0.25 * exp["total_km"], places=10)
        self.assertAlmostEqual(exp["exposure_per_km"], 0.25, places=10)

    def test_admissibility_selection_tiebreak_and_dedup(self):
        rows = [
            {"arm_type": "PG", "variant_id": "pg_bad_oor", "score5_pp": 5.0, "score20_pp": 9.0, "mean_trip_km": 90.0, "admissible": False},
            {"arm_type": "PG", "variant_id": "pg_s500_m20k_f30k_n0.3_p0.6_r3000", "score5_pp": 3.0, "score20_pp": 2.0, "mean_trip_km": 96.0, "admissible": True},
            {"arm_type": "PG", "variant_id": "pg_default", "score5_pp": 0.5, "score20_pp": 1.9, "mean_trip_km": 92.0, "admissible": True},
            {"arm_type": "PG", "variant_id": "pg_bal_win", "score5_pp": 2.9, "score20_pp": 2.85, "mean_trip_km": 93.0, "admissible": True},
        ]
        sel = select_v4_variants(rows)
        # PG_sel should pick pg_bal_win (best score20=2.85; pg_default=1.9 outside 0.2 pp band)
        self.assertEqual(sel["role_to_variant"]["PG_sel"], "pg_bal_win")
        # PG_bal should pick pg_bal_win too (min=2.85 vs pg_v3 min=2.0)
        self.assertEqual(sel["role_to_variant"]["PG_bal"], "pg_bal_win")
        self.assertEqual(sel["role_to_variant"]["PG_v3"], "pg_s500_m20k_f30k_n0.3_p0.6_r3000")
        self.assertEqual(sel["role_to_variant"]["PG_default"], "pg_default")
        self.assertEqual(len(sel["unique_variant_ids"]), 3)
        self.assertIn(["PG_sel", "PG_bal"], sel["coincident_arms"])

        # No admissible -> fallback pg_default
        rows_none = [{**r, "admissible": False} for r in rows]
        sel_none = select_v4_variants(rows_none)
        self.assertEqual(sel_none["role_to_variant"]["PG_sel"], "pg_default")
        self.assertEqual(sel_none["selected"]["PG_sel"]["reason"], "fallback_no_admissible")

    def test_f2_verdict_and_bootstrap_csv_assert(self):
        # Construct compact matrices over 10 seeds x 120 trials cleanly separating signals
        trials = 120
        seeds = 10
        zero_tm = np.zeros(trials, dtype=np.uint8)
        zero_md = np.full(trials, np.nan, dtype=np.float16)

        ag_rc = np.full(trials, 10, dtype=np.uint8)
        high_rc = np.full(trials, 14, dtype=np.uint8)  # +26.7 pp gain
        eq_rc = np.full(trials, 10, dtype=np.uint8)    # 0 pp (passes NI > -2 pp)

        compact_by_key = {}
        for b in (500, 550):
            for mod in ("U", "T", "R"):
                for k in (3, 8, 10, 26):
                    compact_by_key[("AG", b, "D20", mod, k)] = [(ag_rc, zero_tm, zero_md)]
                    compact_by_key[("pg_v3", b, "D20", mod, k)] = [(eq_rc, zero_tm, zero_md) for _ in range(seeds)]
                    compact_by_key[("pg_default", b, "D20", mod, k)] = [(eq_rc, zero_tm, zero_md) for _ in range(seeds)]
                    compact_by_key[("pg_bal", b, "D20", mod, k)] = [(eq_rc, zero_tm, zero_md) for _ in range(seeds)]
                for k in (3, 10):
                    compact_by_key[("AG", b, "D5", mod, k)] = [(ag_rc, zero_tm, zero_md)]
                    compact_by_key[("pg_v3", b, "D5", mod, k)] = [(eq_rc, zero_tm, zero_md) for _ in range(seeds)]
                    compact_by_key[("pg_default", b, "D5", mod, k)] = [(eq_rc, zero_tm, zero_md) for _ in range(seeds)]
                    # Half of D5 cells get strong positive boost, half equal (6/12 sig pos -> "подтверждён")
                    rc_bal = high_rc if k == 10 else eq_rc
                    compact_by_key[("pg_bal", b, "D5", mod, k)] = [(rc_bal, zero_tm, zero_md) for _ in range(seeds)]

        role_map = {"PG_sel": "pg_bal", "PG_bal": "pg_bal", "PG_v3": "pg_v3", "PG_default": "pg_default"}
        rows, summary = evaluate_stage_b_hypotheses(
            compact_by_key, role_map, (8, 26), draws=800, include_descriptive=False
        )
        self.assertEqual(summary["F2a"]["non_inferior_pass"], 12)
        self.assertEqual(summary["F2b"]["sig_pos"], 6)
        self.assertEqual(summary["F2_verdict"], "подтверждён")

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "confirm_v4_tests.csv"
            cols = [
                "family", "arm", "variant_id", "control", "zone", "model", "k", "budget_km",
                "pg_mean", "control_mean", "difference_pp", "lower_95_pp", "upper_95_pp",
                "lower_90_pp", "upper_90_pp", "ci_95", "p_value", "p_holm",
                "significant_05", "non_inferior", "rel_loss_reduction", "trials", "pg_seeds",
            ]
            write_csv_rows(p, cols, rows)
            assert_test_summary_matches_csv(p, summary)
            # Corrupt summary and verify assert fails cleanly
            bad = dict(summary, F1={**summary["F1"], "sig_total": 99})
            with self.assertRaises(AssertionError):
                assert_test_summary_matches_csv(p, bad)

    def test_crlf_lf_hash_and_lock(self):
        self.assertEqual(sha256_lf_bytes(b'{"k": 1}\r\n'), sha256_lf_bytes(b'{"k": 1}\n'))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            p = root / "scripts/paper_v4/protocol_v4.json"
            p.parent.mkdir(parents=True)
            p.write_bytes(b'{"schema_version": 4, "smoke": {}}\n')
            subprocess.run(["git", "init"], cwd=tmp, check=True, capture_output=True)
            subprocess.run(["git", "config", "user.email", "t@t.local"], cwd=tmp, check=True)
            subprocess.run(["git", "config", "user.name", "t"], cwd=tmp, check=True)
            subprocess.run(["git", "add", "."], cwd=tmp, check=True)
            subprocess.run(["git", "commit", "-m", "init"], cwd=tmp, check=True, capture_output=True)

            # Untagging must fail non-smoke check
            with self.assertRaises(RuntimeError):
                verify_v4_protocol_lock(root, smoke=False)

            subprocess.run(["git", "tag", "v4-prereg"], cwd=tmp, check=True)
            # Even if disk has CRLF vs HEAD LF, check passes identically
            p.write_bytes(b'{"schema_version": 4, "smoke": {}}\r\n')
            info = verify_v4_protocol_lock(root, smoke=False)
            self.assertEqual(info["git_tag"], "v4-prereg")

            # Content modification must raise
            p.write_bytes(b'{"schema_version": 5, "smoke": {}}\n')
            with self.assertRaises(RuntimeError):
                verify_v4_protocol_lock(root, smoke=False)


if __name__ == "__main__":
    unittest.main()
