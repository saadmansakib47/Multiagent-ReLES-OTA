"""
tests/test_statistical_battery.py — Unit tests for tools/statistical_battery.py
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tools.statistical_battery import (
    analyze_action_divergence,
    bootstrap_ci,
    clopper_pearson_ci,
    compare_pair,
    compute_iqm,
    holm_bonferroni,
    run_battery,
    welch_tost,
)


class TestStatisticalBattery(unittest.TestCase):
    def test_iqm_ignores_outliers(self):
        # 8 values: middle 4 (25%-75%) are [10, 10, 10, 10], extremes are -100 and 100
        vals = [-100.0, -50.0, 10.0, 10.0, 10.0, 10.0, 50.0, 100.0]
        self.assertAlmostEqual(compute_iqm(vals), 10.0, places=6)

    def test_bootstrap_ci_brackets_estimate(self):
        vals = [10.0, 12.0, 14.0, 16.0, 18.0, 20.0]
        lo, hi = bootstrap_ci(vals, n_boot=2000, seed=0)
        self.assertLess(lo, 15.0)
        self.assertGreater(hi, 15.0)

    def test_clopper_pearson_known_bounds(self):
        # Reviewer #2 cited: 0/5 -> upper bound ~ 52.2%; 1/5 -> [0.5%, 71.6%]
        lo0, hi0 = clopper_pearson_ci(0, 5)
        self.assertEqual(lo0, 0.0)
        self.assertAlmostEqual(hi0, 0.5218, places=3)

        lo1, hi1 = clopper_pearson_ci(1, 5)
        self.assertAlmostEqual(lo1, 0.00505, places=4)
        self.assertAlmostEqual(hi1, 0.7164, places=3)

        lo_all, hi_all = clopper_pearson_ci(5, 5)
        self.assertEqual(hi_all, 1.0)
        self.assertGreater(lo_all, 0.45)

    def test_tost_equivalence_vs_difference(self):
        # Clearly equivalent within +-1.0
        a = [16.70, 16.72, 16.71, 16.69, 16.73, 16.71, 16.70, 16.72, 16.71, 16.70]
        b = [16.71, 16.70, 16.72, 16.71, 16.69, 16.70, 16.71, 16.72, 16.70, 16.71]
        res_eq = welch_tost(a, b, eq_margin=1.0)
        self.assertTrue(res_eq["equivalent"])
        self.assertLess(res_eq["p_tost"], 0.001)

        # Clearly non-equivalent (diff = 5.0 >> margin 1.0)
        c = [11.7 + 0.05 * i for i in range(10)]
        res_neq = welch_tost(a, c, eq_margin=1.0)
        self.assertFalse(res_neq["equivalent"])
        self.assertGreater(res_neq["p_tost"], 0.9)

    def test_holm_bonferroni_monotonic_and_capped(self):
        adj = holm_bonferroni([0.04, 0.005, 0.20])
        self.assertAlmostEqual(adj[1], 0.015, places=6)   # 0.005 * 3
        self.assertAlmostEqual(adj[0], 0.080, places=6)   # 0.04 * 2
        self.assertAlmostEqual(adj[2], 0.200, places=6)   # 0.20 * 1

    def test_action_divergence_detects_specialization(self):
        entry = {
            "mean_proportions": {
                "engine": {"copy": 0.1, "modify": 0.1, "mb": 0.8},
                "infotainment": {"copy": 0.8, "modify": 0.1, "mb": 0.1},
            },
            "per_seed": [
                {
                    "engine": {"counts": [10, 10, 80]},
                    "infotainment": {"counts": [80, 10, 10]},
                }
            ],
        }
        div = analyze_action_divergence(entry)
        self.assertLess(div["p_chi2"], 1e-10)
        self.assertGreater(div["max_jsd"], 0.3)

    def test_end_to_end_run_battery_on_temp_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            ret_p = tdir / "returns.json"
            act_p = tdir / "actions.json"
            out_p = tdir / "report.json"
            tex_p = tdir / "table.tex"

            ret_p.write_text(json.dumps({
                "FP3O_balanced_8_Safety_True": [15.0 + 0.1 * i for i in range(10)],
                "IPPO_balanced_8_Safety_True": [14.9 + 0.1 * i for i in range(10)],
            }))
            act_p.write_text(json.dumps({
                "FP3O_balanced_8_Safety_True": {
                    "mean_proportions": {
                        "engine": {"copy": 0.2, "modify": 0.2, "mb": 0.6},
                        "infotainment": {"copy": 0.7, "modify": 0.2, "mb": 0.1},
                    },
                    "per_seed": [
                        {
                            "engine": {"counts": [20, 20, 60]},
                            "infotainment": {"counts": [70, 20, 10]},
                        }
                    ],
                }
            }))

            rep = run_battery(ret_p, act_p, out_path=out_p, latex_out=tex_p, n_boot=500)
            self.assertTrue(out_p.exists())
            self.assertTrue(tex_p.exists())
            self.assertEqual(len(rep["comparisons"]), 1)
            self.assertIn("p_welch_holm", rep["comparisons"][0])


if __name__ == "__main__":
    unittest.main(verbosity=2)
