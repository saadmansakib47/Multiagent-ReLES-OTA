"""
tests/test_website.py — Automated validation & HTTP smoke test for website/
"""

import functools
import http.server
import json
import socketserver
import sys
import tempfile
import threading
import unittest
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tools.export_website_data import export_summary


class TestWebsite(unittest.TestCase):
    def test_required_files_exist(self):
        for rel in ("website/index.html", "website/style.css", "website/app.js", "website/data/summary.json"):
            p = ROOT / rel
            self.assertTrue(p.exists(), f"Missing {rel}")
            self.assertGreater(p.stat().st_size, 0, f"Empty {rel}")

    def test_summary_json_schema(self):
        data = json.loads((ROOT / "website/data/summary.json").read_text(encoding="utf-8"))
        self.assertIn("total_planned", data)
        self.assertIn("runs", data)
        self.assertIn("action_distributions", data)
        for r in data["runs"]:
            for key in ("run_index", "algorithm", "fleet_preset", "mean_return", "ci_95", "shield_rate", "status"):
                self.assertIn(key, r)
        for name, entry in data["action_distributions"].items():
            for ecu_type, props in entry.get("mean_proportions", {}).items():
                total = props["copy"] + props["modify"] + props["mb"]
                self.assertAlmostEqual(total, 1.0, places=2, msg=f"{name}/{ecu_type} sum={total}")

    def test_export_summary_on_temp_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            reg_p = tdir / "reg.json"
            act_p = tdir / "act.json"
            out_p = tdir / "summary.json"
            reg_p.write_text(json.dumps([
                {
                    "run_id": 49,
                    "algorithm": "FP3O_COUPLED",
                    "fleet_preset": "balanced_4",
                    "n_agents": 4,
                    "type_conditioning": True,
                    "agent_id_conditioning": False,
                    "coupled_channel": True,
                    "safety": True,
                    "mean_return": -50.0,
                    "ci_95": 10.0,
                    "mean_payload_cost": 70000.0,
                    "shield_rate": 0.1,
                }
            ]))
            act_p.write_text(json.dumps({
                "FP3O_balanced_4_Coupled_Safety_True": {
                    "mean_proportions": {"engine": {"copy": 0.2, "modify": 0.3, "mb": 0.5}}
                }
            }))
            res = export_summary(reg_p, act_p, tdir / "missing_stats.json", out_p)
            self.assertEqual(res["completed_count"], 1)
            self.assertTrue(out_p.exists())

    def test_local_http_serving(self):
        handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(ROOT / "website"))
        with socketserver.TCPServer(("127.0.0.1", 0), handler) as httpd:
            port = httpd.server_address[1]
            thread = threading.Thread(target=httpd.serve_forever, daemon=True)
            thread.start()
            try:
                for path in ("/", "/style.css", "/app.js", "/data/summary.json"):
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=5) as resp:
                        self.assertEqual(resp.status, 200)
                        self.assertGreater(len(resp.read()), 0)
            finally:
                httpd.shutdown()


if __name__ == "__main__":
    unittest.main(verbosity=2)
