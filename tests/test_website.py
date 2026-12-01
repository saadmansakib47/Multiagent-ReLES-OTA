"""
tests/test_website.py — Automated validation, DOM contract & HTTP tests for website/
"""

import functools
import http.server
import json
import math
import socketserver
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from html.parser import HTMLParser
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WEBSITE_DIR = ROOT / "website"
sys.path.insert(0, str(ROOT))

from tools.export_website_data import export_summary


class _AssetAndIdParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids = set()
        self.local_assets = []
        self.links = []

    def handle_starttag(self, tag, attrs):
        attr_map = dict(attrs)
        if "id" in attr_map:
            self.ids.add(attr_map["id"])
        if tag == "link" and "href" in attr_map:
            self.local_assets.append(attr_map["href"])
        if tag == "script" and "src" in attr_map:
            self.local_assets.append(attr_map["src"])
        if tag == "a" and "href" in attr_map:
            self.links.append(attr_map["href"])


class _QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format, *args):
        return


class TestWebsite(unittest.TestCase):
    def test_required_files_exist_and_utf8(self):
        for rel in ("index.html", "style.css", "app.js", "data/summary.json", ".nojekyll"):
            p = WEBSITE_DIR / rel
            self.assertTrue(p.exists(), f"Missing website/{rel}")
            text = p.read_text(encoding="utf-8")
            if rel != ".nojekyll":
                self.assertGreater(len(text.strip()), 0, f"Empty website/{rel}")

    def test_html_dom_contract_and_assets(self):
        html = (WEBSITE_DIR / "index.html").read_text(encoding="utf-8")
        parser = _AssetAndIdParser()
        parser.feed(html)

        # Every local asset in <link> / <script> must exist inside website/
        for asset in parser.local_assets:
            if not asset.startswith(("http://", "https://")):
                self.assertTrue((WEBSITE_DIR / asset).exists(), f"Broken local asset: {asset}")

        # No fragile ../ relative links that break when website/ is deployed as root
        for href in parser.links:
            self.assertFalse(href.startswith(".."), f"Relative parent link breaks Pages root: {href}")
            self.assertTrue(
                href.startswith(("https://", "#")),
                f"Unexpected link scheme in index.html: {href}",
            )

        # Every DOM id queried by app.js must exist in index.html
        required_ids = {
            "batchTabs", "metricTabs", "chartArea", "resultsTable",
            "progressCount", "dataTimestamp", "copyBibtexBtn", "bibtexText",
            "explainerTabs", "explainerDiagram", "explainerCaption",
            "actionRunSelect", "actionChart", "actionStatsBadge",
        }
        missing = required_ids - parser.ids
        self.assertEqual(missing, set(), f"Missing DOM IDs expected by app.js: {missing}")

    def test_summary_json_schema_and_finite_numbers(self):
        data = json.loads((WEBSITE_DIR / "data/summary.json").read_text(encoding="utf-8"))
        for key in ("updated_at", "total_planned", "completed_count", "runs", "action_distributions"):
            self.assertIn(key, data)

        done_runs = [r for r in data["runs"] if r.get("status") == "DONE"]
        self.assertEqual(data["completed_count"], len(done_runs))

        seen_idx = set()
        for r in data["runs"]:
            self.assertNotIn(r["run_index"], seen_idx, f"Duplicate run_index: {r['run_index']}")
            seen_idx.add(r["run_index"])
            for field in ("mean_return", "ci_95", "mean_payload_cost", "shield_rate"):
                self.assertTrue(math.isfinite(float(r[field])), f"Non-finite {field} in run {r['run_index']}")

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
            ]), encoding="utf-8")
            act_p.write_text(json.dumps({
                "FP3O_balanced_4_Coupled_Safety_True": {
                    "mean_proportions": {"engine": {"copy": 0.2, "modify": 0.3, "mb": 0.5}}
                }
            }), encoding="utf-8")
            res = export_summary(reg_p, act_p, tdir / "missing_stats.json", out_p)
            self.assertEqual(res["completed_count"], 1)
            self.assertTrue(out_p.exists())

    def test_local_http_serving_and_404(self):
        handler = functools.partial(_QuietHandler, directory=str(WEBSITE_DIR))
        with socketserver.TCPServer(("127.0.0.1", 0), handler) as httpd:
            port = httpd.server_address[1]
            thread = threading.Thread(target=httpd.serve_forever, daemon=True)
            thread.start()
            try:
                expected_ct = {
                    "/": "text/html",
                    "/style.css": "text/css",
                    "/app.js": "javascript",
                    "/data/summary.json": "application/json",
                }
                for path, ct_sub in expected_ct.items():
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=5) as resp:
                        self.assertEqual(resp.status, 200)
                        self.assertIn(ct_sub, resp.headers.get("Content-Type", "").lower())
                        self.assertGreater(len(resp.read()), 0)

                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    urllib.request.urlopen(f"http://127.0.0.1:{port}/nonexistent_file.xyz", timeout=5)
                self.assertEqual(ctx.exception.code, 404)
            finally:
                httpd.shutdown()


if __name__ == "__main__":
    unittest.main(verbosity=2)
