"""
tools/export_website_data.py — Sync Stage B/C JSON results into website/data/summary.json
=========================================================================================
Reads:
  - results/training_registry.json   (Stage B runs, run_id >= 49)
  - results/action_distributions.json (REV-10 per-ECU-type op frequencies)
  - results/statistical_report.json   (optional REV-07 IQM / TOST / chi2 / JSD)

Writes:
  - website/data/summary.json

Usage:
    python tools/export_website_data.py
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Dict, List


def _classify_batch(preset: str, type_cond: bool, agent_id: bool, safety: bool) -> str:
    if not safety:
        return "b3_ablation"
    if preset in ("safety_heavy_8", "infotainment_heavy_8"):
        return "b3_ablation"
    if preset in ("balanced_8", "balanced_12"):
        return "b2_scaled"
    if type_cond and not agent_id:
        return "b1_type_on"
    if not type_cond and not agent_id:
        return "b1_blind"
    if not type_cond and agent_id:
        return "b1_id_only"
    return "b1_both"


def _clean_algo(raw_alg: str) -> str:
    base = raw_alg.split("_BLIND")[0].split("_AGENTID")[0].split("_COUPLED")[0]
    mapping = {
        "FP3O": "FP3O",
        "MAPPO": "MAPPO",
        "IPPO": "IPPO",
        "SEPS": "SePS",
        "UNSHARED_IPPO": "Unshared IPPO",
    }
    return mapping.get(base, base)


def _entry_key(r: dict) -> str:
    raw = r["algorithm"].split("_BLIND")[0].split("_AGENTID")[0].split("_COUPLED")[0]
    preset = r.get("fleet_preset") or f"balanced_{r.get('n_agents', 4)}"
    id_s = "_AgentID" if r.get("agent_id_conditioning") else ""
    t_s = "" if r.get("type_conditioning", True) else "_Blind"
    c_s = "_Coupled" if r.get("coupled_channel", True) else ""
    return f"{raw}_{preset}{id_s}{t_s}{c_s}_Safety_{r.get('safety', True)}"


def export_summary(
    registry_path: Path = Path("results/training_registry.json"),
    actions_path: Path = Path("results/action_distributions.json"),
    stats_path: Path = Path("results/statistical_report.json"),
    out_path: Path = Path("website/data/summary.json"),
) -> dict:
    with open(registry_path, "r", encoding="utf-8") as f:
        reg = json.load(f)
    raw_runs: List[dict] = reg if isinstance(reg, list) else reg.get("runs", [])

    # Stage B runs start at run_id >= 49; deduplicate by entry_name keeping latest
    by_key: Dict[str, dict] = {}
    for r in raw_runs:
        if int(r.get("run_id", 0)) < 49:
            continue
        key = _entry_key(r)
        by_key[key] = r

    if stats_path.exists():
        with open(stats_path, "r", encoding="utf-8") as f:
            stats_data = json.load(f)
    else:
        stats_data = {}
    summaries = stats_data.get("summaries", {})
    action_div = stats_data.get("action_divergence", {})

    runs_out: List[dict] = []
    for idx, (key, r) in enumerate(sorted(by_key.items(), key=lambda kv: kv[1]["run_id"]), 1):
        preset = r.get("fleet_preset") or f"balanced_{r.get('n_agents', 4)}"
        type_c = bool(r.get("type_conditioning", True))
        id_c = bool(r.get("agent_id_conditioning", False))
        safety = bool(r.get("safety", True))
        stat_row = summaries.get(key, {})
        runs_out.append({
            "run_index": idx,
            "run_id": r["run_id"],
            "entry_name": key,
            "batch": _classify_batch(preset, type_c, id_c, safety),
            "algorithm": _clean_algo(r["algorithm"]),
            "fleet_preset": preset,
            "n_agents": r.get("n_agents", 4),
            "type_cond": type_c,
            "agent_id": id_c,
            "safety": safety,
            "mean_return": r["mean_return"],
            "ci_95": r["ci_95"],
            "iqm": stat_row.get("iqm"),
            "iqm_ci95": stat_row.get("iqm_ci95"),
            "collapse_rate": stat_row.get("collapse_rate"),
            "mean_payload_cost": r.get("mean_payload_cost"),
            "shield_rate": r.get("shield_rate", 0.0),
            "status": "DONE",
        })

    actions_out: Dict[str, dict] = {}
    if actions_path.exists():
        with open(actions_path, "r", encoding="utf-8") as f:
            raw_actions = json.load(f)
        for key, entry in raw_actions.items():
            if key == "FP3O_Coupled_Safety_True":
                continue  # pre-preset legacy key
            div = action_div.get(key, {})
            actions_out[key] = {
                "mean_proportions": entry.get("mean_proportions", {}),
                "chi2": div.get("chi2"),
                "p_chi2": div.get("p_chi2"),
                "max_jsd": div.get("max_jsd"),
            }

    payload = {
        "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "total_planned": 41,
        "completed_count": len(runs_out),
        "runs": runs_out,
        "action_distributions": actions_out,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return payload


if __name__ == "__main__":
    res = export_summary()
    print(f"Exported {res['completed_count']}/{res['total_planned']} Stage B runs -> website/data/summary.json")
