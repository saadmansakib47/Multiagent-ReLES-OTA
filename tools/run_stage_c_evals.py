"""
tools/run_stage_c_evals.py — Stage C Evaluation-Only Suite (REV-01/03/08/11/12/16)
=================================================================================
Executes all post-training Stage C evaluations (0 training required):
  1. Heuristic baselines (random, sequential, greedy) across all 5 fleet presets.
  2. Zero-shot OOD fleet generalization (balanced_8 models -> safety_heavy_8 & infotainment_heavy_8).
  3. Unshielded crash-rate tally (REV-11) on saved balanced_4 Safety=False models.
  4. Exact vs. Monte Carlo Shapley variance & runtime benchmark (REV-12).

Saves: results/stage_c_evals.json
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from marl_ota.envs import MultiAgentOTAEnv
from tools.evaluate_marl import evaluate_heuristic_baseline, evaluate_trained_model


def run_heuristics() -> Dict[str, Dict[str, dict]]:
    presets = [
        ("balanced_4", 4),
        ("balanced_8", 8),
        ("balanced_12", 12),
        ("safety_heavy_8", 8),
        ("infotainment_heavy_8", 8),
    ]
    out: Dict[str, Dict[str, dict]] = {}
    for preset, n_ag in presets:
        out[preset] = {}
        for h in ("random", "sequential", "greedy"):
            res = evaluate_heuristic_baseline(
                heuristic=h,
                n_agents=n_ag,
                n_blocks=16,
                n_eval_episodes=20,
                safety=True,
                constrained_network_mode=True,
                coupled_channel=True,
                gateway_bw_mbps=25.0,
                fleet_preset=preset,
            )
            out[preset][h] = {
                "mean_return": round(res["mean_return"], 2),
                "std_return": round(res["std_return"], 2),
                "mean_payload_cost": round(res["mean_payload_cost"], 1),
                "shield_rate": round(res["mean_shield_rate"], 4),
            }
    return out


def run_zero_shot_ood() -> Dict[str, Dict[str, dict]]:
    algos = [("fp3o", "FP3O"), ("mappo", "MAPPO"), ("ippo", "IPPO"), ("seps", "SEPS")]
    targets = ["safety_heavy_8", "infotainment_heavy_8"]
    out: Dict[str, Dict[str, dict]] = {t: {} for t in targets}

    for target in targets:
        for algo_arg, algo_prefix in algos:
            exp_dir = ROOT / "results" / "marl_models" / f"{algo_prefix}_balanced_8_Coupled_Safety_True"
            rets, pays, shs = [], [], []
            for seed in range(10):
                seed_dir = exp_dir / f"seed_{seed}"
                if not seed_dir.exists():
                    continue
                res = evaluate_trained_model(
                    seed_dir=str(seed_dir),
                    algorithm=algo_arg,
                    n_agents=8,
                    n_blocks=16,
                    n_eval_episodes=20,
                    safety=True,
                    constrained_network_mode=True,
                    type_conditioning=True,
                    agent_id_conditioning=False,
                    coupled_channel=True,
                    gateway_bw_mbps=25.0,
                    fleet_preset=target,
                    verbose=False,
                )
                rets.append(res["mean_return"])
                pays.append(res["mean_payload_cost"])
                shs.append(res["mean_shield_rate"])
            if rets:
                out[target][algo_prefix] = {
                    "n_seeds": len(rets),
                    "mean_return": round(float(np.mean(rets)), 2),
                    "std_return": round(float(np.std(rets, ddof=1)), 2) if len(rets) > 1 else 0.0,
                    "mean_payload_cost": round(float(np.mean(pays)), 1),
                    "shield_rate": round(float(np.mean(shs)), 4),
                }
    return out


def run_unshielded_crash_tally() -> Dict[str, dict]:
    from stable_baselines3 import PPO

    algos = [("fp3o", "FP3O"), ("mappo", "MAPPO"), ("ippo", "IPPO")]
    out: Dict[str, dict] = {}
    for algo_arg, algo_prefix in algos:
        exp_dir = ROOT / "results" / "marl_models" / f"{algo_prefix}_balanced_4_Coupled_Safety_False"
        total_eps = 0
        crashed_eps = 0
        rets = []
        for seed in range(10):
            model_path = exp_dir / f"seed_{seed}" / f"{algo_arg}_bd_final.zip"
            if not model_path.exists():
                continue
            model = PPO.load(str(model_path), device="cpu")
            env = MultiAgentOTAEnv(
                n_agents=4,
                n_blocks=16,
                constrained_network_mode=True,
                stochastic_latency=True,
                safety_shield=False,
                type_conditioning=True,
                agent_id_conditioning=False,
                coupled_channel=True,
                gateway_bw_mbps=25.0,
                fleet_preset="balanced_4",
            )
            for ep in range(20):
                obs_dict, _ = env.reset(seed=1000 + ep)
                ep_ret = 0.0
                ep_crash = False
                while env.agents:
                    actions = {}
                    for ag in env.agents:
                        act, _ = model.predict(obs_dict[ag], deterministic=True)
                        actions[ag] = act
                    obs_dict, rew_dict, _, _, info_dict = env.step(actions)
                    ep_ret += sum(rew_dict.values())
                    if any(info_dict.get(ag, {}).get("crash", False) for ag in info_dict):
                        ep_crash = True
                total_eps += 1
                if ep_crash:
                    crashed_eps += 1
                rets.append(ep_ret)
        out[algo_prefix] = {
            "total_episodes": total_eps,
            "crashed_episodes": crashed_eps,
            "crash_rate": round(crashed_eps / total_eps, 4) if total_eps else 0.0,
            "mean_return": round(float(np.mean(rets)), 2) if rets else 0.0,
        }
    return out


def run_shapley_benchmark() -> Dict[str, dict]:
    # Compare step timing for N=4 exact (4!=24 perms) vs N=8 MC (10 perms)
    results = {}
    for preset, n_ag in (("balanced_4", 4), ("balanced_8", 8)):
        env = MultiAgentOTAEnv(
            n_agents=n_ag,
            n_blocks=16,
            constrained_network_mode=True,
            safety_shield=True,
            coupled_channel=True,
            gateway_bw_mbps=25.0,
            fleet_preset=preset,
        )
        t0 = time.perf_counter()
        steps = 0
        for ep in range(10):
            env.reset(seed=2000 + ep)
            while env.agents:
                acts = {ag: env.action_space(ag).sample() for ag in env.agents}
                env.step(acts)
                steps += 1
        elapsed = time.perf_counter() - t0
        results[preset] = {
            "n_agents": n_ag,
            "method": "exact_24_perms" if n_ag <= 4 else "mc_10_perms",
            "steps": steps,
            "ms_per_step": round((elapsed / max(1, steps)) * 1000.0, 3),
        }
    return results


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", choices=["all", "fast", "ood"], default="all")
    parser.add_argument("--ood_episodes", type=int, default=20)
    args = parser.parse_args()

    out_path = ROOT / "results" / "stage_c_evals.json"
    payload = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}

    def _save():
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    if args.only in ("all", "fast"):
        print("1/4 Running heuristic baselines (random, sequential, greedy)...", flush=True)
        payload["heuristics"] = run_heuristics()
        _save()

        print("3/4 Tallying unshielded crash rates (Safety=False, 200 eps/algo)...", flush=True)
        payload["unshielded_crashes"] = run_unshielded_crash_tally()
        _save()

        print("4/4 Benchmarking Exact vs. MC Shapley step cost...", flush=True)
        payload["shapley_timing"] = run_shapley_benchmark()
        _save()

    if args.only in ("all", "ood"):
        print(f"2/4 Running zero-shot OOD evaluation (balanced_8 -> asymmetric presets, {args.ood_episodes} eps/seed)...", flush=True)
        payload["zero_shot_ood"] = run_zero_shot_ood()
        _save()

    print(f"\nSaved -> {out_path}", flush=True)
    print(json.dumps(payload, indent=2), flush=True)


if __name__ == "__main__":
    main()
