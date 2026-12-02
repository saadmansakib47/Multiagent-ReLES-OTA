"""
tools/generate_stage_d_figures.py — Publication-Grade Figures (Stage D / AMI 2027)
===================================================================================
Generates 4 vector PDF figures (plus 300 DPI PNGs) in `Thesis Paper/figures/`:
  1. fig1_raw_learning_and_entropy.pdf : Raw TensorBoard returns & entropy (N=8, 10 seeds)
  2. fig2_scaling_and_factorial.pdf    : 2x2 confound (N=4) & fleet scaling IQM + 95% Boot CI
  3. fig3_action_divergence.pdf        : Per-ECU-type action proportions + chi2 / JSD (REV-10)
  4. fig4_payload_and_shield.pdf       : Payload cost (KB) & shield intervention rate (%) (REV-11)

Style: Springer LNCS / NeurIPS clean typography, Okabe-Ito colorblind-safe palette,
despined axes, explicit units, zero overlapping text.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "Thesis Paper" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# ── Publication Matplotlib Aesthetics ───────────────────────────────────────
mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 9,
    "axes.titlesize": 9.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 7.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.28,
    "grid.linestyle": "--",
    "pdf.fonttype": 42,   # TrueType fonts in PDF (Springer/IEEE compliant)
    "ps.fonttype": 42,
})

# Okabe-Ito colorblind-safe palette + distinct line/hatch styles
ALGO_STYLE = {
    "IPPO":          {"label": "IPPO",          "color": "#0072B2", "ls": "-"},
    "MAPPO":         {"label": "MAPPO",         "color": "#E69F00", "ls": "--"},
    "FP3O":          {"label": "FP3O-PPS",      "color": "#D55E00", "ls": "-."},
    "SEPS":          {"label": "SePS",          "color": "#009E73", "ls": ":"},
    "UNSHARED_IPPO": {"label": "Unshared IPPO", "color": "#56B4E9", "ls": (0, (3, 1, 1, 1))},
}


def make_fig0_architecture() -> None:
    """Publication-grade system & 5-regime parameter-sharing diagram."""
    from matplotlib.patches import FancyBboxPatch

    fig, ax = plt.subplots(figsize=(10.5, 4.1))
    ax.set_xlim(0, 10.5)
    ax.set_ylim(0, 4.1)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc="#ffffff", ec="#111111", lw=1.2, title_col="#111111"):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.08",
                           facecolor=fc, edgecolor=ec, linewidth=lw)
        ax.add_patch(p)
        ax.text(x + w / 2, y + h - 0.22, title, ha="center", va="top",
                fontsize=8.5, fontweight="bold", color=title_col)
        if body:
            ax.text(x + w / 2, y + h / 2 - 0.12, body, ha="center", va="center",
                    fontsize=7.3, color="#333333", linespacing=1.25)

    def arrow(x1, y1, x2, y2, lbl=""):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>,head_width=0.18,head_length=0.25",
                                    color="#222222", lw=1.1))
        if lbl:
            ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 0.09, lbl, ha="center", va="bottom",
                    fontsize=7.0, color="#444444", fontweight="bold")

    # Left: Five-Regime Spectrum
    box(0.15, 2.35, 3.05, 1.55, "5-Regime Parameter-Sharing Spectrum",
        "1. IPPO: Shared backbone + 1 head, local V\n"
        "2. MAPPO: Shared backbone + 1 head, global V(s)\n"
        "3. FP3O-PPS: Shared backbone + 4 type heads\n"
        "4. SePS: 4 type-isolated backbones + heads\n"
        "5. Unshared IPPO: N private nets (agent_id)",
        fc="#f7f9fc", ec="#0072B2", lw=1.3, title_col="#0072B2")

    # Bottom Left: Observations & Masking
    box(0.15, 0.25, 3.05, 1.65, "PettingZoo Parallel Observations",
        "• Block mask m_i (B=16) + invalid-action mask\n"
        "• Memory headroom & stochastic latency\n"
        "• Death masking for finished ECUs\n"
        "• Type one-hot τ_i ∈ R^4 / Agent ID e_i ∈ R^N",
        fc="#ffffff", ec="#333333")

    arrow(1.67, 1.93, 1.67, 2.32, "o_{i,t}")

    # Middle: Supervisory Safety Shield & Coupled Gateway
    box(3.85, 2.35, 3.10, 1.55, "Supervisory Safety Shield (REV-11)",
        "Check Σ ΔM_i ≤ α(0.85·M_budget − M_curr)\n"
        "Iterative projection of highest-ΔM ECUs\n"
        "to safe fallback (α=0.5) → shielded=True\n"
        "(Unshielded M > M_limit → crash=True, −20)",
        fc="#fff8f2", ec="#D55E00", lw=1.3, title_col="#D55E00")

    box(3.85, 0.25, 3.10, 1.65, "25 Mbps Coupled Gateway (REV-09)",
        "Shared downlink bandwidth contention\n"
        "Effective TX scales with Σ bytes(a_{i,t})\n"
        "Per-ECU cost multipliers μ(τ_i, u_i):\n"
        "Engine/Braking → MB | Infotain → Copy",
        fc="#ffffff", ec="#333333")

    arrow(3.23, 3.12, 3.82, 3.12, "a_{i,t}")
    arrow(5.40, 2.32, 5.40, 1.93, "safe a'_{i,t}")

    # Right: Shapley & Statistical Battery
    box(7.55, 2.35, 2.80, 1.55, "Shapley Credit Assignment",
        "Exact (N≤4, 4!=24 perms, 0.565 ms)\n"
        "MC (N≥8, M=10 perms, 1.290 ms)\n"
        "Marginal φ_i = E[v(S∪{i}) − v(S)]\n"
        "→ VecNormalize(VecMonitor)",
        fc="#f3faf7", ec="#009E73", lw=1.3, title_col="#009E73")

    box(7.55, 0.25, 2.80, 1.65, "PPO Update & Eval Battery",
        "Clipped PPO (lr=3e-4, 100k steps)\n"
        "10 seeds/config (410 total runs)\n"
        "IQM, 10k Boot CI, TOST, CP CI\n"
        "χ² / JSD Action Divergence",
        fc="#ffffff", ec="#333333")

    arrow(6.98, 1.08, 7.52, 3.05, "costs")
    arrow(8.95, 2.32, 8.95, 1.93, "r_{i,t}")

    _save_fig(fig, "fig0_architecture")


def _save_fig(fig: plt.Figure, stem: str) -> None:
    pdf_path = FIG_DIR / f"{stem}.pdf"
    png_path = FIG_DIR / f"{stem}.png"
    fig.savefig(pdf_path, bbox_inches="tight", dpi=300)
    fig.savefig(png_path, bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"Saved {pdf_path.relative_to(ROOT)} & .png")


def _load_tb_curves(entry_name: str, tag: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load mean and 95% CI across seeds 0..9 for a TensorBoard scalar tag."""
    exp_dir = ROOT / "results" / "marl_models" / entry_name
    seed_series: List[Dict[int, float]] = []
    for seed in range(10):
        log_files = list((exp_dir / f"seed_{seed}" / "logs").rglob("events.out.tfevents*"))
        if not log_files:
            continue
        ea = EventAccumulator(str(log_files[0]))
        ea.Reload()
        if tag not in ea.Tags().get("scalars", []):
            continue
        events = ea.Scalars(tag)
        # Convert -entropy_loss to positive entropy in nats
        sign = -1.0 if tag == "train/entropy_loss" else 1.0
        seed_series.append({int(e.step): sign * float(e.value) for e in events})

    if not seed_series:
        return np.array([]), np.array([]), np.array([])

    common_steps = sorted(set.intersection(*(set(s.keys()) for s in seed_series)))
    if not common_steps:
        common_steps = sorted(set(seed_series[0].keys()))
        mat = np.array([[s.get(st, np.nan) for st in common_steps] for s in seed_series], dtype=float)
        mean = np.nanmean(mat, axis=0)
        sd = np.nanstd(mat, axis=0, ddof=1)
        n = np.sum(~np.isnan(mat), axis=0)
    else:
        mat = np.array([[s[st] for st in common_steps] for s in seed_series], dtype=float)
        mean = np.mean(mat, axis=0)
        sd = np.std(mat, axis=0, ddof=1) if mat.shape[0] > 1 else np.zeros_like(mean)
        n = np.full_like(mean, mat.shape[0], dtype=float)

    ci95 = 1.96 * sd / np.sqrt(np.maximum(1.0, n))
    return np.array(common_steps, dtype=float) / 1000.0, mean, ci95


def make_fig1_learning_and_entropy() -> None:
    configs = [
        ("IPPO",          "IPPO_balanced_8_Coupled_Safety_True"),
        ("MAPPO",         "MAPPO_balanced_8_Coupled_Safety_True"),
        ("FP3O",          "FP3O_balanced_8_Coupled_Safety_True"),
        ("SEPS",          "SEPS_balanced_8_Coupled_Safety_True"),
        ("UNSHARED_IPPO", "UNSHARED_IPPO_balanced_8_AgentID_Coupled_Safety_True"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.6))

    for algo, entry in configs:
        st = ALGO_STYLE[algo]
        steps_r, mean_r, ci_r = _load_tb_curves(entry, "rollout/ep_rew_mean")
        if steps_r.size:
            axes[0].plot(steps_r, mean_r, label=st["label"], color=st["color"], linestyle=st["ls"], lw=1.8)
            axes[0].fill_between(steps_r, mean_r - ci_r, mean_r + ci_r, color=st["color"], alpha=0.14)

        steps_e, mean_e, ci_e = _load_tb_curves(entry, "train/entropy_loss")
        if steps_e.size:
            axes[1].plot(steps_e, mean_e, label=st["label"], color=st["color"], linestyle=st["ls"], lw=1.8)
            axes[1].fill_between(steps_e, mean_e - ci_e, mean_e + ci_e, color=st["color"], alpha=0.14)

    axes[0].set_title("(a) Raw Training Episode Return (N=8)")
    axes[0].set_xlabel("Environment Steps (Thousands)")
    axes[0].set_ylabel("Raw Per-Agent Return (Mean ± 95% CI)")

    axes[1].set_title("(b) Policy Entropy Decay (N=8)")
    axes[1].set_xlabel("Environment Steps (Thousands)")
    axes[1].set_ylabel("Policy Entropy (nats)")
    axes[1].legend(frameon=False, loc="best", ncol=2)

    fig.tight_layout()
    _save_fig(fig, "fig1_raw_learning_and_entropy")


def make_fig2_scaling_and_factorial(stats_rep: dict) -> None:
    summaries = stats_rep["summaries"]
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.8))

    # Panel (a): 2x2 Factorial at N=4
    cells = [
        ("Blind\n(T=0, ID=0)",    "_balanced_4_Blind_Coupled_Safety_True"),
        ("Agent ID\n(T=0, ID=1)", "_balanced_4_AgentID_Blind_Coupled_Safety_True"),
        ("Type Only\n(T=1, ID=0)","_balanced_4_Coupled_Safety_True"),
        ("Both On\n(T=1, ID=1)",  "_balanced_4_AgentID_Coupled_Safety_True"),
    ]
    algos_a = ["IPPO", "MAPPO", "FP3O"]
    x = np.arange(len(cells))
    w = 0.24
    for idx, algo in enumerate(algos_a):
        iqms, err_lo, err_hi = [], [], []
        for _, suffix in cells:
            s = summaries[f"{algo}{suffix}"]
            iqm = s["iqm"]
            lo, hi = s["iqm_ci95"]
            iqms.append(iqm)
            err_lo.append(max(0.0, iqm - lo))
            err_hi.append(max(0.0, hi - iqm))
        offset = (idx - 1) * w
        axes[0].bar(
            x + offset, iqms, width=w, label=ALGO_STYLE[algo]["label"],
            color=ALGO_STYLE[algo]["color"], edgecolor="black", linewidth=0.5, alpha=0.88,
            yerr=[err_lo, err_hi], capsize=2.5, error_kw={"elinewidth": 1.0},
        )
    axes[0].axhline(0.0, color="black", lw=0.7)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([c[0] for c in cells])
    axes[0].set_title("(a) 2×2 Confound Isolation (N=4, IQM ± 95% Boot CI)")
    axes[0].set_ylabel("Interquartile Mean Return (↑ better)")
    axes[0].legend(frameon=False, loc="lower left")

    # Panel (b): Fleet Scaling (N=4 -> 8 -> 12 + Asymmetric)
    presets = [
        ("N=4\nBal.",  "balanced_4"),
        ("N=8\nBal.",  "balanced_8"),
        ("N=12\nBal.", "balanced_12"),
        ("N=8\nSafe",  "safety_heavy_8"),
        ("N=8\nInfo",  "infotainment_heavy_8"),
    ]
    algos_b = ["IPPO", "MAPPO", "FP3O", "SEPS", "UNSHARED_IPPO"]
    xp = np.arange(len(presets))
    for algo in algos_b:
        ys, los, his = [], [], []
        for _, p_key in presets:
            if algo == "UNSHARED_IPPO":
                if p_key == "balanced_4":
                    key = "UNSHARED_IPPO_balanced_4_AgentID_Blind_Coupled_Safety_True"
                elif p_key in ("balanced_8", "balanced_12"):
                    key = f"UNSHARED_IPPO_{p_key}_AgentID_Coupled_Safety_True"
                else:
                    key = None
            else:
                key = f"{algo}_{p_key}_Coupled_Safety_True"
            if key and key in summaries:
                s = summaries[key]
                ys.append(s["iqm"])
                los.append(max(0.0, s["iqm"] - s["iqm_ci95"][0]))
                his.append(max(0.0, s["iqm_ci95"][1] - s["iqm"]))
            else:
                ys.append(np.nan)
                los.append(0.0)
                his.append(0.0)
        st = ALGO_STYLE[algo]
        valid = ~np.isnan(ys)
        axes[1].errorbar(
            xp[valid], np.array(ys)[valid],
            yerr=[np.array(los)[valid], np.array(his)[valid]],
            label=st["label"], color=st["color"], linestyle=st["ls"],
            marker="o", markersize=4.5, lw=1.7, capsize=2.5,
        )

    axes[1].set_xticks(xp)
    axes[1].set_xticklabels([p[0] for p in presets])
    axes[1].set_title("(b) Fleet Scaling & Composition (IQM ± 95% Boot CI)")
    axes[1].set_ylabel("Interquartile Mean Return (↑ better)")
    axes[1].legend(frameon=False, loc="lower left", ncol=2)

    fig.tight_layout()
    _save_fig(fig, "fig2_scaling_and_factorial")


def make_fig3_action_divergence(actions_data: dict, stats_rep: dict) -> None:
    entries = [
        ("IPPO (Shared)",    "IPPO_balanced_8_Coupled_Safety_True"),
        ("FP3O-PPS (Heads)", "FP3O_balanced_8_Coupled_Safety_True"),
        ("SePS (Isolated)",  "SEPS_balanced_8_Coupled_Safety_True"),
    ]
    ecu_types = ["engine", "braking", "infotainment", "generic"]
    ecu_labels = ["Engine", "Braking", "Infotain.", "Generic"]
    op_colors = ["#0072B2", "#E69F00", "#009E73"]
    op_names = ["Copy", "Modify", "Modify+Backup"]

    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.3), sharey=True)
    y = np.arange(len(ecu_types))

    for ax, (title, key) in zip(axes, entries):
        props = actions_data[key]["mean_proportions"]
        div = stats_rep["action_divergence"][key]
        left = np.zeros(len(ecu_types))
        for op_idx, (op_key, op_lbl, col) in enumerate(zip(["copy", "modify", "mb"], op_names, op_colors)):
            vals = np.array([props[t][op_key] * 100.0 for t in ecu_types])
            ax.barh(y, vals, left=left, height=0.58, color=col, edgecolor="white", linewidth=0.6, label=op_lbl)
            left += vals
        ax.set_xlim(0, 100)
        ax.set_xlabel("Action Share (%)")
        ax.set_title(f"{title}\n(χ²={div['chi2']:.1f}, max JSD={div['max_jsd']:.3f})")
        ax.set_yticks(y)
        ax.set_yticklabels(ecu_labels)

    axes[0].invert_yaxis()
    axes[2].legend(frameon=False, loc="upper center", bbox_to_anchor=(-0.6, -0.22), ncol=3)
    fig.tight_layout()
    _save_fig(fig, "fig3_action_divergence")


def make_fig4_payload_and_shield(reg_runs: List[dict], stage_c: dict) -> None:
    by_key = {}
    for r in reg_runs:
        if int(r.get("run_id", 0)) < 49:
            continue
        raw = r["algorithm"].split("_BLIND")[0].split("_AGENTID")[0].split("_COUPLED")[0]
        preset = r.get("fleet_preset") or f"balanced_{r.get('n_agents', 4)}"
        id_s = "_AgentID" if r.get("agent_id_conditioning") else ""
        t_s = "" if r.get("type_conditioning", True) else "_Blind"
        by_key[f"{raw}_{preset}{id_s}{t_s}_Safety_{r.get('safety', True)}"] = r

    presets = [("N=4", "balanced_4"), ("N=8", "balanced_8"), ("N=12", "balanced_12")]
    algos = ["IPPO", "MAPPO", "FP3O", "SEPS"]
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.6))

    x = np.arange(len(presets))
    w = 0.19
    for idx, algo in enumerate(algos):
        pays, shs = [], []
        for _, p_key in presets:
            r = by_key[f"{algo}_{p_key}_Safety_True"]
            pays.append(r["mean_payload_cost"] / 1000.0)
            shs.append(r["shield_rate"] * 100.0)
        offset = (idx - 1.5) * w
        st = ALGO_STYLE[algo]
        axes[0].bar(x + offset, pays, width=w, label=st["label"], color=st["color"], edgecolor="black", lw=0.5)
        axes[1].bar(x + offset, shs, width=w, label=st["label"], color=st["color"], edgecolor="black", lw=0.5)

    axes[0].set_xticks(x)
    axes[0].set_xticklabels([p[0] for p in presets])
    axes[0].set_ylabel("Mean Fleet Payload (KB)")
    axes[0].set_title("(a) Communication Payload Cost vs. Fleet Size")
    axes[0].legend(frameon=False, loc="upper left")

    axes[1].set_xticks(x)
    axes[1].set_xticklabels([p[0] for p in presets])
    axes[1].set_ylabel("Shield Intervention Rate (%)")
    axes[1].set_title("(b) Supervisory Shield Intervention Rate (%)")

    # Annotate unshielded MAPPO crash rate (REV-11)
    mappo_crash = stage_c["unshielded_crashes"]["MAPPO"]["crash_rate"] * 100.0
    axes[1].text(
        0.97, 0.92,
        f"Unshielded N=4 Crash Rate:\nMAPPO: {mappo_crash:.1f}% | IPPO/FP3O: 0.0%",
        transform=axes[1].transAxes, ha="right", va="top", fontsize=7.5,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#f5f5f5", "edgecolor": "#888888", "lw": 0.8},
    )

    fig.tight_layout()
    _save_fig(fig, "fig4_payload_and_shield")


def main() -> None:
    stats_rep = json.loads((ROOT / "results" / "statistical_report.json").read_text(encoding="utf-8"))
    actions_data = json.loads((ROOT / "results" / "action_distributions.json").read_text(encoding="utf-8"))
    reg = json.loads((ROOT / "results" / "training_registry.json").read_text(encoding="utf-8"))
    reg_runs = reg if isinstance(reg, list) else reg["runs"]
    stage_c = json.loads((ROOT / "results" / "stage_c_evals.json").read_text(encoding="utf-8"))

    make_fig0_architecture()
    make_fig1_learning_and_entropy()
    make_fig2_scaling_and_factorial(stats_rep)
    make_fig3_action_divergence(actions_data, stats_rep)
    make_fig4_payload_and_shield(reg_runs, stage_c)
    print("\nAll 4 Stage D publication figures generated in Thesis Paper/figures/!")


if __name__ == "__main__":
    main()
