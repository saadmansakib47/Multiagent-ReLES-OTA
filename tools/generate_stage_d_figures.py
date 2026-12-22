"""
tools/generate_stage_d_figures.py — Publication-Grade Figures (Stage D / VEHITS 2027)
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
    "font.size": 11.0,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 11.0,
    "xtick.labelsize": 10.0,
    "ytick.labelsize": 10.0,
    "legend.fontsize": 9.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.28,
    "grid.linestyle": "--",
    "pdf.fonttype": 42,   # TrueType fonts in PDF (SCITEPRESS/Springer/IEEE compliant)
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

    fig, ax = plt.subplots(figsize=(10.8, 4.9))
    ax.set_xlim(0, 12.2)
    ax.set_ylim(-0.55, 4.95)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc="#ffffff", ec="#111111", lw=1.5, title_col="#111111", body_fs=9.0):
        p = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.04,rounding_size=0.10",
            facecolor=fc, edgecolor=ec, linewidth=lw,
        )
        ax.add_patch(p)
        ax.text(
            x + w / 2, y + h - 0.19, title,
            ha="center", va="top",
            fontsize=10.2, fontweight="bold", color=title_col,
        )
        ax.plot([x + 0.14, x + w - 0.14], [y + h - 0.47, y + h - 0.47],
                color=ec, alpha=0.25, lw=0.9)
        if body:
            ax.text(
                x + w / 2, y + (h - 0.47) / 2, body,
                ha="center", va="center",
                fontsize=body_fs, color="#222222", linespacing=1.42,
            )

    def arrow(x1, y1, x2, y2, lbl="", lx=None, ly=None):
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(
                arrowstyle="-|>,head_width=0.22,head_length=0.30",
                color="#222222", lw=1.4,
            ),
            zorder=3,
        )
        if lbl:
            tx = (x1 + x2) / 2 if lx is None else lx
            ty = (y1 + y2) / 2 if ly is None else ly
            ax.text(
                tx, ty, lbl,
                ha="center", va="center",
                fontsize=8.6, color="#111111", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.18", facecolor="#ffffff", edgecolor="#bbbbbb", lw=0.7),
                zorder=4,
            )

    # Top-Left: 5-Regime Parameter Sharing
    box(
        0.15, 2.90, 3.60, 1.85,
        "5-Regime Parameter Sharing",
        "IPPO / MAPPO (shared trunk + head)\n"
        "FP3O-PPS (shared trunk, 4 heads)\n"
        "SePS (4 type-isolated networks)\n"
        "Unshared IPPO ($N$ private nets)",
        fc="#f4f8fc", ec="#0072B2", title_col="#0072B2", body_fs=8.9,
    )

    # Bottom-Left: Observations
    box(
        0.15, 0.30, 3.60, 1.75,
        "PettingZoo Observations",
        "Block mask $m_i$ ($B=16$)\n"
        "Headroom & latency signals\n"
        "Death masking (finished ECUs)\n"
        "Type $\\tau_i \\in \\mathbb{R}^4$ / ID $e_i \\in \\mathbb{R}^N$",
        fc="#ffffff", ec="#333333", body_fs=8.9,
    )

    # Top-Middle: Supervisory Safety Shield
    box(
        4.45, 2.90, 3.55, 1.85,
        "Supervisory Safety Shield",
        "$\\sum \\Delta M_i \\leq \\alpha(0.85\\,M_{\\mathrm{budget}} - M_{\\mathrm{curr}})$\n"
        "Project highest-$\\Delta M$ ECUs ($\\alpha=0.5$)\n"
        "Safe fallback $\\rightarrow$ shielded\n"
        "Unshielded $M > M_{\\mathrm{limit}} \\rightarrow$ crash",
        fc="#fff7f0", ec="#D55E00", title_col="#D55E00", body_fs=8.8,
    )

    # Bottom-Middle: 25 Mbps Coupled Gateway
    box(
        4.45, 0.30, 3.55, 1.75,
        "25 Mbps Coupled Gateway",
        "Shared downlink contention\n"
        "TX scales with $\\sum\\,\\mathrm{bytes}(a_{i,t})$\n"
        "Multipliers $\\mu(\\tau_i, u_i)$:\n"
        "Safety $\\rightarrow$ MB | Info $\\rightarrow$ Copy",
        fc="#ffffff", ec="#333333", body_fs=8.9,
    )

    # Top-Right: Shapley Credit Assignment
    box(
        8.70, 2.90, 3.35, 1.85,
        "Shapley Credit Assignment",
        "Exact ($N\\leq4$, $4!=24$ perms)\n"
        "MC ($N\\geq8$, $M=10$ perms)\n"
        "$\\phi_i = \\mathbb{E}[v(S\\cup\\{i\\}) - v(S)]$\n"
        "VecNormalize(VecMonitor)",
        fc="#f2faf6", ec="#009E73", title_col="#009E73", body_fs=8.9,
    )

    # Bottom-Right: PPO Update & Eval
    box(
        8.70, 0.30, 3.35, 1.75,
        "PPO Update & Eval Battery",
        "Clipped PPO (lr=$3\\times10^{-4}$)\n"
        "41 configs $\\times$ 10 seeds (410)\n"
        "IQM, 10k Boot CI, TOST, CP\n"
        "$\\chi^2$ / JSD action divergence",
        fc="#ffffff", ec="#333333", body_fs=8.9,
    )

    # Forward arrows
    arrow(1.95, 2.09, 1.95, 2.86, "$o_{i,t}$")
    arrow(3.79, 3.82, 4.41, 3.82, "$a_{i,t}$")
    arrow(6.22, 2.86, 6.22, 2.09, "safe $a'_{i,t}$")
    arrow(8.04, 1.18, 8.66, 3.82, "costs", lx=8.35, ly=2.48)
    arrow(10.37, 2.86, 10.37, 2.09, "$r_{i,t}$")

    # Closed-loop feedback path: PPO Update -> observations & policy box
    ax.plot([10.37, 10.37, 1.95, 1.95], [0.26, -0.28, -0.28, 0.26],
            color="#0072B2", lw=1.4, linestyle="--", zorder=2)
    ax.annotate(
        "", xy=(1.95, 0.26), xytext=(1.95, -0.10),
        arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.28", color="#0072B2", lw=1.4),
        zorder=3,
    )
    # Branch to policy box (left edge)
    ax.plot([1.95, -0.18, -0.18, 0.11], [-0.28, -0.28, 3.82, 3.82],
            color="#0072B2", lw=1.3, linestyle="--", zorder=2)
    ax.annotate(
        "", xy=(0.11, 3.82), xytext=(-0.10, 3.82),
        arrowprops=dict(arrowstyle="-|>,head_width=0.20,head_length=0.26", color="#0072B2", lw=1.3),
        zorder=3,
    )
    ax.set_xlim(-0.35, 12.2)
    ax.text(
        6.16, -0.28, "Closed-loop feedback: updated policy $\\theta'$ & next state $s_{t+1}$",
        ha="center", va="center", fontsize=8.8, fontweight="bold", color="#0072B2",
        bbox=dict(boxstyle="round,pad=0.20", facecolor="#ffffff", edgecolor="#0072B2", lw=0.8),
        zorder=4,
    )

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
    axes[0].set_title("(a) 2×2 Confound (N=4, IQM ± 95% CI)")
    axes[0].set_ylabel("IQM Return (↑)")
    axes[0].legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3)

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
    axes[1].set_title("(b) Fleet Scaling (IQM ± 95% CI)")
    axes[1].set_ylabel("IQM Return (↑)")
    axes[1].legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3)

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

    # Annotate unshielded MAPPO crash rate in open upper-left space (above small N=4 bars)
    mappo_crash = stage_c["unshielded_crashes"]["MAPPO"]["crash_rate"] * 100.0
    axes[1].text(
        0.03, 0.96,
        f"Unshielded N=4 Crash Rate:\nMAPPO: {mappo_crash:.1f}% | IPPO/FP3O: 0.0%",
        transform=axes[1].transAxes, ha="left", va="top", fontsize=8.5,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#f5f5f5", "edgecolor": "#888888", "lw": 0.9},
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
