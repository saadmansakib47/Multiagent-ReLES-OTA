"""
tools/statistical_battery.py — ICCIT 2026 Statistical Evaluation Battery (REV-06, REV-07, REV-10)
=================================================================================================
Provides rigorous, reviewer-requested statistical diagnostics for MA-ReLES-OTA:
  - Location & spread: Mean ± SD, Median, Interquartile Mean (IQM),
    and 10,000-sample bootstrap 95% confidence intervals.
  - Failure / collapse rates: Exact Clopper-Pearson 95% binomial CIs.
  - Pairwise & equivalence testing: Welch's t-test, Mann-Whitney U,
    Cohen's d / Hedges' g, Two One-Sided Tests (TOST), and Holm-Bonferroni
    multiple-comparison correction.
  - Policy specialization (REV-10): Chi-square contingency test and pairwise
    Jensen-Shannon divergence across per-ECU-type action distributions.

Usage
-----
    python tools/statistical_battery.py
    python tools/statistical_battery.py --eq_margin 1.0 --collapse_threshold 0.0
    python tools/statistical_battery.py --pairs FP3O_balanced_8_Coupled_Safety_True:IPPO_balanced_8_Coupled_Safety_True
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import stats
from scipy.spatial.distance import jensenshannon


# ══════════════════════════════════════════════════════════════
#  Core Statistical Primitives
# ══════════════════════════════════════════════════════════════

def compute_iqm(values: Sequence[float]) -> float:
    """
    Compute the Interquartile Mean (IQM) — mean of the middle 50% of sorted values
    (Agarwal et al., NeurIPS 2021). Falls back to arithmetic mean when N < 4.
    """
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("Cannot compute IQM of an empty array.")
    if arr.size < 4:
        return float(np.mean(arr))
    return float(stats.trim_mean(arr, proportiontocut=0.25))


def bootstrap_ci(
    values: Sequence[float],
    stat_fn: Callable[[np.ndarray], float] = np.mean,
    n_boot: int = 10_000,
    alpha: float = 0.05,
    seed: int = 42,
) -> Tuple[float, float]:
    """
    Compute a percentile bootstrap (1 - alpha) confidence interval.
    """
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("Cannot bootstrap an empty array.")
    if arr.size == 1:
        val = float(arr[0])
        return (val, val)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    samples = arr[idx]

    if stat_fn is np.mean:
        boot_stats = np.mean(samples, axis=1)
    elif stat_fn is np.median:
        boot_stats = np.median(samples, axis=1)
    else:
        boot_stats = np.array([stat_fn(row) for row in samples], dtype=np.float64)

    lo = float(np.percentile(boot_stats, 100.0 * (alpha / 2.0)))
    hi = float(np.percentile(boot_stats, 100.0 * (1.0 - alpha / 2.0)))
    return (lo, hi)


def clopper_pearson_ci(k: int, n: int, alpha: float = 0.05) -> Tuple[float, float]:
    """
    Exact Clopper-Pearson (1 - alpha) binomial confidence interval for k
    successes/failures out of n trials.
    """
    if n <= 0:
        raise ValueError(f"n must be positive, got {n}")
    if not (0 <= k <= n):
        raise ValueError(f"k must satisfy 0 <= k <= n, got k={k}, n={n}")

    lo = 0.0 if k == 0 else float(stats.beta.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k == n else float(stats.beta.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return (lo, hi)


def cohens_d(a: Sequence[float], b: Sequence[float]) -> float:
    """Pooled-SD Cohen's d (mean(a) - mean(b)) / s_pooled."""
    xa = np.asarray(a, dtype=np.float64)
    xb = np.asarray(b, dtype=np.float64)
    na, nb = xa.size, xb.size
    if na < 2 or nb < 2:
        return 0.0
    va = float(np.var(xa, ddof=1))
    vb = float(np.var(xb, ddof=1))
    pooled_var = ((na - 1) * va + (nb - 1) * vb) / (na + nb - 2)
    if pooled_var <= 1e-18:
        diff = float(np.mean(xa) - np.mean(xb))
        if abs(diff) <= 1e-12:
            return 0.0
        return float(np.sign(diff) * np.inf)
    return float((np.mean(xa) - np.mean(xb)) / math.sqrt(pooled_var))


def hedges_g(a: Sequence[float], b: Sequence[float]) -> float:
    """Small-sample bias-corrected Hedges' g."""
    na, nb = len(a), len(b)
    d = cohens_d(a, b)
    if not math.isfinite(d) or (na + nb) <= 3:
        return d
    df = na + nb - 2
    j = 1.0 - 3.0 / (4.0 * df - 1.0)
    return float(d * j)


def welch_tost(
    a: Sequence[float],
    b: Sequence[float],
    eq_margin: float = 1.0,
    alpha: float = 0.05,
) -> Dict[str, object]:
    """
    Two One-Sided Tests (TOST) for equivalence using Welch's unequal-variance t-test.

    Null hypothesis of non-equivalence:
      H01: mu_a - mu_b <= -eq_margin   (tested with upper one-sided t-test)
      H02: mu_a - mu_b >= +eq_margin   (tested with lower one-sided t-test)
    Equivalence is established at level alpha iff p_tost = max(p_lower, p_upper) < alpha.
    """
    if eq_margin <= 0:
        raise ValueError(f"eq_margin must be positive, got {eq_margin}")

    xa = np.asarray(a, dtype=np.float64)
    xb = np.asarray(b, dtype=np.float64)
    na, nb = xa.size, xb.size
    if na < 2 or nb < 2:
        raise ValueError("TOST requires at least 2 samples per group.")

    diff = float(np.mean(xa) - np.mean(xb))
    va = float(np.var(xa, ddof=1))
    vb = float(np.var(xb, ddof=1))
    se2 = va / na + vb / nb

    if se2 <= 1e-18:
        # Zero variance in both samples: deterministic check against margin
        p_lower = 0.0 if diff > -eq_margin else 1.0
        p_upper = 0.0 if diff < eq_margin else 1.0
        p_tost = max(p_lower, p_upper)
        return {
            "diff": diff,
            "eq_margin": float(eq_margin),
            "df": float(na + nb - 2),
            "t_lower": float("inf") if p_lower == 0.0 else float("-inf"),
            "t_upper": float("-inf") if p_upper == 0.0 else float("inf"),
            "p_lower": p_lower,
            "p_upper": p_upper,
            "p_tost": p_tost,
            "equivalent": p_tost < alpha,
        }

    se = math.sqrt(se2)
    denom = ((va / na) ** 2) / (na - 1) + ((vb / nb) ** 2) / (nb - 1)
    df = (se2 ** 2) / denom if denom > 0 else float(na + nb - 2)

    t_lower = (diff + eq_margin) / se   # test mu_diff > -eq_margin
    t_upper = (diff - eq_margin) / se   # test mu_diff < +eq_margin
    p_lower = float(stats.t.sf(t_lower, df=df))
    p_upper = float(stats.t.cdf(t_upper, df=df))
    p_tost = max(p_lower, p_upper)

    return {
        "diff": diff,
        "eq_margin": float(eq_margin),
        "df": float(df),
        "t_lower": float(t_lower),
        "t_upper": float(t_upper),
        "p_lower": p_lower,
        "p_upper": p_upper,
        "p_tost": p_tost,
        "equivalent": bool(p_tost < alpha),
    }


def holm_bonferroni(p_values: Sequence[float]) -> List[float]:
    """
    Step-down Holm-Bonferroni adjusted p-values preserving original order.
    """
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda kv: kv[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        adj = min(1.0, float(p) * (m - rank))
        running_max = max(running_max, adj)
        adjusted[orig_idx] = running_max
    return adjusted


# ══════════════════════════════════════════════════════════════
#  High-Level Experiment & Pairwise Reporting
# ══════════════════════════════════════════════════════════════

def summarize_experiment(
    values: Sequence[float],
    collapse_threshold: float = 0.0,
    n_boot: int = 10_000,
    seed: int = 42,
) -> Dict[str, object]:
    """Compute summary statistics, bootstrap CIs, and Clopper-Pearson collapse CI."""
    arr = np.asarray(values, dtype=np.float64)
    n = int(arr.size)
    mean_val = float(np.mean(arr))
    sd_val = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    median_val = float(np.median(arr))
    iqm_val = compute_iqm(arr)

    mean_ci = bootstrap_ci(arr, stat_fn=np.mean, n_boot=n_boot, seed=seed)
    iqm_ci = bootstrap_ci(arr, stat_fn=compute_iqm, n_boot=n_boot, seed=seed)

    n_collapsed = int(np.sum(arr < collapse_threshold))
    cp_lo, cp_hi = clopper_pearson_ci(n_collapsed, n)

    return {
        "n": n,
        "mean": mean_val,
        "sd": sd_val,
        "median": median_val,
        "iqm": iqm_val,
        "mean_ci95": list(mean_ci),
        "iqm_ci95": list(iqm_ci),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "n_collapsed": n_collapsed,
        "collapse_rate": n_collapsed / n,
        "collapse_ci95": [cp_lo, cp_hi],
    }


def compare_pair(
    name_a: str,
    a: Sequence[float],
    name_b: str,
    b: Sequence[float],
    eq_margin: float = 1.0,
    n_boot: int = 10_000,
    seed: int = 42,
) -> Dict[str, object]:
    """Run Welch's t-test, Mann-Whitney U, Hedges' g, and TOST on two seed arrays."""
    xa = np.asarray(a, dtype=np.float64)
    xb = np.asarray(b, dtype=np.float64)

    t_stat, p_welch = stats.ttest_ind(xa, xb, equal_var=False)
    if np.isnan(p_welch):
        t_stat, p_welch = 0.0, 1.0

    u_stat, p_mwu = stats.mannwhitneyu(xa, xb, alternative="two-sided")
    tost = welch_tost(xa, xb, eq_margin=eq_margin)

    # Bootstrap CI of (mean(a) - mean(b))
    rng = np.random.default_rng(seed)
    ba = xa[rng.integers(0, xa.size, size=(n_boot, xa.size))].mean(axis=1)
    bb = xb[rng.integers(0, xb.size, size=(n_boot, xb.size))].mean(axis=1)
    diff_ci = [float(np.percentile(ba - bb, 2.5)), float(np.percentile(ba - bb, 97.5))]

    return {
        "pair": f"{name_a} vs {name_b}",
        "a": name_a,
        "b": name_b,
        "mean_diff": float(np.mean(xa) - np.mean(xb)),
        "diff_ci95": diff_ci,
        "welch_t": float(t_stat),
        "p_welch": float(p_welch),
        "mannwhitney_u": float(u_stat),
        "p_mwu": float(p_mwu),
        "cohens_d": cohens_d(xa, xb),
        "hedges_g": hedges_g(xa, xb),
        "tost": tost,
    }


def analyze_action_divergence(entry_data: Dict[str, object]) -> Dict[str, object]:
    """
    Quantify per-ECU-type policy divergence (REV-10) from an action_distributions.json entry.

    Uses summed integer counts across seeds when available for an exact Pearson
    chi-square contingency test across ECU types, plus pairwise Jensen-Shannon
    divergence across ECU-type action distributions.
    """
    per_seed = entry_data.get("per_seed") or []
    mean_props = entry_data.get("mean_proportions") or {}
    ecu_types = list(mean_props.keys()) or (list(per_seed[0].keys()) if per_seed else [])
    if len(ecu_types) < 2:
        return {"ecu_types": ecu_types, "note": "Need >= 2 ECU types for divergence test."}

    # Sum integer counts across seeds if available
    counts_by_type: Dict[str, np.ndarray] = {}
    for t in ecu_types:
        total = np.zeros(3, dtype=np.float64)
        for seed_dict in per_seed:
            if t in seed_dict and "counts" in seed_dict[t]:
                total += np.asarray(seed_dict[t]["counts"], dtype=np.float64)
        if total.sum() == 0 and t in mean_props:
            p = mean_props[t]
            total = np.array([p.get("copy", 0.0), p.get("modify", 0.0), p.get("mb", 0.0)], dtype=np.float64)
        counts_by_type[t] = total

    table = np.vstack([counts_by_type[t] for t in ecu_types])
    # Drop zero-sum columns so chi2_contingency doesn't fail on unused ops (e.g. 0% MB)
    non_empty_cols = table.sum(axis=0) > 0
    non_empty_rows = table.sum(axis=1) > 0
    filtered = table[non_empty_rows][:, non_empty_cols]

    chi2, p_chi2, dof = 0.0, 1.0, 0
    if filtered.shape[0] >= 2 and filtered.shape[1] >= 2 and filtered.sum() > 10:
        chi2, p_chi2, dof, _ = stats.chi2_contingency(filtered)

    # Pairwise Jensen-Shannon divergence (base-2, bounded in [0, 1])
    jsd_pairs: Dict[str, float] = {}
    for i in range(len(ecu_types)):
        for j in range(i + 1, len(ecu_types)):
            ti, tj = ecu_types[i], ecu_types[j]
            pi = counts_by_type[ti]
            pj = counts_by_type[tj]
            if pi.sum() > 0 and pj.sum() > 0:
                js = float(jensenshannon(pi / pi.sum(), pj / pj.sum(), base=2.0) ** 2)
                jsd_pairs[f"{ti}_vs_{tj}"] = round(js, 6)

    return {
        "ecu_types": ecu_types,
        "chi2": float(chi2),
        "dof": int(dof),
        "p_chi2": float(p_chi2),
        "jsd_pairwise": jsd_pairs,
        "max_jsd": max(jsd_pairs.values()) if jsd_pairs else 0.0,
    }


def _auto_pairs(keys: Sequence[str]) -> List[Tuple[str, str]]:
    """Pair FP3O* entries against matching non-FP3O entries sharing the same suffix."""
    pairs: List[Tuple[str, str]] = []
    fp3o_keys = [k for k in keys if k.startswith("FP3O")]
    for fk in fp3o_keys:
        suffix = fk[len("FP3O"):]
        for algo in ("MAPPO", "IPPO", "SEPS", "UNSHARED_IPPO"):
            other = f"{algo}{suffix}"
            if other in keys:
                pairs.append((fk, other))
    return pairs


def run_battery(
    returns_path: Path = Path("results/raw_seed_returns.json"),
    actions_path: Path = Path("results/action_distributions.json"),
    explicit_pairs: Optional[List[Tuple[str, str]]] = None,
    eq_margin: float = 1.0,
    collapse_threshold: float = 0.0,
    n_boot: int = 10_000,
    out_path: Optional[Path] = Path("results/statistical_report.json"),
    latex_out: Optional[Path] = None,
) -> Dict[str, object]:
    """Execute the full statistical battery on saved JSON artifacts."""
    if not returns_path.exists():
        raise FileNotFoundError(f"Returns file not found: {returns_path}")

    with open(returns_path, "r", encoding="utf-8") as f:
        raw_returns: Dict[str, List[float]] = json.load(f)

    summaries: Dict[str, Dict[str, object]] = {}
    for name, vals in raw_returns.items():
        if vals:
            summaries[name] = summarize_experiment(
                vals, collapse_threshold=collapse_threshold, n_boot=n_boot
            )

    pairs_to_run = explicit_pairs if explicit_pairs else _auto_pairs(list(raw_returns.keys()))
    comparisons: List[Dict[str, object]] = []
    for a, b in pairs_to_run:
        if a in raw_returns and b in raw_returns and len(raw_returns[a]) >= 2 and len(raw_returns[b]) >= 2:
            comparisons.append(
                compare_pair(a, raw_returns[a], b, raw_returns[b], eq_margin=eq_margin, n_boot=n_boot)
            )

    if comparisons:
        adj_welch = holm_bonferroni([c["p_welch"] for c in comparisons])
        adj_mwu = holm_bonferroni([c["p_mwu"] for c in comparisons])
        for comp, pw_adj, pm_adj in zip(comparisons, adj_welch, adj_mwu):
            comp["p_welch_holm"] = pw_adj
            comp["p_mwu_holm"] = pm_adj

    action_div: Dict[str, Dict[str, object]] = {}
    if actions_path.exists():
        with open(actions_path, "r", encoding="utf-8") as f:
            action_data = json.load(f)
        for name, entry in action_data.items():
            action_div[name] = analyze_action_divergence(entry)

    report = {
        "config": {
            "eq_margin": eq_margin,
            "collapse_threshold": collapse_threshold,
            "n_boot": n_boot,
        },
        "summaries": summaries,
        "comparisons": comparisons,
        "action_divergence": action_div,
    }

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

    if latex_out is not None:
        latex_out.parent.mkdir(parents=True, exist_ok=True)
        latex_out.write_text(format_latex_summary(summaries), encoding="utf-8")

    return report


def format_latex_summary(summaries: Dict[str, Dict[str, object]]) -> str:
    """Format a compact LaTeX tabular snippet with Mean±SD, IQM [95% CI], and Collapse CI."""
    lines = [
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r"Configuration & $N$ & Mean $\pm$ SD & IQM [95\% Boot CI] & Collapse [95\% CP CI] \\",
        r"\midrule",
    ]
    for name, s in summaries.items():
        safe_name = name.replace("_", r"\_")
        ci = s["iqm_ci95"]
        cp = s["collapse_ci95"]
        lines.append(
            f"{safe_name} & {s['n']} & {s['mean']:.2f} $\\pm$ {s['sd']:.2f} & "
            f"{s['iqm']:.2f} [{ci[0]:.2f}, {ci[1]:.2f}] & "
            f"{s['n_collapsed']}/{s['n']} [{cp[0]*100:.1f}\\%, {cp[1]*100:.1f}\\%] \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    return "\n".join(lines)


def _parse_pairs(pair_args: Optional[List[str]]) -> Optional[List[Tuple[str, str]]]:
    if not pair_args:
        return None
    parsed: List[Tuple[str, str]] = []
    for item in pair_args:
        if ":" not in item:
            raise ValueError(f"Pair must be 'A:B', got '{item}'")
        a, b = item.split(":", 1)
        parsed.append((a.strip(), b.strip()))
    return parsed


def main() -> None:
    parser = argparse.ArgumentParser(description="MA-ReLES-OTA Statistical Battery (REV-06/07/10)")
    parser.add_argument("--returns", type=Path, default=Path("results/raw_seed_returns.json"))
    parser.add_argument("--actions", type=Path, default=Path("results/action_distributions.json"))
    parser.add_argument("--pairs", nargs="*", help="Explicit A:B pairs to compare")
    parser.add_argument("--eq_margin", type=float, default=1.0, help="TOST equivalence margin epsilon")
    parser.add_argument("--collapse_threshold", type=float, default=0.0, help="Return threshold for seed collapse")
    parser.add_argument("--n_boot", type=int, default=10_000, help="Bootstrap resamples")
    parser.add_argument("--out", type=Path, default=Path("results/statistical_report.json"))
    parser.add_argument("--latex_out", type=Path, default=None)
    args = parser.parse_args()

    report = run_battery(
        returns_path=args.returns,
        actions_path=args.actions,
        explicit_pairs=_parse_pairs(args.pairs),
        eq_margin=args.eq_margin,
        collapse_threshold=args.collapse_threshold,
        n_boot=args.n_boot,
        out_path=args.out,
        latex_out=args.latex_out,
    )

    print("\n=== SUMMARY STATISTICS (Mean±SD | IQM [95% Boot CI] | Collapse [95% CP CI]) ===")
    for name, s in report["summaries"].items():
        ci = s["iqm_ci95"]
        cp = s["collapse_ci95"]
        print(
            f"  {name:42s} n={s['n']:2d} | {s['mean']:6.2f}±{s['sd']:5.2f} | "
            f"IQM={s['iqm']:6.2f} [{ci[0]:6.2f}, {ci[1]:6.2f}] | "
            f"Fail={s['n_collapsed']}/{s['n']} [{cp[0]:.1%}, {cp[1]:.1%}]"
        )

    if report["comparisons"]:
        print(f"\n=== PAIRWISE & TOST EQUIVALENCE (margin ±{args.eq_margin}) ===")
        for c in report["comparisons"]:
            tost = c["tost"]
            eq_lbl = "EQUIV" if tost["equivalent"] else "NOT-EQ"
            print(
                f"  {c['pair']:55s} Δ={c['mean_diff']:+6.2f} | "
                f"p_W={c['p_welch']:.4f} (Holm {c['p_welch_holm']:.4f}) | "
                f"g={c['hedges_g']:+5.2f} | TOST p={tost['p_tost']:.4f} [{eq_lbl}]"
            )

    if report["action_divergence"]:
        print("\n=== PER-ECU-TYPE ACTION DIVERGENCE (REV-10) ===")
        for name, d in report["action_divergence"].items():
            if "chi2" in d:
                print(f"  {name:42s} chi2={d['chi2']:8.2f} (df={d['dof']}, p={d['p_chi2']:.2e}) | max_JSD={d['max_jsd']:.4f}")

    print(f"\nSaved full report -> {args.out}")


if __name__ == "__main__":
    main()
