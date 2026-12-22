# MA-ReLES-OTA Research Pipeline — Interpretation & Developer Guide

> **Audience:** Researchers and contributors working on the MA-ReLES-OTA codebase, Stage B–D evaluation, and VEHITS 2027 / ICCIT manuscript preparation.  
> **Last updated:** 2026-12-02 (Post-Stage B 41-Run / 410-Seed Audit)

---

## 1. Execution Stack & GPU Configuration

- **Training entrypoint**: `scripts/train.py` (single run) or `scripts/run_benchmark.py` (10-seed evaluation loop, invoked by `scripts/web_ui.py`).
- **Device selection (`--device auto`)**: Automatically selects `cuda` (`NVIDIA GeForce RTX 3060` in our reference setup, PyTorch `2.12.1+cu126`, Python `3.13.5`).
- **Standard Stage B hyperparameters**:
  - `n_envs = 4`, `n_steps = 256` (rollout buffer = `1,024` steps/update), `batch_size = 128`, `n_epochs = 10`, `ent_coef = 0.01`, `lr = 3e-4` (linear schedule), `timesteps = 100,000` (`100,353` actual env steps/seed), `seeds = 10` (`0..9`).
  - Environment: `n_blocks = 16`, `constrained_network_mode = True`, `death_masking = True`, `coupled_channel = True`, `gateway_bw_mbps = 25.0`.
- **Important**: Always verify `torch.__version__` ends in `+cu...` (not `+cpu`) so `device="auto"` uses CUDA.

---

## 2. How to Interpret Metrics & Outputs

### A. `results/training_registry.json` & `docs/ICCIT_10Seeds_run_registry.md`
Every completed 10-seed run appends a summary record to `results/training_registry.json` and per-seed raw returns to `results/raw_seed_returns.json`:

| Field / Column | Interpretation |
| :--- | :--- |
| `mean_return ± ci_95` | Mean raw fleet episode return $R_{\text{ep}} = \sum_t \sum_{i=1}^N r_{i,t}$ across `10` seeds (`20` deterministic eval episodes/seed = `200` episodes). **Higher (less negative) = better.** Under 25 Mbps coupled congestion, returns are negative because every block incurs encoding + transmission + congestion latency penalties. |
| `mean_payload_cost` | Average total fleet bytes transmitted per episode. Lower payload reduces wireless congestion. |
| `shield_rate` | **Autonomous Shield Intervention Rate**: fraction of valid agent steps overridden by the projection-based supervisory safety shield (`info["shielded"] == True`). This is an **empirical behavior metric** (`REV-11`), *not* a target to artificially tune below 5%. |
| `p_value_vs_ippo` | Quick Welch's $t$-test recorded at training completion; authoritative multi-comparison statistics come from `tools/statistical_battery.py`. |

### B. `results/statistical_report.json` (`tools/statistical_battery.py`)
Run `python tools/statistical_battery.py --n_boot 10000 --latex_out results/summary_table.tex` to compute:
1. **IQM & Bootstrap 95% CIs (`REV-07`)**: Interquartile Mean trims the top and bottom 25% of seeds to resist single-seed collapse outliers, paired with 10,000-sample bootstrap CIs.
2. **Clopper-Pearson 95% Binomial CIs (`REV-06`)**: Exact binomial confidence intervals for catastrophic seed collapse rates (`return < 0`).
3. **Welch's $t$, Mann-Whitney $U$, Hedges' $g$, Holm-Bonferroni, & TOST (`REV-07`)**:
   - Never interpret `p > 0.05` as "algorithms are equivalent". Equivalence is claimed *only* when **TOST** ($p_{\text{TOST}} = \max(p_{\text{lower}}, p_{\text{upper}}) < 0.05$) passes within margin $\varepsilon$.
4. **Per-ECU-Type Action Divergence (`REV-10`)**: Reads `results/action_distributions.json` and computes contingency $\chi^2$ and pairwise Jensen-Shannon divergence (`max_JSD`) across `engine`, `braking`, `infotainment`, and `generic` ECUs.
   - **High $\chi^2$ & `max_JSD`** (`FP3O-PPS`, `SePS`, `Unshared IPPO`) = genuine per-type operational specialization.
   - **Near-zero $\chi^2$ & `max_JSD`** (`IPPO`, `MAPPO`, or `Type=Off` blind runs) = uniform type-invariant policy.

---

## 3. Architectural Regimes (What Each Algorithm Tests)

| Algorithm | Backbone Sharing | Actor Head Sharing | Critic | Conditioning / Routing | Key Empirical Takeaway (Stage B) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`ippo`** | Shared (all $N$) | Shared (1 head) | Decentralized | `ecu_type` (when `Type=On`) | **Best at $N \ge 8$**: $N\times$ sample efficiency, low payload, ~8% shield rate. |
| **`mappo`** | Shared (all $N$) | Shared (1 head) | Centralized `V(s)` | `ecu_type` (when `Type=On`) | **Best at $N=4$** (`-23.78`, `0%` shield), but degrades at $N \ge 8$ due to global critic variance. |
| **`fp3o`** (`FP3O-PPS`) | Shared (all $N$) | 4 Type Heads | Centralized `V(s)` | Routes by `argmax(ecu_type)` | Specializes strongly ($\chi^2 > 1200$), but 4× head split + heavy `MB` payloads hurt return under 25 Mbps congestion. |
| **`seps`** | 4 Type Backbones | 4 Type Heads | Decentralized | Routes by `argmax(ecu_type)` | Eliminates cross-type gradient interference; beats `FP3O-PPS` at $N=4, 8$ and `infotainment_heavy_8`. |
| **`unshared_ippo`** | $N$ Private Backbones | $N$ Private Heads | Decentralized | Routes by `argmax(agent_id)` | Severe sample-efficiency collapse as $N$ grows (`-108.6` $\to$ `-446.5`); cannot generalize zero-shot to unseen $N$. |

> **Scope Note (`REV-05`)**: `FP3OPolicy` implements FP3O's **Partial Parameter Sharing (PPS) architecture** trained with stock Stable-Baselines3 clipped PPO, not FP3O's separate trust-region optimization update.

---

## 4. Environment Mechanics & Experimental Controls

- **`--fleet_preset`**: Controls fleet composition (`balanced_4`, `balanced_8`, `balanced_12`, `safety_heavy_8`, `infotainment_heavy_8`). Using `N >= 8` destroys the $N=4$ 1:1 bijection between ECU index and ECU type (`REV-01`).
- **`--type_conditioning` / `--agent_id_conditioning`**: Controls the $2\times 2$ factorial confound isolation (`REV-02`). `"agent_id"` is excluded from `FP3OFeaturesExtractor` feature flattening (`_ROUTING_KEYS`) when used for `unshared_ippo` routing.
- **Projection-Based Supervisory Safety Shield (`--safety`, `REV-11`)**: Checks whether proposed collective memory overhead exceeds $\alpha (M_{\text{limit}} - M_{\text{current}})$ ($\alpha = 0.5$) and iteratively projects highest-overhead agents to a safe fallback, recording `info["shielded"] = True`. When `--safety False`, exceeding $M_{\text{limit}}$ triggers `info["crash"] = True` and episode truncation (`-20.0` penalty).
- **Reward Normalization (`REV-08`)**: `scripts/train.py` wraps `VecNormalize(VecMonitor(env))` so TensorBoard logs raw returns while PPO optimizes normalized rewards; evaluation always runs on a fresh un-normalized `MultiAgentOTAEnv`.

---

## 5. Standard Post-Run Workflow

1. **Sync Stage B/C Ledger & Website**:
   ```bash
   python tools/statistical_battery.py --n_boot 10000 --latex_out results/summary_table.tex
   python tools/export_website_data.py
   python -W error tests/test_website.py
   ```
2. **Preview Research Website**:
   ```bash
   python -m http.server 8080 --bind 127.0.0.1 --directory website
   ```
3. **Run Core Unit Suites**:
   ```bash
   python tests/test_marl_env.py
   python tests/test_bijective_confound.py
   python tests/test_statistical_battery.py
   ```
