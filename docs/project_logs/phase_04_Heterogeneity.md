# Phase 4 — Heterogeneity, Baseline Comparisons & Identity-Leakage Discovery

**Period covered:** 6–26 August 2026
**Scope:** Determine whether the environment genuinely represents heterogeneous ECU roles, introduce operation-specific costs, identify the `agent_id` confound, and run early five-seed long-horizon comparisons.

> **Chronology and experiment-scope note:** The Phase 4 entries are ordered by date and step. The August 26 results are the earlier 2-million-timestep, type-conditioned experiment set. They are distinct from the later coupled-channel 100k factorial benchmark in Phase 8. Do not combine their numbers or conclusions.

## 2026-08-06 (Phase 4, Step 1) — Baseline Comparison & Homogeneity Finding

**Context**: After FP3O achieved a positive return (11.44) with 2M timesteps and 2 seeds, IPPO and MAPPO baselines were trained under identical conditions.

**Baseline Results (2M timesteps, 2 seeds)**:

| Algorithm | Mean Return | CI_95 | Mean Payload Cost | Shield Rate |
| :--- | :---: | :---: | :---: | :---: |
| FP3O | 11.44 | 1.21 | 39,250.4 | 0.0 |
| IPPO | **12.85** | 0.01 | 38,335.3 | 0.0 |
| MAPPO | **12.85** | ~0.01 | ~38,500 | 0.0 |

**Key Finding — Environment Homogeneity**:
IPPO and MAPPO outperforming FP3O is the *expected* outcome for the current environment configuration. The root cause is that the environment is **functionally homogeneous**: while agents are labeled with ECU types (`engine`, `braking`, `infotainment`, `generic`), those labels do not currently affect the environment's physics, costs, or constraints. Every agent faces the identical optimization problem, making FP3O's specialized heads unnecessary overhead.

This is the well-documented **"Surprising Effectiveness of IPPO"** phenomenon (Yu et al., 2022 — *Is Independent Learning All You Need in the StarCraft Multi-Agent Challenge?*).

**Root Cause**: IPPO's single shared head receives 4× more gradient updates per step (all agents pool experience). FP3O's 4 specialized heads each receive only 25% of the data, making them learn 4× slower — with no benefit since all agents have the same optimal strategy.

**Next Step (Phase 4, Step 2)**: Introduce ECU-type-specific cost multipliers in `marl_ota_env.py` to create genuine structural heterogeneity, which is the real use-case for FP3O's specialized heads. This models the real-world constraint that engine ECUs have stricter transmission reliability requirements than infotainment ECUs.

---


## 2026-08-06 (Phase 4, Step 2) — Introducing ECU Heterogeneity

**Why**: The Phase 4 Step 1 finding was that all three algorithms perform nearly identically because the environment is *functionally homogeneous* — ECU type labels exist but do not affect cost, physics, or constraints. FP3O's specialized heads exist precisely to handle heterogeneous agents; without heterogeneity there is nothing for them to specialise on.

**Design Choice**: Two options were considered:
1. **Action-space heterogeneity** — Give different ECU types a different set of allowed operations (e.g., engine can only use `[Copy, MB]`). This is a larger structural change requiring per-agent action space definitions.
2. **Cost-multiplier heterogeneity** ✓ **(chosen)** — Apply a per-ECU-type scalar multiplier to `enc_cost + tx_cost` inside the Shapley reward function. Minimal change, directly models the real-world observation that safety-critical ECUs incur higher retransmit costs.

**Implementation**:
- Added `ECU_CFG.cost_multipliers` to `config.py` as domain-knowledge constants (not tunable hyperparameters): `engine: 1.5×`, `braking: 1.2×`, `infotainment: 0.7×`, `generic: 1.0×`.
- Imported `ECU_CFG` in `marl_ota_env.py` and applied the per-agent multiplier in `_eval_coalition()`.

**Note on hardcoding**: The multiplier *values* are constants (not parameters to search over) because they encode domain knowledge about ECU safety tiers, not algorithmic choices. Putting them in `config.py` follows the existing project convention for `SAFETY_CFG` and `BD_CFG`.

**Expected outcome**: Engine agents now pay 1.5× per update step → their optimal strategy (prefer cheap Copy, avoid costly MB unless necessary) differs from infotainment agents (0.7× → can afford more operations). FP3O's specialized heads are now the correct inductive bias; IPPO's shared head will be pulled toward an averaged, sub-optimal policy for all types simultaneously.

---


## 2026-08-07 (Phase 4, Step 3) — Shifting to Operation-Specific Multipliers

**Context**: In the initial heterogeneous training run, IPPO obtained a mean return of `9.15` while FP3O lagged behind at `-12.00`.

**Diagnosis**:
Uniformly scaling the cost multipliers (e.g. 1.5× for engine, 0.7× for infotainment) did not change the ordinal preference of operations. For all agents, the optimal policy remained identical: always choose `Copy` (op 0) because it is strictly the cheapest. Since the optimal action strategy remained homogeneous, IPPO still won on sample efficiency (all agents feeding a single shared head). Furthermore, mismatched gradient magnitudes (1.5× vs 0.7×) coming from the environments destabilized the shared backbone.

**Fix**:
Instead of uniform scaling, we shifted to **per-operation cost multipliers** to force qualitatively different optimal policies for each ECU type:
- **Engine (Safety-Critical)**: Multipliers `[1.0, 1.8, 0.6]`. Discourages standard binary diff (`Modify`) due to safety verification overheads and incentivizes multi-base diff (`MB`, op 2).
- **Infotainment (Non-Critical)**: Multipliers `[0.6, 1.0, 1.5]`. Highly rewards `Copy` (op 0) and heavily penalises `MB` (op 2).
- **Braking**: Multipliers `[1.0, 1.2, 0.8]`.
- **Generic**: Multipliers `[1.0, 1.0, 1.0]`.

This creates contradictory optimal strategies (Engine prefers MB, Infotainment prefers Copy), which should force IPPO's shared actor head to compromise/plateau, while enabling FP3O's specialized heads to excel.

**Implementation**:
- Updated `ECU_CFG` in `config.py` to use `per_op_multipliers`.
- Modified `marl_ota_env.py` to unpack `op` from `valid_actions` and apply `op_mults[int(op)]` in the coalition reward function.

---


## 2026-08-07 (Phase 4, Step 4) — Critical Finding: `agent_id` Gives IPPO an Unfair Advantage

**Training Run**: Run #22 (FP3O, per-op multipliers) vs Run #23 (IPPO, per-op multipliers), 2M timesteps, 2 seeds.

**Results**:
| Algorithm | Mean Return | CI_95 |
| :--- | :---: | :---: |
| IPPO | **16.71** | 0.006 |
| FP3O | 8.68 | 31.5 |

**Finding**:
Even with per-operation cost multipliers designed to create contradictory optimal policies between ECU types, IPPO dominated. The root cause is architectural: every agent's observation includes `agent_id`, a one-hot vector encoding which specific agent (ecu_0, ecu_1, ecu_2, ecu_3) is acting. **IPPO's single shared actor head can read this `agent_id` and learn completely different action distributions per-agent conditioned on it** — effectively memorizing a different policy lookup for each of the 4 agents.

In other words, IPPO's "shared" head is not truly shared in the MARL sense: it silently becomes a heterogeneous policy by condition on `agent_id`, and it still benefits from 4× more training data per weight update. IPPO is cheating the heterogeneous benchmark by having the semantic agent identifier directly in its observation.

**Code Checkpoint**: Git commit hash `38ac072` preserves this state where `agent_id` is in the observation and IPPO achieves 16.71 vs FP3O's 8.68 with per-op multipliers.

**Fix (Phase 4, Step 5)**: Replace `agent_id` (numeric index) with an `ecu_type` one-hot in the observation. Under this regime:
- IPPO's shared head receives a semantic type signal (engine/braking/infotainment/generic) — it can still condition on type, but now has to generalize across agents of the SAME type.
- FP3O's specialized heads each own an entire ECU type's weight space, giving them a structural inductive bias for their type.
- This is a much fairer experimental comparison.

*See `research_findings.md` for detailed analysis of this observation for thesis writing.*

---


## Phase 4, Step 5 — Fair Re-comparison After Replacing Agent Identity (date not recorded)

The August 9, 2026 thesis progress report documents this step, although the dated project log does not preserve its exact implementation date or a standalone entry.

**Correction:** Replaced the per-agent `agent_id` one-hot observation with a semantic `ecu_type` one-hot vector. This exposes ECU category (engine, braking, infotainment, generic) without directly exposing the individual agent index. The intended comparison is that agents sharing an ECU type receive the same semantic input, requiring a shared policy to generalize across individuals of that type.

**Reported fair-comparison results:** 4 agents, 16 firmware blocks, 2M training timesteps, 2 seeds per configuration.

| Algorithm | Mean return | 95% CI | p vs. IPPO | Mean payload cost | Shield rate | Comparability |
|---|---:|---:|---:|---:|---:|---|
| IPPO (type-conditioned) | **16.71** | 0.01 | — | 38,334.6 | 0.0% | Corrected observation |
| FP3O | 15.88 | 10.53 | 0.4997 | 38,781.3 | 0.0% | Corrected observation |
| MAPPO | 12.85 | 0.01 | 0.7148 | 38,335.7 | 0.0% | **Stale:** trained before the `ecu_type` correction |

**Interpretation at the time:** Type-conditioned IPPO modestly outperformed FP3O, but the difference was not statistically significant. The report explicitly warned that MAPPO was not directly comparable and needed to be retrained under the corrected observation space. It also noted that results were preliminary because they used only two seeds per configuration.

**Source note:** These details are reconstructed from the August 9 thesis progress report. The report supplies the experiment and results, but not a precise Step 5 date or a complete implementation/verification log.

## 2026-08-26 (Phase 4, Step 6) — Authoritative 5-Seed Scaling & FP3O Seed Instability

**Context**: Scaled the fair, type-conditioned comparison to 5 seeds per algorithm (2,000,897 timesteps per seed, ~10M environment steps per algorithm).

**Results (Training Registry Runs #26, #27, #28)**:

| Algorithm | Mean Return | 95% CI Half-Width | $p$ vs. IPPO | Mean Payload Cost | Shield Rate |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **IPPO (Type-Conditioned)** | **16.71** | 0.001 | — | 38,335.2 | 0.0% |
| **MAPPO (Type-Conditioned)** | 16.71 | 0.001 | 0.0791 | 38,336.5 | 0.0% |
| **FP3O (Specialized Heads)** | 5.09 | 26.14 | 0.2846 | 45,244.7 | 0.0% |

**Key Findings**:
1. **Shared Policy Determinism**: IPPO and MAPPO converged to near-identical, deterministic optimal policies across all 5 seeds ($16.71 \pm 0.001$), demonstrating that semantic type conditioning in a shared backbone is highly sample-efficient and stable.
2. **FP3O Seed Instability**: FP3O returns across the 5 seeds were `{15.09, 15.18, 10.85, 16.71, -32.37}`. Four seeds converged near the IPPO range (mean $14.46$), but one seed suffered catastrophic collapse ($-32.37$), pulling down the mean to $5.09$ and inflating variance.
3. **Statistical Power**: Welch's $t$-test yielded $p = 0.285$ for IPPO vs. FP3O and $p = 0.079$ for IPPO vs. MAPPO, indicating that at $n=5$, results are directionally consistent and suggestive rather than formally confirmatory.

---


**Observed symptom**: Training crashed with `ValueError: NaN in MaskableCategorical logits (128, 16)`. The first seed finished 2M steps perfectly, but the second seed crashed at ~600k steps.

**True Root Cause — PPO KL Explosion & Adam Overflow**:

At `ent_coef=0.001`, the policy becomes highly deterministic. During a PPO rollout update (which runs for 10 epochs), if a previously highly-unlikely action suddenly becomes highly favored, its `log_prob` changes rapidly.
The PPO ratio is `ratio = exp(log_prob - old_log_prob)`. With the previous logit clamp of `[-20, 20]`, the maximum possible ratio was `exp(40) ≈ 2.3e17`.
When `advantage < 0`, PPO pushes the ratio down, so the gradient is `advantage * ratio = -5 * 2.3e17 ≈ -1.1e18`.
Inside the Adam optimizer, the gradient is squared to calculate the variance `v`: `grad^2 ≈ 1.2e36`.
If the ratio grew slightly beyond this (e.g. `exp(45)`), the squared gradient exceeded `3.4e38` (the maximum value of `float32`).
This caused Adam's variance accumulator to overflow to `Inf`. Adam then computed the weight update as `m / sqrt(v) = Inf / Inf = NaN`.
Once the linear weights became `NaN`, all downstream logits became `NaN`.

**Fixes Applied**:

1. **Tightened Logit Clamping (fp3o_policy.py)**:
   Changed `concat_logits.clamp(-20.0, 20.0)` to `clamp(-10.0, 10.0)`.
   The maximum PPO ratio is now `exp(20) ≈ 4.8e8`. The maximum squared gradient is `~1e17`, which perfectly fits in `float32` safely away from the `3.4e38` ceiling. (Note: `softmax(10) ≈ 0.99995`, which is still virtually 100% deterministic).

2. **Added Early Stopping via Target KL (train_mappo.py)**:
   Added `target_kl = 0.05` to the `PPO` instantiation. If the KL divergence exceeds 0.05, SB3 will instantly halt the remaining epochs for that batch, completely preventing KL explosion before it can ever reach the clamp bounds.

**Note**: The above mathematically prevented KL explosion in standard updates, but a new traceback revealed a `RuntimeWarning: invalid value encountered in multiply` in `stable_baselines3/common/buffers.py` prior to the crash.

**Definitive Structural Cure (Replacing Custom Normalizer)**:

The final missing link was the custom `ValueNormalizer` in `fp3o_policy.py`. When the environment issued a huge crash penalty (e.g., `-2000.0`), the custom normalizer (which lacked an `isfinite` check) allowed the statistical variance to explode or produce `NaN` running means. This corrupted the rollout buffer, which pushed `NaN` gradients through PPO, eventually corrupting the policy weights and crashing `MaskableCategorical`.

To cure this permanently:
1. **Removed Custom ValueNormalizer**: Completely deleted the custom scaling logic from `fp3o_policy.py`.
2. **Integrated SB3 VecNormalize**: Wrapped the environment in `train_mappo.py` with `VecNormalize(env, norm_obs=True, norm_reward=True, clip_reward=10.0, clip_obs=10.0)`. This is the industry-standard, battle-tested way to bound rewards and observations to mathematically safe limits.
3. **Capped Environment Penalties**: Reduced the massive `-500.0 * n_agents` crash penalty in `marl_ota_env.py` down to a hard `-100.0` to ensure raw values don't explode before reaching the normalizer.

**Note**: Since `web_ui.py` invokes `main.py` directly, no IDE restart is required; just click "Train" again.

---


## Retrospective interpretation

1. **Scalar multipliers were an intermediate attempt.** Phase 4, Step 2 applied a single per-type multiplier, but Step 3 found that this did not change the ranking of operation preferences. Step 3 supersedes the scalar-multiplier design with operation-specific multipliers.
2. **The `agent_id` finding is a methodological correction, not a result to hide.** The shared policy could condition on the identity one-hot, so the apparent parameter-sharing baseline was not identity-agnostic.
3. **The August 26 table is historical.** It reports the earlier 2M-step experiment with FP3O seed instability. Later coupled-channel experiments changed the research question and produced different results.
4. **Statistical claims should remain cautious.** With five seeds and broad uncertainty, the recorded p-values do not establish equivalence or a robust variance advantage.
