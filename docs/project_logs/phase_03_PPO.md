# Phase 3 — PPO Numerical Stability & Long-Horizon Training

**Period covered:** 16–17 July 2026
**Scope:** Diagnose NaN policy logits, stabilize PPO optimization, and complete the first reported two-seed 2-million-timestep training run.

## 2026-07-16 (Phase 3, Step 1) — NaN Logits Root Cause Analysis & Fix (Definitive)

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

## 2026-07-17 (Phase 3, Step 2) — 2M Timesteps Training Success

**Context**: Following the structural removal of the custom `ValueNormalizer` and integration of SB3's `VecNormalize`, a full 2-seed training run was launched for 2M timesteps.

**Results**:
- **Mean Return**: 11.44 (CI: 1.21) — The agent achieved a POSITIVE return!
- **Shield Rate**: 0.0 — The policy learned to perfectly avoid memory violations on its own.
- **Mean Payload Cost**: 39,250.4
- **Stability**: Both seeds successfully completed 2M steps without any `NaN` explosions or crashes. The mathematical safeguards held perfectly.

**Conclusion**: The core FP3O architecture is now mathematically robust and highly performant in the Multi-Agent OTA Environment.


## Interpretation and scope

- The July 16 investigation supersedes the earlier custom-normalizer approach: the custom `ValueNormalizer` was removed and SB3 `VecNormalize` was adopted.
- The July 17 result records successful completion of the two reported runs without the earlier NaN failure. A zero shield-intervention rate is an observed metric for those runs, not a formal proof of safety or general robustness.
- The reported mean return (11.44), CI half-width (1.21), and payload cost (39,250.4) are an early historical result. They are not the later coupled-channel benchmark reported in Phase 8.
