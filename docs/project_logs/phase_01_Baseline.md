# Phase 1 — Single-Agent ReLES-OTA Baseline

**Period:** Before the multi-agent expansion (exact implementation dates are not recorded in the supplied sources).  
**Source:** August 9, 2026 thesis progress report.

## Objective

Establish a single-agent reference environment by reproducing the original ReLES-OTA cost model before extending the problem to a fleet of cooperating ECU agents.

## Implementation

- Implemented a single-agent Gymnasium environment in `ota_env.py`.
- Replicated the ReLES-OTA cost model, including:
  - Firmware encoding cost.
  - Transmission cost using a stochastic truncated-Gaussian latency model.
  - Memory overhead.
- Parameterized the environment using a generic network configuration.
- Implemented random-action and sequential-order baselines for comparison.
- Trained and evaluated a single-agent PPO policy.

## Result

- Established an upper-bound reference return of approximately **−18** for the single-agent baseline.
- This environment remained in `ota_env.py` when Phase 2 introduced the separate multi-agent implementation in `marl_ota_env.py`.

## Role in the research progression

Phase 1 established the single-agent optimization baseline. Phase 2 generalized the setting to concurrent ECU agents, each with its own firmware-block state and action mask, turning the original scheduling problem into a cooperative multi-agent problem.

## Source limitations

The progress report does not provide the exact Phase 1 implementation date, PPO hyperparameters, number of training seeds, detailed evaluation protocol, or raw result logs. Those details should not be inferred from the approximate reference return.
