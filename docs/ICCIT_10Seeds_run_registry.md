# Stage B Run Registry — ICCIT 2026 10-Seed Experimental Sweep

Master reproducibility ledger mapping all **41 planned training runs** (13 Web UI submissions, $410$ trained seeds) to `results/training_registry.json` (`run_id`), `results/raw_seed_returns.json` (`entry_name`), and `results/action_distributions.json`.

---

## 1. Hardware, Software & Hyperparameter Setup

| Component | Exact Configuration |
| :--- | :--- |
| **OS** | `Windows-10-10.0.19045-SP0` |
| **GPU** | `NVIDIA GeForce RTX 3060` (`device="auto"` $\to$ `cuda`) |
| **Python / PyTorch** | Python `3.13.5` \| PyTorch `2.12.1+cu126` |
| **Rollout & PPO** | `n_envs=4`, `n_steps=256`, `batch_size=128`, `n_epochs=10`, `ent_coef=0.01`, `lr=3e-4` (linear), `gamma=0.99`, `gae_lambda=0.95`, `clip_range=0.2` |
| **Budget & Seeds** | `timesteps=100,000` (`100,353` env steps/seed), `seeds=10` (`0..9`), `eval_episodes=20` (deterministic, fixed eval seeds) |
| **Environment** | `n_blocks=16`, `constrained_network_mode=True`, `death_masking=True`, `coupled_channel=True`, `gateway_bw_mbps=25.0` |

**Progress**: **14 / 41** runs completed (`140 / 410` seeds) — **Batch 1 complete**.

---

## 2. Batch 1 — REV-02 $2\times 2$ Factorial Confound Isolation (`balanced_4`, `n_agents=4`) — 14 Runs

| Run # | Sub # | Algorithm | Type Cond | Agent ID | Safety | `run_id` | Registry Key (`entry_name`) | Mean Return $\pm$ 95% CI | Payload | Shield Rate | Status |
| :---: | :---: | :--- | :---: | :---: | :---: | :---: | :--- | :---: | :---: | :---: | :---: |
| **1** | 1 | `FP3O` | On | Off | On | `52` | `FP3O_balanced_4_Coupled_Safety_True` | `-96.22 ± 59.01` | `95,807.6` | `10.95%` | **DONE** |
| **2** | 1 | `MAPPO` | On | Off | On | `53` | `MAPPO_balanced_4_Coupled_Safety_True` | `-23.78 ± 46.74` | `59,775.7` | `0.00%` | **DONE** |
| **3** | 1 | `IPPO` | On | Off | On | `54` | `IPPO_balanced_4_Coupled_Safety_True` | `-36.46 ± 65.53` | `62,971.1` | `8.15%` | **DONE** |
| **4** | 1 | `SePS` | On | Off | On | `55` | `SEPS_balanced_4_Coupled_Safety_True` | `-35.94 ± 37.69` | `73,468.5` | `1.23%` | **DONE** |
| **5** | 2 | `FP3O` | Off | Off | On | `49` | `FP3O_balanced_4_Blind_Coupled_Safety_True` | `-62.09 ± 78.14` | `73,019.7` | `16.22%` | **DONE** |
| **6** | 2 | `MAPPO` | Off | Off | On | `50` | `MAPPO_balanced_4_Blind_Coupled_Safety_True` | `-72.34 ± 84.76` | `75,551.0` | `21.96%` | **DONE** |
| **7** | 2 | `IPPO` | Off | Off | On | `51` | `IPPO_balanced_4_Blind_Coupled_Safety_True` | `-60.34 ± 88.76` | `68,330.9` | `24.47%` | **DONE** |
| **8** | 3 | `FP3O` | Off | On | On | `56` | `FP3O_balanced_4_AgentID_Blind_Coupled_Safety_True` | `-62.36 ± 78.50` | `72,980.0` | `16.34%` | **DONE** |
| **9** | 3 | `MAPPO` | Off | On | On | `57` | `MAPPO_balanced_4_AgentID_Blind_Coupled_Safety_True` | `-125.25 ± 90.39` | `95,722.4` | `39.41%` | **DONE** |
| **10** | 3 | `IPPO` | Off | On | On | `58` | `IPPO_balanced_4_AgentID_Blind_Coupled_Safety_True` | `-60.51 ± 88.94` | `68,248.1` | `24.48%` | **DONE** |
| **11** | 3 | `Unshared IPPO` | Off | On | On | `59` | `UNSHARED_IPPO_balanced_4_AgentID_Blind_Coupled_Safety_True` | `-108.56 ± 53.21` | `103,199.4` | `15.67%` | **DONE** |
| **12** | 4 | `FP3O` | On | On | On | `60` | `FP3O_balanced_4_AgentID_Coupled_Safety_True` | `-91.94 ± 59.44` | `93,773.1` | `12.55%` | **DONE** |
| **13** | 4 | `MAPPO` | On | On | On | `61` | `MAPPO_balanced_4_AgentID_Coupled_Safety_True` | `-23.78 ± 46.74` | `59,775.4` | `0.00%` | **DONE** |
| **14** | 4 | `IPPO` | On | On | On | `62` | `IPPO_balanced_4_AgentID_Coupled_Safety_True` | `-36.46 ± 65.53` | `62,971.1` | `8.15%` | **DONE** |

---

## 3. Batch 2 — REV-01 + REV-04 Non-Bijective Scaled Fleets (`balanced_8`, `balanced_12`) — 16 Runs

### 3a. 8-Agent Balanced Fleet (`balanced_8`, `n_agents=8`, 2 ECUs/type)

| Run # | Sub # | Algorithm | Type Cond | Agent ID | Safety | `run_id` | Registry Key (`entry_name`) | Mean Return $\pm$ 95% CI | Payload | Shield Rate | Status |
| :---: | :---: | :--- | :---: | :---: | :---: | :---: | :--- | :---: | :---: | :---: | :---: |
| **15** | 5 | `FP3O` | On | Off | On | — | `FP3O_balanced_8_Coupled_Safety_True` | — | — | — | PENDING |
| **16** | 5 | `MAPPO` | On | Off | On | — | `MAPPO_balanced_8_Coupled_Safety_True` | — | — | — | PENDING |
| **17** | 5 | `IPPO` | On | Off | On | — | `IPPO_balanced_8_Coupled_Safety_True` | — | — | — | PENDING |
| **18** | 5 | `SePS` | On | Off | On | — | `SEPS_balanced_8_Coupled_Safety_True` | — | — | — | PENDING |
| **19** | 6 | `FP3O` | Off | Off | On | — | `FP3O_balanced_8_Blind_Coupled_Safety_True` | — | — | — | PENDING |
| **20** | 6 | `MAPPO` | Off | Off | On | — | `MAPPO_balanced_8_Blind_Coupled_Safety_True` | — | — | — | PENDING |
| **21** | 6 | `IPPO` | Off | Off | On | — | `IPPO_balanced_8_Blind_Coupled_Safety_True` | — | — | — | PENDING |
| **22** | 7 | `Unshared IPPO` | On | On | On | — | `UNSHARED_IPPO_balanced_8_AgentID_Coupled_Safety_True` | — | — | — | PENDING |

### 3b. 12-Agent Balanced Fleet (`balanced_12`, `n_agents=12`, 3 ECUs/type)

| Run # | Sub # | Algorithm | Type Cond | Agent ID | Safety | `run_id` | Registry Key (`entry_name`) | Mean Return $\pm$ 95% CI | Payload | Shield Rate | Status |
| :---: | :---: | :--- | :---: | :---: | :---: | :---: | :--- | :---: | :---: | :---: | :---: |
| **23** | 8 | `FP3O` | On | Off | On | — | `FP3O_balanced_12_Coupled_Safety_True` | — | — | — | PENDING |
| **24** | 8 | `MAPPO` | On | Off | On | — | `MAPPO_balanced_12_Coupled_Safety_True` | — | — | — | PENDING |
| **25** | 8 | `IPPO` | On | Off | On | — | `IPPO_balanced_12_Coupled_Safety_True` | — | — | — | PENDING |
| **26** | 8 | `SePS` | On | Off | On | — | `SEPS_balanced_12_Coupled_Safety_True` | — | — | — | PENDING |
| **27** | 9 | `FP3O` | Off | Off | On | — | `FP3O_balanced_12_Blind_Coupled_Safety_True` | — | — | — | PENDING |
| **28** | 9 | `MAPPO` | Off | Off | On | — | `MAPPO_balanced_12_Blind_Coupled_Safety_True` | — | — | — | PENDING |
| **29** | 9 | `IPPO` | Off | Off | On | — | `IPPO_balanced_12_Blind_Coupled_Safety_True` | — | — | — | PENDING |
| **30** | 10 | `Unshared IPPO` | On | On | On | — | `UNSHARED_IPPO_balanced_12_AgentID_Coupled_Safety_True` | — | — | — | PENDING |

---

## 4. Batch 3 — Asymmetric Fleets & REV-11 Safety Ablation — 11 Runs

| Run # | Sub # | Preset (`n_agents`) | Algorithm | Type Cond | Agent ID | Safety | `run_id` | Registry Key (`entry_name`) | Mean Return $\pm$ 95% CI | Payload | Shield Rate | Status |
| :---: | :---: | :--- | :--- | :---: | :---: | :---: | :---: | :--- | :---: | :---: | :---: | :---: |
| **31** | 11 | `safety_heavy_8` (`8`) | `FP3O` | On | Off | On | — | `FP3O_safety_heavy_8_Coupled_Safety_True` | — | — | — | PENDING |
| **32** | 11 | `safety_heavy_8` (`8`) | `MAPPO` | On | Off | On | — | `MAPPO_safety_heavy_8_Coupled_Safety_True` | — | — | — | PENDING |
| **33** | 11 | `safety_heavy_8` (`8`) | `IPPO` | On | Off | On | — | `IPPO_safety_heavy_8_Coupled_Safety_True` | — | — | — | PENDING |
| **34** | 11 | `safety_heavy_8` (`8`) | `SePS` | On | Off | On | — | `SEPS_safety_heavy_8_Coupled_Safety_True` | — | — | — | PENDING |
| **35** | 12 | `infotainment_heavy_8` (`8`) | `FP3O` | On | Off | On | — | `FP3O_infotainment_heavy_8_Coupled_Safety_True` | — | — | — | PENDING |
| **36** | 12 | `infotainment_heavy_8` (`8`) | `MAPPO` | On | Off | On | — | `MAPPO_infotainment_heavy_8_Coupled_Safety_True` | — | — | — | PENDING |
| **37** | 12 | `infotainment_heavy_8` (`8`) | `IPPO` | On | Off | On | — | `IPPO_infotainment_heavy_8_Coupled_Safety_True` | — | — | — | PENDING |
| **38** | 12 | `infotainment_heavy_8` (`8`) | `SePS` | On | Off | On | — | `SEPS_infotainment_heavy_8_Coupled_Safety_True` | — | — | — | PENDING |
| **39** | 13 | `balanced_4` (`4`) | `FP3O` | On | Off | **Off** | — | `FP3O_balanced_4_Coupled_Safety_False` | — | — | — | PENDING |
| **40** | 13 | `balanced_4` (`4`) | `MAPPO` | On | Off | **Off** | — | `MAPPO_balanced_4_Coupled_Safety_False` | — | — | — | PENDING |
| **41** | 13 | `balanced_4` (`4`) | `IPPO` | On | Off | **Off** | — | `IPPO_balanced_4_Coupled_Safety_False` | — | — | — | PENDING |
