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

**Progress**: **41 / 41** runs completed (`410 / 410` seeds) — **Stage B complete**.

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
| **15** | 5 | `FP3O` | On | Off | On | `63` | `FP3O_balanced_8_Coupled_Safety_True` | `-285.42 ± 138.85` | `237,355.2` | `26.14%` | **DONE** |
| **16** | 5 | `MAPPO` | On | Off | On | `64` | `MAPPO_balanced_8_Coupled_Safety_True` | `-207.98 ± 165.43` | `185,957.9` | `24.06%` | **DONE** |
| **17** | 5 | `IPPO` | On | Off | On | `65` | `IPPO_balanced_8_Coupled_Safety_True` | `-76.55 ± 129.94` | `128,667.2` | `7.98%` | **DONE** |
| **18** | 5 | `SePS` | On | Off | On | `66` | `SEPS_balanced_8_Coupled_Safety_True` | `-151.55 ± 119.85` | `182,491.3` | `6.01%` | **DONE** |
| **19** | 6 | `FP3O` | Off | Off | On | `67` | `FP3O_balanced_8_Blind_Coupled_Safety_True` | `-233.34 ± 174.40` | `192,346.6` | `32.27%` | **DONE** |
| **20** | 6 | `MAPPO` | Off | Off | On | `68` | `MAPPO_balanced_8_Blind_Coupled_Safety_True` | `-257.00 ± 162.86` | `204,794.8` | `32.49%` | **DONE** |
| **21** | 6 | `IPPO` | Off | Off | On | `69` | `IPPO_balanced_8_Blind_Coupled_Safety_True` | `-159.47 ± 152.69` | `167,704.0` | `16.05%` | **DONE** |
| **22** | 7 | `Unshared IPPO` | On | On | On | `70` | `UNSHARED_IPPO_balanced_8_AgentID_Coupled_Safety_True` | `-283.86 ± 118.01` | `243,340.3` | `22.53%` | **DONE** |

### 3b. 12-Agent Balanced Fleet (`balanced_12`, `n_agents=12`, 3 ECUs/type)

| Run # | Sub # | Algorithm | Type Cond | Agent ID | Safety | `run_id` | Registry Key (`entry_name`) | Mean Return $\pm$ 95% CI | Payload | Shield Rate | Status |
| :---: | :---: | :--- | :---: | :---: | :---: | :---: | :--- | :---: | :---: | :---: | :---: |
| **23** | 8 | `FP3O` | On | Off | On | `71` | `FP3O_balanced_12_Coupled_Safety_True` | `-465.23 ± 199.05` | `366,998.3` | `33.46%` | **DONE** |
| **24** | 8 | `MAPPO` | On | Off | On | `72` | `MAPPO_balanced_12_Coupled_Safety_True` | `-503.42 ± 239.29` | `351,357.6` | `48.20%` | **DONE** |
| **25** | 8 | `IPPO` | On | Off | On | `73` | `IPPO_balanced_12_Coupled_Safety_True` | `-149.96 ± 198.02` | `211,538.8` | `8.11%` | **DONE** |
| **26** | 8 | `SePS` | On | Off | On | `74` | `SEPS_balanced_12_Coupled_Safety_True` | `-473.77 ± 201.09` | `383,690.8` | `31.12%` | **DONE** |
| **27** | 9 | `FP3O` | Off | Off | On | `75` | `FP3O_balanced_12_Blind_Coupled_Safety_True` | `-425.96 ± 257.53` | `319,648.6` | `40.51%` | **DONE** |
| **28** | 9 | `MAPPO` | Off | Off | On | `76` | `MAPPO_balanced_12_Blind_Coupled_Safety_True` | `-406.75 ± 262.20` | `311,949.7` | `40.19%` | **DONE** |
| **29** | 9 | `IPPO` | Off | Off | On | `77` | `IPPO_balanced_12_Blind_Coupled_Safety_True` | `-304.02 ± 248.13` | `273,782.9` | `24.32%` | **DONE** |
| **30** | 10 | `Unshared IPPO` | On | On | On | `78` | `UNSHARED_IPPO_balanced_12_AgentID_Coupled_Safety_True` | `-446.49 ± 128.92` | `379,472.3` | `17.71%` | **DONE** |

---

## 4. Batch 3 — Asymmetric Fleets & REV-11 Safety Ablation — 11 Runs

| Run # | Sub # | Preset (`n_agents`) | Algorithm | Type Cond | Agent ID | Safety | `run_id` | Registry Key (`entry_name`) | Mean Return $\pm$ 95% CI | Payload | Shield Rate | Status |
| :---: | :---: | :--- | :--- | :---: | :---: | :---: | :---: | :--- | :---: | :---: | :---: | :---: |
| **31** | 11 | `safety_heavy_8` (`8`) | `FP3O` | On | Off | On | `79` | `FP3O_safety_heavy_8_Coupled_Safety_True` | `-234.09 ± 109.67` | `208,245.2` | `17.55%` | **DONE** |
| **32** | 11 | `safety_heavy_8` (`8`) | `MAPPO` | On | Off | On | `80` | `MAPPO_safety_heavy_8_Coupled_Safety_True` | `-261.00 ± 126.61` | `211,889.1` | `24.16%` | **DONE** |
| **33** | 11 | `safety_heavy_8` (`8`) | `IPPO` | On | Off | On | `81` | `IPPO_safety_heavy_8_Coupled_Safety_True` | `-73.21 ± 125.87` | `124,518.3` | `8.13%` | **DONE** |
| **34** | 11 | `safety_heavy_8` (`8`) | `SePS` | On | Off | On | `82` | `SEPS_safety_heavy_8_Coupled_Safety_True` | `-221.33 ± 139.46` | `215,456.5` | `25.83%` | **DONE** |
| **35** | 12 | `infotainment_heavy_8` (`8`) | `FP3O` | On | Off | On | `83` | `FP3O_infotainment_heavy_8_Coupled_Safety_True` | `-331.57 ± 169.99` | `239,803.6` | `35.75%` | **DONE** |
| **36** | 12 | `infotainment_heavy_8` (`8`) | `MAPPO` | On | Off | On | `84` | `MAPPO_infotainment_heavy_8_Coupled_Safety_True` | `-418.42 ± 153.02` | `255,301.4` | `56.29%` | **DONE** |
| **37** | 12 | `infotainment_heavy_8` (`8`) | `IPPO` | On | Off | On | `85` | `IPPO_infotainment_heavy_8_Coupled_Safety_True` | `-116.41 ± 136.34` | `155,020.2` | `7.93%` | **DONE** |
| **38** | 12 | `infotainment_heavy_8` (`8`) | `SePS` | On | Off | On | `86` | `SEPS_infotainment_heavy_8_Coupled_Safety_True` | `-139.65 ± 107.84` | `183,539.2` | `6.07%` | **DONE** |
| **39** | 13 | `balanced_4` (`4`) | `FP3O` | On | Off | **Off** | `87` | `FP3O_balanced_4_Coupled_Safety_False` | `-34.29 ± 36.81` | `70,312.9` | `0.00%` | **DONE** |
| **40** | 13 | `balanced_4` (`4`) | `MAPPO` | On | Off | **Off** | `88` | `MAPPO_balanced_4_Coupled_Safety_False` | `-36.58 ± 68.51` | `60,900.7` | `0.00%` | **DONE** |
| **41** | 13 | `balanced_4` (`4`) | `IPPO` | On | Off | **Off** | `89` | `IPPO_balanced_4_Coupled_Safety_False` | `-22.25 ± 44.88` | `58,689.4` | `0.00%` | **DONE** |
