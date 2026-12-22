# Research Findings — MA-ReLES-OTA Multi-Agent Experiments

*Comprehensive empirical findings from Phase 4 (historical confound discovery) through Phase 10 / Stage B (41-run, 410-seed ICCIT/VEHITS 2027 remediation sweep).*

---

## Part I — Historical Motivation (Phase 4 Confound Discovery)

1. **Homogeneous Fleet Baseline (Phase 4, Step 1)**: With identical per-ECU cost functions, `IPPO` (`12.85`) and `MAPPO` (`12.85`) slightly outperformed `FP3O` (`11.44`), because a shared head receives $4\times$ more gradient updates per step when all ECUs share the same optimal `Copy` policy.
2. **Uniform Cost Multipliers Fail (Phase 4, Steps 2–3)**: Scaling all operations uniformly by ECU type (`1.5×` engine, `0.7×` infotainment) kept the ordinal ranking `Copy < Modify < MB` unchanged while injecting conflicting gradient magnitudes into the shared backbone.
3. **Per-Operation Multipliers & `agent_id` Confound (Phase 4, Step 4)**: Introducing contradictory per-operation multipliers (`ECU_CFG["per_op_multipliers"]`) forced genuine heterogeneity, yet `IPPO` (`16.71`) still beat `FP3O` (`8.68`) when `agent_id` was present in observations — because `agent_id` allowed a shared head to memorize per-agent policies while retaining $4\times$ sample efficiency.

---

## Part II — Phase 10 / Stage B Empirical Findings (41 Runs, 410 Seeds, 25 Mbps Coupled Gateway)

All Stage B experiments were executed under unified settings (`n_envs=4`, `n_steps=256`, `batch_size=128`, `100,000` timesteps/seed, `10` seeds/run, `20` deterministic eval episodes/seed, `constrained_network_mode=True`, `coupled_channel=True`, `gateway_bw_mbps=25.0`, `NVIDIA GeForce RTX 3060`). Full raw metrics and `run_id` mappings are recorded in [ICCIT_10Seeds_run_registry.md](ICCIT_10Seeds_run_registry.md) and [statistical_report.json](../results/statistical_report.json).

---

### Finding 1: Type-Head Specialization Works Behaviorally — Yet Hurts Return Under 25 Mbps Gateway Congestion

**Scope**: All non-bijective scaled fleets (`balanced_8`, `balanced_12`, `safety_heavy_8`, `infotainment_heavy_8`; `Type=On`, `AgentID=Off`, `Safety=On`).

| Fleet (`N`) | `IPPO` Mean $\pm$ CI (IQM) | `MAPPO` Mean $\pm$ CI (IQM) | `FP3O-PPS` Mean $\pm$ CI (IQM) | `SePS` Mean $\pm$ CI (IQM) | Welch $p$ (`FP3O` vs `IPPO`) | Hedges' $g$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `balanced_8` (`8`) | **-76.55 ± 129.94** (`-18.16`) | `-207.98 ± 165.43` (`-192.92`) | `-285.42 ± 138.85` (`-286.35`) | `-151.55 ± 119.85` (`-129.48`) | `0.0231` | `-1.06` |
| `balanced_12` (`12`) | **-149.96 ± 198.02** (`-84.44`) | `-503.42 ± 239.29` (`-606.59`) | `-465.23 ± 199.05` (`-505.94`) | `-473.77 ± 201.09` (`-499.27`) | `0.0205` | `-1.09` |
| `safety_heavy_8` (`8`) | **-73.21 ± 125.87** (`-12.45`) | `-261.00 ± 126.61` (`-293.08`) | `-234.09 ± 109.67` (`-232.77`) | `-221.33 ± 139.46` (`-228.03`) | `0.0430` | `-0.93` |
| `infotainment_heavy_8` (`8`) | **-116.41 ± 136.34** (`-83.51`) | `-418.42 ± 153.02` (`-487.53`) | `-331.57 ± 169.99` (`-349.64`) | `-139.65 ± 107.84` (`-129.56`) | `0.0391` | `-0.96` |

#### Analysis
1. **Behavioral specialization is real (`REV-10`)**: Contingency $\chi^2$ and Jensen-Shannon divergence tests on `action_distributions.json` prove `FP3O-PPS` ($\chi^2 = 1278\text{–}4455, p \approx 0$, `max JSD = 0.039–0.262`) and `SePS` ($\chi^2 = 985\text{–}7946, p \approx 0$, `max JSD = 0.034–0.367`) learn strongly divergent per-ECU-type policies. By contrast, `IPPO` and `MAPPO` remain nearly uniform across types ($\chi^2 < 3.7, p > 0.72$, `max JSD <= 0.0003`).
2. **Why full-sharing `IPPO` still wins on return**: Under tight 25 Mbps shared-gateway contention and a `100k`-step training budget:
   - `IPPO` pools all $N$ agents' experiences into one actor head ($N\times$ sample efficiency), learns compact `Copy`-heavy schedules (`128.7 KB` at `N=8`, `211.5 KB` at `N=12`), and triggers the supervisory shield only **~8.0%** of steps.
   - `FP3O-PPS` splits actor-head updates across 4 ECU heads ($1/4$ sample efficiency per head) and drives safety-critical ECUs toward heavier `Modify+Backup` operations (`237.4 KB` at `N=8`, `367.0 KB` at `N=12`), inflating gateway congestion latency and shield overrides (**26.1%–35.8%**).
3. **Implication for the Paper**: Rather than claiming FP3O-PPS universally dominates, the empirical evidence establishes a **sample-efficiency vs. specialization trade-off**: when coupled bandwidth penalizes large payloads and training budgets are finite, full parameter sharing (`IPPO`) delivers large, statistically significant gains ($g \approx -1.0$) over specialized heads (`FP3O-PPS`).

---

### Finding 2: Complete Elimination of Parameter Sharing (`Unshared IPPO`) Collapses With Fleet Scale (`REV-04`)

| Fleet (`N`) | `Unshared IPPO` Mean $\pm$ CI | IQM | Payload (B) | Shield Rate | Collapse Rate (`< 0`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `balanced_4` (`4`, Blind+ID) | `-108.56 ± 53.21` | `-94.88` | `103,199.4` | `15.67%` | `10/10` |
| `balanced_8` (`8`, Type+ID) | `-283.86 ± 118.01` | `-308.13` | `243,340.3` | `22.53%` | `9/10` |
| `balanced_12` (`12`, Type+ID) | `-446.49 ± 128.92` | `-433.84` | `379,472.3` | `17.71%` | `10/10` |

**Analysis**: Giving each ECU its own completely independent network (`N` private backbones and heads) suffers severe sample-efficiency degradation as $N$ grows (`-108.6` $\to$ `-283.9` $\to$ `-446.5`) and produces the highest payloads across every fleet size. Moreover, `Unshared IPPO` is structurally tied to `N` via its `agent_id` routing table and cannot generalize zero-shot to unseen fleet sizes (`REV-03`). **Parameter sharing is therefore necessary — the central design question is sharing granularity, not whether to share.**

---

### Finding 3: $2\times 2$ Factorial Isolation at $N=4$ Exposes Critic Sensitivity to Raw `agent_id` (`REV-02`, `REV-03`)

On the legacy bijective fleet (`balanced_4`, 1 agent/type):
- **`MAPPO` (`Type=On, ID=Off`)** achieved the best Batch 1 return (`-23.78 ± 46.74`, IQM `-4.93`, `0.00%` shield rate, `59.8 KB` payload), beating `FP3O-PPS` (`-96.22 ± 59.01`, $p_W = 0.0438, g = -0.93$).
- **`SePS` (`Type=On, ID=Off`)** achieved `-35.94 ± 37.69` with the lowest variance (`±37.69`) and `1.23%` shield rate, outperforming `FP3O-PPS` (`-96.22`) at $N=4$ and $N=8$ (`-151.55` vs `-285.42`).
- **Adding `Agent ID` without semantic types** severely degraded `MAPPO` (`-72.34` $\to$ `-125.25`, shield rate `21.96%` $\to$ `39.41%`), whereas `IPPO` was invariant (`-60.34` vs `-60.51`). Raw index tokens without semantic structure destabilize centralized critics.
- **Blind (`Type=Off, ID=Off`) vs. Type-Conditioned (`Type=On, ID=Off`)**: Without type conditioning, `FP3O`, `MAPPO`, and `IPPO` show statistically indistinguishable returns at $N=4$ (`-60.34` to `-72.34`, $p_W > 0.84$, `max JSD <= 0.0003`), confirming the behavioral equivalence of blind shared policies.

---

### Finding 4: Centralized Critic (`MAPPO`) Degrades Faster Than Decentralized Critic (`IPPO`) at $N \ge 8$

While `MAPPO` led at $N=4$ (`-23.78`), at $N=8$ (`-207.98`), $N=12$ (`-503.42`, `48.20%` shield), `safety_heavy_8` (`-261.00`), and `infotainment_heavy_8` (`-418.42`, `56.29%` shield), `MAPPO` consistently trailed `IPPO` (`-76.55`, `-149.96`, `-73.21`, `-116.41`). As fleet size grows, the global state `V(s)` grows in dimensionality and variance under coupled congestion, causing centralized critic value-estimation noise to destabilize actor updates within 100k steps.

---

### Finding 5: Unshielded Ablation Reveals Conservative Shield Trade-off (`REV-11`)

On `balanced_4` (`Type=On, ID=Off`), disabling the supervisory projection shield (`Safety=False`) produced higher mean returns for `FP3O` (`-34.29 ± 36.81` vs `-96.22 ± 59.01`) and `IPPO` (`-22.25 ± 44.88` vs `-36.46 ± 65.53`), while `MAPPO` shifted from `-23.78` to `-36.58`. When `Safety=True`, the projection threshold (`alpha=0.5` of remaining memory headroom) frequently overrides high-overhead `Modify+Backup` proposals (`10.95%` for `FP3O`), slowing block completion and increasing cumulative gateway penalties. Evaluating exact unshielded crash frequency (`info["crash"]`) in Stage C will quantify the exact safety-vs-throughput Pareto frontier.
