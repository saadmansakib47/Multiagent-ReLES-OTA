# Stage C Evaluation Report — Heuristics, Unshielded Safety & Shapley (REV-08/11/12/16)

All evaluations below require **0 training runs** and are executed under the unified evaluation protocol (`20` deterministic episodes, `coupled_channel=True`, `gateway_bw_mbps=25.0`, `n_blocks=16`) via [run_stage_c_evals.py](../tools/run_stage_c_evals.py) $\to$ [stage_c_evals.json](../results/stage_c_evals.json).

---

## 1. Non-Learning Heuristic Baselines (`REV-08`, `REV-16`)

| Fleet Preset (`N`) | `random` Return (Payload, Shield) | `sequential` (`Copy`-only) Return (Payload, Shield) | `greedy` (Type-Preferred) Return (Payload, Shield) |
| :--- | :---: | :---: | :---: |
| `balanced_4` (`4`) | `-1901.13 ± 211.66` (`126,598.5 B`, `0.56%`) | **`+16.71 ± 4.75`** (`38,335.4 B`, `0.00%`) | `-146.09 ± 6.74` (`132,096.6 B`, `34.21%`) |
| `balanced_8` (`8`) | `-3882.74 ± 244.15` (`258,896.7 B`, `0.05%`) | **`+33.36 ± 6.20`** (`76,534.3 B`, `0.00%`) | `-296.63 ± 18.50` (`283,303.3 B`, `31.45%`) |
| `balanced_12` (`12`) | `-5779.14 ± 294.51` (`405,303.9 B`, `0.01%`) | **`+49.33 ± 7.90`** (`115,182.5 B`, `0.00%`) | `-447.43 ± 19.63` (`438,110.7 B`, `29.72%`) |
| `safety_heavy_8` (`8`) | `-3868.63 ± 244.67` (`258,896.7 B`, `0.05%`) | **`+29.77 ± 6.23`** (`76,534.3 B`, `0.00%`) | `-371.71 ± 12.33` (`293,378.3 B`, `59.11%`) |
| `infotainment_heavy_8` (`8`) | `-3906.85 ± 244.18` (`258,896.7 B`, `0.05%`) | **`+41.16 ± 5.65`** (`76,534.3 B`, `0.00%`) | `-99.84 ± 8.50` (`189,922.2 B`, `0.00%`) |

### Key Takeaway
- **`sequential` (`Copy`-only) outperforms every learned MARL policy** across all 5 fleet compositions (`+16.71` at `N=4`, `+33.36` at `N=8`, `+49.33` at `N=12`), because `Copy` minimizes both memory delta and shared-gateway payload (`38.3 KB` at `N=4`, `0%` shield).
- **`greedy` (type-preferred rule)** forces `Modify+Backup` on safety ECUs, inflating payload (`293.4 KB` on `safety_heavy_8`) and triggering `59.11%` shield interventions — the exact same congestion trap that hurts `FP3O-PPS`.
- **Every learned MARL policy vastly outperforms `random`** (`-1901` to `-5779`).

---

## 2. Unshielded Crash-Rate Tally (`REV-11`)

Evaluated across **200 episodes per algorithm** (`10` trained seeds $\times$ `20` episodes) on `balanced_4` with `safety_shield=False`:

| Algorithm (`Safety=False`) | Total Episodes | Crashed Episodes (`info["crash"]`) | Crash Rate | Mean Return |
| :--- | :---: | :---: | :---: | :---: |
| **`FP3O`** | `200` | `0` | `0.00%` | `-34.29` |
| **`MAPPO`** | `200` | **`20`** | **`10.00%`** | `-36.58` |
| **`IPPO`** | `200` | `0` | `0.00%` | `-22.25` |

### Key Takeaway
- Disabling the shield exposes real physical memory-budget crashes in **`MAPPO` (`10.00%` crash rate)**, confirming the shield is functionally necessary rather than cosmetic.
- Simultaneously, `FP3O` (`Safety=True` `-96.22` vs `Safety=False` `-34.29`) and `IPPO` (`-36.46` vs `-22.25`) pay a clear throughput penalty under `Safety=True` because the shield's $\alpha=0.5$ headroom threshold intervenes conservatively before $M_{\text{limit}}$ is reached.

---

## 3. Exact vs. Monte Carlo Shapley Timing (`REV-12`)

| Preset | `n_agents` | Credit Method | Sampled Steps | Time / Step |
| :--- | :---: | :--- | :---: | :---: |
| `balanced_4` | `4` | Exact Shapley ($4! = 24$ permutations) | `490` | `0.565 ms` |
| `balanced_8` | `8` | Monte Carlo Shapley ($M = 10$ permutations) | `490` | `1.290 ms` |

---

## 4. Zero-Shot OOD Generalization (`balanced_8` $\to$ Asymmetric Presets, `REV-01/03`)

- **Command to execute**: `python -u tools/run_stage_c_evals.py --only ood`
- **Status**: *Pending* (evaluates 80 saved `balanced_8` models across `safety_heavy_8` and `infotainment_heavy_8`).
