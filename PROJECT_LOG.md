# Project Log & Engineering Milestone Directory

This directory documents the research and engineering milestones of **MA-ReLES-OTA**. This file serves as the central navigation index. Detailed technical discussions, experimental results, and implementation records are maintained in the modular logs under [`docs/project_logs/`](docs/project_logs/).

---

## Milestone Timeline & Navigation Index

| Milestone | Date | Focus & Scope | Detailed Log | Status |
| :--- | :--- | :--- | :--- | :--- |
| **Phase 10** | **2026-11-20** | **ICCIT 2026 Peer Review Audit & Systematic Remediation Roadmap** | [Phase 10](docs/project_logs/phase_10_ICCIT.md) | **ACTIVE** |
| **Phase 9** | 2026-09-21 | TMLR Desk Review & Multi-Agent Fleet Scalability ($N=8, 12$) | [Phase 9](docs/project_logs/phase_09_TMLR.md) | Completed |
| **Phase 8** | 2026-09-11 | 5-Seed Coupled Channel Benchmark & Representation Interference | [Phase 8](docs/project_logs/phase_08_BenchmarkAnalysis.md) | Completed |
| **Phase 7** | 2026-09-03 | Constrained Coupled Channel & Gateway Contention Architecture | [Phase 7](docs/project_logs/phase_07_CoupledChannel.md) | Completed |
| **Phase 6** | 2026-09-01 | Codebase Standardization & Type Conditioning Ablation Switch | [Phase 6](docs/project_logs/phase_06_CodebaseStandardization.md) | Completed |
| **Phase 5** | 2026-08-29 | IEEE VTC 2027 Conference Paper Drafting & Log Extraction | [Phase 5](docs/project_logs/phase_05_LogExtraction.md) | Completed |
| **Phase 4** | 2026-08-06 | 5-Seed Scaling, ECU Heterogeneity & Agent-ID Confound Discovery | [Phase 4](docs/project_logs/phase_04_Heterogeneity.md) | Completed |
| **Phase 3** | 2026-07-17 | SB3 VecNormalize Integration & Numerical Stability Success | [Phase 3](docs/project_logs/phase_03_PPO.md) | Completed |
| **Phase 2** | 2026-07-15 | Action Masking, Entropy Schedules & Invalid Penalty Tuning | [Phase 2](docs/project_logs/phase_02_MultiAgent.md) | Completed |
| **Phase 1** | 2026-07-09 | PPO Rollout Bottleneck Fixes & Safety Shield Corrections | [Phase 1](docs/project_logs/phase_01_Baseline.md) | Completed |

---

## Active Milestone: Phase 10 (ICCIT 2026 Peer Review Remediation)

The paper submitted to ICCIT 2026 (Paper ID 1206: *All You Need Is Type Conditioning: Parameter Sharing vs. Specialization for Safety-Constrained Heterogeneous Automotive OTA Update Scheduling*) received reviews from three referees. Reviewer #2 provided detailed methodological feedback identifying areas requiring further investigation and stronger experimental validation.

### Summary of Priority Actions

1. **Bijective Confound Elimination**: Scale evaluations from $N=4$ to $N=8$ and $N=12$, with multiple interchangeable ECUs per type.
2. **Factorial Confound Isolation**: Execute a $2 \times 2$ factorial experiment (`Agent ID: On/Off` × `Type: On/Off`) on matched seeds to separate identity memorization from type conditioning.
3. **Statistical Power Expansion**: Increase benchmarks from 5 to at least 10 seeds; report TOST equivalence testing, Interquartile Mean (IQM), and bootstrap 95% confidence intervals.
4. **Architectural Baselines**: Add fully independent networks (unshared IPPO) and an established heterogeneous MARL baseline (HAPPO or SePS).
5. **Safety Metric Reframing**: Report the **Autonomous Shield Intervention Rate (%)** and conduct unshielded boundary stress tests instead of relying on mechanical "0% violations" claims.
6. **Empirical Policy Divergence**: Plot per-type action-selection frequency distributions ($P(\text{Copy})$, $P(\text{Modify})$, $P(\text{MB})$) to examine whether ECU classes learn distinct operational behaviors.

The complete itemized matrix of reviewer findings and the remediation roadmap are documented in [Phase 10: ICCIT Review Audit](docs/project_logs/phase_10_ICCIT.md).

---

## Documentation Quick Links

- [Research Overview & Domain Background](docs/research_explanation.md)
- [Key Empirical Research Findings](docs/research_findings.md)
- [Interpretation & Practical Discussion](docs/interpretation.md)
