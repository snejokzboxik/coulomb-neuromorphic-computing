# Research roadmap

[Audit of PR #34](reports/INDEPENDENT_AUDIT_RU.md) · [Corrected PRC estimates](reports/BENCHMARK_AUDIT_RU.md) · [Laboratory gates](reports/EXPERIMENTAL_FEASIBILITY_RU.md)

The next decision is whether a calibrated trap can realize the simulated signal and observation protocol. Hardware feasibility remains open. Prioritize repeatability and matched readout budgets over digital rankings.

## Archived numerical work

|Series|Evidence|Boundary|
|---|---|---|
|V0.1|[Pilot](reports/RESULTS_RU.md) and [WP1 replay](reports/REPRODUCTION.md)|Idealized field, sensitive to mismatch|
|V0.2|[Vertical trap and extensions](reports/V02_RU.md), [corrected subsets](reports/AUDIT_V02_RU.md)|Use matching source versions for old data|
|Five electrodes|[Three architectures](reports/THREE_RU.md)|One to eight particles, no inferred capacity limit|
|V0.3|[Trainable physical networks](reports/V03_FINAL_RU.md)|Continuous PNN protocol only|
|V0.4|[Physical reservoir computing](reports/V04_FINAL_RU.md)|Purely numerical; recalibration required across devices|

## Open scientific gates

- **WP1 / WP2** — replicate the audited model independently. Agree on temporal tasks, match readouts and retain failed preparations when testing transfer.
- **WP3** — separate tuning of gain, operating point and internal couplings. Evaluate calibration across independent devices before claiming portability.
- **WP4 / WP5** — validate bandwidth, perturbations and recovery. For SNN require reset and propagation controls. ONN and Ising studies remain historical.
- **WP6 / WP7** — justify loading and tracking before scaling. The 512-particle simulations do not demonstrate physical capacity. Separate frozen and recalibrated performance.
- **WP8** — blocked until geometry, measured voltages and optical calibration are approved. Compare simulated and measured trajectories before any device claim.
- **Review** — reconcile independent results and prior work before deciding on a paper.

[Tasks](RESEARCH_TASKS.md) · [Milestones](https://github.com/snejokzboxik/coulomb-neuromorphic-computing/milestones) · [Archives](docs/CONSOLIDATION.md)
