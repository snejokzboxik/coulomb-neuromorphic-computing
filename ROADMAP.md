# Research roadmap

[Current study](reports/THREE_RU.md) · Use the original five electrodes. Prioritize reservoir readout, field training and reproducible paired-pulse response. Keep large-N extrapolation and Ising networks outside this study.

The question is how dissipation, electrostatic control and many-body dynamics determine which functions a charged particle ensemble can implement in air. Physical reservoir computing and trainable physical neural networks have equal standing. Spiking and oscillatory networks remain exploratory.

|Milestone|Scope|Status / decision gate|
|---|---|---|
|V0.1 — Pilot study|Tagged simulation archive (`v0.1-pilot-study`)|Archived unchanged; preserves original input and result history|
|V0.2 — Numerical validation|WP1 + vertical-trap baseline (`v0.2-numerical-study`)|Completed five-electrode collocation field, independent DOP853 checks, causal RC/PNN/2T/SNN surveys, 13 multi-panel figures, clean-run replay and Russian report; open follow-up in #28|
|V0.3 — Reservoir computing|WP2|Initial benchmarks, controls and reload-transfer results logged in V0.2; replication and supervisor-approved benchmark set remain open (#5–#8, #29)|
|V0.4 — Nonlinear dynamics and control|WP3–WP5|Initial 2T phase-slip, Oseen retune, PNN gain ablation and Lyapunov probes logged; unsteady gas coupling and held-out coupling disentanglement remain open (#9–#17, #30–#31)|
|V0.5 — Scaling and robustness|WP6–WP7|Initial runs to N = 512 and 1–20% dispersion tables logged; finite-size, image-force and fluid reassessments remain open (#18–#23, #32)|
|V0.6 — Experimental validation|WP8, blocked|Approved trap boundaries, verified fields and synchronized trajectories (#24–#26)|
|V1.0 — Publication-ready research|Evidence review|Independent reproduction, limits, literature and priority assessment (#27)|

The V0.2 field model solves five finite cylindrical conductors in the geometry of Rybin et al. (2025) by boundary collocation, with unspecified rod lengths and housing kept as explicit hypotheses. Hardware availability and voltage limits still require experimental review. Scaling covers N = 1, 2, 4, 8, 16, 32, 64, 128, 256 and 512. No monotonic scaling, advantage of internal coupling, Ising mapping or benefit from chaos is assumed.

[Detailed task register](RESEARCH_TASKS.md) · [V0.2 report (RU)](reports/V02_RU.md) · [Live milestones](https://github.com/snejokzboxik/coulomb-neuromorphic-computing/milestones)
