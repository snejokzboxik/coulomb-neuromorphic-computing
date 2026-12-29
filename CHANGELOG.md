# Change log

## Independent audit of PR #34

Updated forecast normalization, input derivatives, viscosity scaling, IPC screening and device seeds. Added controlled replay, matched slot tests and long-window diagnostics. Historical outputs remain separate. The [atlas](reports/FIGURES_REDESIGN_RU.md) supersedes the original diagrams.

## V0.4 — Comprehensive Physical Reservoir Computing study (`v04-reservoir-computing`)

- Added isolated, reproducible PRC pipeline (`configs/v04/prc.json`, `run_prc04.py`, `experiments/v04/*.py`) reusing `src/v02/motion.py` without modifying historical archives.
- Verified `25/25` physics, bitwise causality (all 6 encodings with and without causal 1st-order LPF), leak-free Ridge/PCA, and surrogate-thresholded IPC checks; confirmed `O(h^-2)` convergence and `DOP853` agreement (`max <= 0.66 µm`, `corr >= 0.99999996` up to `N = 8`).
- Published 18 CSV tables and `environment.json` in `data/v04/`, 8 Physical Review–style multi-panel figures in `figures/v04/`, 28 verified primary BibTeX entries in `literature/v04.bib`, and 8 Russian scientific reports (`reports/V04_*_RU.md`).
- Key findings: Coulomb coupling is causally required (`uncoupled_free` collapses, `uncoupled_pinned` loses memory & nonlinearity); exact tangent linearization separates memory–nonlinearity (`IPC_nl: 0.206 vs 0.018` at `D = 6`, Holm `p = 0.0112`); peak capacity at `55 Hz` occurs in the damped regular regime (`λ_cond = -0.0105/cyc`); polydispersity (up to 10%) and Oseen coupling destroy frozen weights yet improve recalibrated capacity (`MC = 4.33` and `3.89`); gentle driver LPF (`0.5–5 ms`) preserves performance.
- Added `tests/test_prc04.py`, updated `tests/smoke.py` and `.github/workflows/checks.yml`.
- Added Physical Review–style experimental schematics kit (`experiments/v04_exp/make_exp_figures.py`, `data/v04_exp/*.csv`, `figures/v04_exp/*.{pdf,svg,png}`, editable TikZ/Circuitikz sources in `figures/v04_exp/sources/`, and `reports/V04_EXP_DIAGRAMS_RU.md`): orthographic apparatus, 6 control-mode electrical schematics (with independent `E1`/`E3` HV channels in Dipole+DC), exact V0.4 waveforms with detailed Time Coding zoom, and universal 4-channel programmable architecture. Conceptual proposed design only; previous numerical data untouched.

## Post-V0.3 consolidation

- Merged audited dynamics and five-electrode studies with historical main extensions. Kept versioned data and tags. Earlier change entries record contemporary claims. Consult the [audit](reports/AUDIT_V02_RU.md) before using old metrics.
- Indexed [Markdown reports](reports/README.md), preserved distinct WP1 figures and retired duplicate HTML exports.
- Added archived figure checks and report coverage checks. No new simulation campaign.

## Unreleased

- Added independent high-order curved 3D FEM electrostatic validation (`experiments/v02/fem_validate.py`, `experiments/v02/fem_plot.py`, `requirements-fem.txt` pinning `ngsolve==6.2.2608`), four comparison tables (`data/v02/fem_*.csv`), figure `14_fem_validation.{png,svg}` and `test_fem_validation` in `tests/test_v02.py`. Verified `0.25–0.74%` mean interior field agreement vs `bem_fine`, `0.062%` equilibrium `z₀` match, identical 2T phase-slip switching (`-1.000`) and consistent `N = 8` RC capacity (`MC₁₀ = 5.64` vs `5.79`, `IPC₂ = 3.26` vs `3.25`).
- Added sharp-edge locally refined 3D curved FEM (`experiments/v02/fem_edge_refine.py`, `25–35 µm` cap rim, `45–55 µm` rod rims, `300 µm` inner zone, `data/v02/fem_edge_refined.csv`): converged to 5 digits (`Ez(0.4) = 0.46796–0.46800`, max interior diff vs `bem_fine` `0.55–0.81%`).
- Added 9-electrode extended Trainable PNN (`experiments/v02/pnn_extended.py`, `data/v02/pnn_jacobian_9ch.csv`, `pnn_extended.csv`, `figures/v02/15_pnn_extended.{png,svg}`): Hessian control rank rises `5 → 9`, locked-gain `field_only` beats `gain_only` on `moons` (`0.009` vs `0.032`) and `regression` (`0.443` vs `0.477`) at `σ = 0`, and `tuned` beats `gain_only` across `0–2 µm` camera noise.
- Added excitable self-resetting SNN neuron (`experiments/v02/snn_excitable.py`, `data/v02/snn_*.csv`, `figures/v02/16_snn_excitable.{png,svg}`): pinned planar `60 µm` SiO₂ pair exhibits quantized `180°` flip (`I_th = 208.6 V`, `25 ms` pulse, autonomous `C_yy → 0` self-reset, `150–200 ms` refractory period, inhibitory cancellation, DOP853 match `3.89 × 10⁻³`, `20/20` quiet & firing at `296 K` and `1%` dispersion).
- Added 2T oscillator atlas, disorder retuning, and coupled ONN/Ising benchmarks (`experiments/v02/onn_ising_sweep.py`, `data/v02/onn_*.csv`, `figures/v02/17_onn_ising.{png,svg}`): 768-trajectory atlas, amplitude retuning raising `q = 1%` survival `9/24 → 17/24 (71%)`, and programmable bilinear electrical coupling (`k_coup = -250 s⁻²/mm`, `296 K`) reaching `100%` `M = 2` locking, `14/24 (58.3%)` `M = 4` Hopfield recall, and `75.9–100%` `M = 4` Max-Cut ground-state rates.
- Added full 6/6 SNN parameter sweep, Oseen verification, and passive cascade limit (`experiments/v02/snn_full_sweep.py`, `data/v02/snn_param_atlas.csv`, `snn_v2_criteria.csv`, `snn_cascade.csv`, `figures/v02/18_snn_cascade.{png,svg}`): `108/392` regimes pass full `6/6` criteria (`5` at nominal `d = 40 µm`), flagship `40 µm` neuron integrates two `0.72×` pulses into a full `180°` flip at `gap = 0` and survives pair Oseen coupling in `DOP853` with zero retuning, while passive inter-well Coulomb coupling decays as `1/D⁵` (`≤0.169°` at `D ≥ 1.0 mm`).
- Added deep 160-eval 2-stage adaptive 9-channel PNN optimization and device-transfer study (`experiments/v02/pnn_deep_opt.py`, `data/v02/pnn_deep_opt.csv`, `pnn_deep_paired.csv`, `figures/v02/19_pnn_deep_opt.{png,svg}`): all four tasks show 95% paired CIs of `tuned − gain_only` strictly below zero at `σ = 0.0` and `0.5 µm` (`regression` `0.378` vs `0.587`, `−0.209`), and unseen disordered `N = 4` transfer improves to `0.526 (22/25)` at `1%` and `0.559 (17/25)` at `2%` dispersion.
- Updated `literature/V02_REVIEW_RU.md` and `literature/v02.bib` with prior hybrid electrodynamic-optical Ising trap papers (Soboleva et al., 2024–2026), levitated mechanical parametrons (Frimmer et al., 2019), and trapped-ion quantum Ising simulators (Monroe et al., 2021).

## [v0.2-numerical-study](https://github.com/snejokzboxik/coulomb-neuromorphic-computing/tree/v0.2-numerical-study)

- Replaced the ideal sector approximation with a five-electrode boundary-collocation electrostatic solver for the vertical four-rod quadrupole geometry and SiO₂ atmospheric-air scale from Rybin et al., Phys. Rev. A 112, 033501 (2025), preserving all v0.1 pilot data unchanged.
- Added full-RF dynamic surveys, boundary/grid convergence checks, DOP853 cross-checks, Floquet spectra, long-window conditional stability scans and Oseen hydrodynamic sensitivity tests.
- Benchmarked causal reservoir computing (MC₁₀, IPC₂, XOR, parity, NARMA2/5/10, channel equalization, wave classification, Mackey–Glass, Lorenz, Rössler, anomaly detection) against digital and physical controls, plus an independent reload-transfer study showing permutation-invariant shape features recover memory lost by tracked labels after reloading.
- Added trainable PNN ablations and discrete adjoint checks (finding input-gain tuning outperforms joint tuning on held-out nonlinear regression), 2T phase-slip switching tests with disorder and optical-detector sweeps, SNN pulse controls (negative result), scaling up to N = 512 and 1–20% robustness sweeps.
- Fixed pipeline stage ordering (`sensitivity.csv` in `survey.py`, `paired.csv` in `transfer.py`, `detector` in `configs/v02.json` and `stability` dependency for `phase` in `run_v02.py`).
- Published 13 multi-panel figures (`figures/v02/`), `docs/V02_FIELD.md`, `docs/V02_PROTOCOL.md`, `literature/V02_REVIEW_RU.md`, `literature/v02.bib`, `reports/V02_RU.md`, updated bilingual READMEs, roadmap, task register (`#28–#32`), V0.2 unit tests (`tests/test_v02.py`) and CI compilation coverage for `run_v02.py`.
- No experimental validation or license assignment.

## [v0.1-pilot-study](https://github.com/snejokzboxik/coulomb-neuromorphic-computing/tree/v0.1-pilot-study)

Public archival snapshot of the numerical pilot before reorganization. Includes the RF and averaged models, controls, sensitivity studies, raw arrays, plots, bibliography and Russian reports. No experimental validation. Crossref caches, duplicate export archives and regenerable PDF copies were excluded.
