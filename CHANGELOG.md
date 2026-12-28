# Change log

## Unreleased

- Added independent high-order curved 3D FEM electrostatic validation (`experiments/v02/fem_validate.py`, `experiments/v02/fem_plot.py`, `requirements-fem.txt` pinning `ngsolve==6.2.2608`), four comparison tables (`data/v02/fem_*.csv`), figure `14_fem_validation.{png,svg}` and `test_fem_validation` in `tests/test_v02.py`. Verified `0.25–0.74%` mean interior field agreement vs `bem_fine`, `0.062%` equilibrium `z₀` match, identical 2T phase-slip switching (`-1.000`) and consistent `N = 8` RC capacity (`MC₁₀ = 5.64` vs `5.79`, `IPC₂ = 3.26` vs `3.25`).
- Added sharp-edge locally refined 3D curved FEM (`experiments/v02/fem_edge_refine.py`, `25–35 µm` cap rim, `45–55 µm` rod rims, `300 µm` inner zone, `data/v02/fem_edge_refined.csv`): converged to 5 digits (`Ez(0.4) = 0.46796–0.46800`, max interior diff vs `bem_fine` `0.55–0.81%`).
- Added 9-electrode extended Trainable PNN (`experiments/v02/pnn_extended.py`, `data/v02/pnn_jacobian_9ch.csv`, `pnn_extended.csv`, `figures/v02/15_pnn_extended.{png,svg}`): Hessian control rank rises `5 → 9`, locked-gain `field_only` beats `gain_only` on `moons` (`0.009` vs `0.032`) and `regression` (`0.443` vs `0.477`) at `σ = 0`, and `tuned` beats `gain_only` across `0–2 µm` camera noise.
- Added excitable self-resetting SNN neuron (`experiments/v02/snn_excitable.py`, `data/v02/snn_*.csv`, `figures/v02/16_snn_excitable.{png,svg}`): pinned planar `60 µm` SiO₂ pair exhibits quantized `180°` flip (`I_th = 208.6 V`, `25 ms` pulse, autonomous `C_yy → 0` self-reset, `150–200 ms` refractory period, inhibitory cancellation, DOP853 match `3.89 × 10⁻³`, `20/20` quiet & firing at `296 K` and `1%` dispersion).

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
