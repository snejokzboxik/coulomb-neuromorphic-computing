# Coulomb neuromorphic computing

[V0.3 · Trainable physical networks](reports/V03_FINAL_RU.md) — five conductors, continuous operation, seven benchmarks and digit transfer. [Results](data/v03) · [Reproduction](run_pnn03.py)

[Five-electrode feasibility study](reports/THREE_RU.md) · Reservoir computing, trainable fields and excitable pairs. Current scope covers 1–8 particles.

**Validation update** — [Numerical audit of 31de602](reports/AUDIT_V02_RU.md). Use the revised tables in data/audit_v02 for the audited comparisons. The tables in data/v02 are historical.

[Russian guide](README_RU.md) · [Roadmap](ROADMAP.md) · [Research tasks](RESEARCH_TASKS.md) · [V0.2 report (RU)](reports/V02_RU.md) · [V0.1 pilot report (RU)](reports/RESULTS_RU.md)

How do dissipation, particle interactions and electrical control shape computation in atmospheric air? We study classical charged microspheres in parametrized, Laplace-compatible fields. The final electrode design awaits experimental review.

**Numerical research only.** No experimental confirmation or proven advantage over digital baselines has been established; multi-cell ONN/Ising benchmarks use programmable electrical coupling between wells.

## V0.2 numerical study (vertical four-rod trap)

Branch and tag `v0.2-numerical-study` move from the v0.1 sector pilot to a boundary-collocation model of the five-electrode vertical quadrupole geometry reported in [Rybin et al., Phys. Rev. A 112, 033501 (2025)](https://doi.org/10.1103/wh14-rd9k) (40 µm SiO₂ spheres in atmospheric air, single-rod peak 500–4000 V, 40–150 Hz, end cap 100–300 V). The reference PDF is not redistributed.

- **Physical reservoir computing (Track A):** At N = 8 (`same` start, 2500 V, 80 Hz, 260 V DC), tracked coordinates yield MC₁₀ = 5.79, IPC₂ = 3.25 and NARMA10 NRMSE = 0.459, while independent particle copies stay at IPC₂ = 0.002 and a linearized crystal has IPC₂ ≤ 0.004. After independent reloading (`new` start, 20 seeds, ≤24 features), permutation-invariant `shape` features outperform tracked labels (296 K, 0.5 µm noise: MC₁₀ = 3.09 vs 0.50; paired gain +2.60, 95% CI [2.01, 3.08]). On 24-dimensional temporal benchmarks (`channel`, `MG`, `Lorenz`, `Rössler`), digital baselines remain ahead.
- **Trainable PNN (Track B):** On the 5-electrode trap, discrete adjoint sensitivity matches finite differences to `2.4 × 10⁻⁷`, while tuning only input gains (`0.407`) beat joint optimization (`0.423`). Adding 4 diagonal auxiliary DC electrodes (`experiments/v02/pnn_extended.py`, exact 9-electrode Laplace BEM) raises Hessian control rank from `5` to `9` and flips the ablation. In a deep 160-eval 2-stage adaptive search (`experiments/v02/pnn_deep_opt.py`, `shape9`, 5 seeds, `σ = 0.5 µm`), joint 9-channel tuning beats `gain_only` with all 95% paired CIs strictly `< 0`: `moons −0.015`, `spirals −0.012`, `sectors −0.054` (locked-gain `field_only −0.017`), `regression −0.209` (`0.378` vs `0.587`); unseen disordered `N = 4` transfer improves to `0.526 (22/25)` at `1%` and `0.559 (17/25)` at `2%` dispersion.
- **Oscillatory phase bit & coupled ONN/Ising (Track C):** At `N = 8, 55 Hz`, a 2T orbit switches sign across `188/188` phase-slip tests under local drag, shifts and recovers under Oseen sensitivity (`2425–2450 V`), and amplitude retuning improves `q = 1%` survival from `9/24` to `17/24 (71%)` (`experiments/v02/onn_ising_sweep.py`, 768-trajectory atlas). With **programmable bilinear electrical coupling** (`k_coup = -250 s⁻²/mm`, `296 K`), `M = 2` wells achieve `100%` target-sign locking for all nonzero `J₁₂`, `M = 4` Hopfield reaches `14/24 (58.3%)` and `M = 4` Max-Cut solves `ring4 30/30`, `diamond4 19/25`, `weighted4 23/25` and `K4 22/29` (unlike prior hybrid RF+optical spatial-bifurcation Ising traps such as [Soboleva et al. 2024–2026](https://doi.org/10.1109/LMAG.2026.3706952), this model is purely electrodynamic at 1 atm).
- **Excitable spiking unit (Track D):** Across `392` planar regimes in the 9-electrode field (`experiments/v02/snn_full_sweep.py`), `108` pass full `6/6` excitable-neuron criteria (`5` at nominal `d = 40 µm`). The flagship `40 µm` unit (`f = 80 Hz, A = 2100 V, q_dc = −40 V, sk = 20 V, pw = 12.5 ms, I_th = 526.9 V`) integrates two `0.72×` pulses into a full `180°` flip at `gap = 0` (`0` flips at `gap ≥ 12.5 ms`) and survives pair Oseen coupling in independent `DOP853` with zero retuning. Passive inter-well Coulomb cascade falls as `1/D⁵` (`≤0.17°` at `D ≥ 1.0 mm`), setting an explicit physical limit for passive SNN chaining.
- **Scaling and robustness:** With 8 tracked particles at 3400 V / 285 V DC, MC₁₀ drops from 7.67 (N = 8) to 2.32 (N = 512). Frozen readouts collapse under ≥1% particle dispersion, while refitting recovers much of the capacity except under camera noise.

Read the [V0.2 Russian report](reports/V02_RU.md), [geometry and field provenance](docs/V02_FIELD.md), [protocol and data dictionary](docs/V02_PROTOCOL.md), [V0.2 literature notes](literature/V02_REVIEW_RU.md) and [19 multi-panel figures](figures/v02). An independent high-order curved 3D FEM cross-check (`ngsolve==6.2.2608`, `requirements-fem.txt`, `experiments/v02/fem_validate.py`) agrees with `bem_fine` within `0.25–0.74%` mean field difference on 100 interior points and reproduces `z₀`, 2T switching (`-1.000`) and `N = 8` reservoir capacity (`MC₁₀ = 5.64` vs `5.79`, `IPC₂ = 3.26` vs `3.25`).

## Reproduce V0.2 and v0.1 from a fresh checkout

Use Python 3.12 and a virtual environment. Activate it with `.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` on Linux or macOS after the third command.

~~~sh
git clone https://github.com/snejokzboxik/coulomb-neuromorphic-computing.git
cd coulomb-neuromorphic-computing
python -m venv .venv
# Activate the environment here
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python run_v02.py review02 check
python run_v02.py fresh02 all
~~~

To replay the preserved [v0.1 pilot](https://github.com/snejokzboxik/coulomb-neuromorphic-computing/tree/v0.1-pilot-study) (nominal XOR and rings reached 1000/1000 each, matched by a quadratic baseline; 1% diameter dispersion lowered rings to 72.25% in 400 trials) and the provisional temporal example:

~~~sh
python run.py reproduction01
python benchmarks/temporal.py
~~~

Both root runners write into a **new** directory under `runs/` (logs, configs, environment snapshots, raw outputs and regenerated plots) and refuse to overwrite existing run IDs.

|Path|Contents|
|---|---|
|[src](src)|v0.1 RF pair physics, continuous reservoir and `src/v02` boundary-collocation dynamics|
|[experiments](experiments)|v0.1 scripts and `experiments/v02` sweep, transfer, phase, PNN and scaling runners|
|[benchmarks](benchmarks)|v0.1 classification, controls, transfer and provisional temporal tasks|
|[notebooks](notebooks)|Read-only exploration of archived arrays|
|[configs](configs)|`config.json` (v0.1), `temporal.json` and `v02.json`|
|[data](data)|Archived `pilot/`, `wp1-clean/`, `temporal-example/` and `v02/` tables/atlases|
|[figures](figures)|Ten v0.1 figures and nineteen V0.2 multi-panel figures (`figures/v02`) in PNG and SVG|
|[tests](tests)|Unit tests for v0.1, temporal isolation, V0.2 physics/causal checks and Markdown links|
|[docs](docs)|Physical assumptions, V0.2 field provenance and execution protocols|
|[literature](literature)|Literature reviews, novelty assessment and BibTeX (`references.bib`, `v02.bib`)|
|[reports](reports)|V0.2 Russian report, v0.1 pilot report, feasibility and reproduction notes|

Read [contribution guidance](CONTRIBUTING.md) and [changes](CHANGELOG.md). Cite the exact revision via [CITATION.cff](CITATION.cff). No license has been selected for code or research materials.
