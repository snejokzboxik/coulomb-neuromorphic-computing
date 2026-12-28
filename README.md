# Coulomb neuromorphic computing

[Russian guide](README_RU.md) · [Roadmap](ROADMAP.md) · [Research tasks](RESEARCH_TASKS.md) · [V0.2 report (RU)](reports/V02_RU.md) · [V0.1 pilot report (RU)](reports/RESULTS_RU.md)

How do dissipation, particle interactions and electrical control shape computation in atmospheric air? We study classical charged microspheres in parametrized, Laplace-compatible fields. The final electrode design awaits experimental review.

**Numerical research only.** No laboratory performance, Ising machine mapping or computational advantage over digital baselines has been established.

## V0.2 numerical study (vertical four-rod trap)

Branch and tag `v0.2-numerical-study` move from the v0.1 sector pilot to a boundary-collocation model of the five-electrode vertical quadrupole geometry reported in [Rybin et al., Phys. Rev. A 112, 033501 (2025)](https://doi.org/10.1103/wh14-rd9k) (40 µm SiO₂ spheres in atmospheric air, single-rod peak 500–4000 V, 40–150 Hz, end cap 100–300 V). The reference PDF is not redistributed.

- **Physical reservoir computing (Track A):** At N = 8 (`same` start, 2500 V, 80 Hz, 260 V DC), tracked coordinates yield MC₁₀ = 5.79, IPC₂ = 3.25 and NARMA10 NRMSE = 0.459, while independent particle copies stay at IPC₂ = 0.002 and a linearized crystal has IPC₂ ≤ 0.004. After independent reloading (`new` start, 20 seeds, ≤24 features), permutation-invariant `shape` features outperform tracked labels (296 K, 0.5 µm noise: MC₁₀ = 3.09 vs 0.50; paired gain +2.60, 95% CI [2.01, 3.08]). On 24-dimensional temporal benchmarks (`channel`, `MG`, `Lorenz`, `Rössler`), digital baselines remain ahead.
- **Trainable PNN (Track B):** Discrete adjoint sensitivity matches finite differences to 2.4 × 10⁻⁷. However, on held-out nonlinear regression, tuning only input gains (`gain_only`, NRMSE = 0.407) beat joint optimization (`tuned`, 0.423) and fixed fields (0.521), so no advantage of trainable internal coupling is established.
- **Oscillatory phase bit (Track C) & spiking (Track D):** At N = 8, 55 Hz, a 2T orbit switches sign cleanly across 188/188 phase-slip tests under local drag, shifts and recovers under Oseen sensitivity (2425–2450 V), yet degrades sharply at ≥1% diameter dispersion (2/24 pass without retuning). No complete spiking neuron cycle (reset and refractoriness) was found.
- **Scaling and robustness:** With 8 tracked particles at 3400 V / 285 V DC, MC₁₀ drops from 7.67 (N = 8) to 2.32 (N = 512). Frozen readouts collapse under ≥1% particle dispersion, while refitting recovers much of the capacity except under camera noise.

Read the [V0.2 Russian report](reports/V02_RU.md), [geometry and field provenance](docs/V02_FIELD.md), [protocol and data dictionary](docs/V02_PROTOCOL.md), [V0.2 literature notes](literature/V02_REVIEW_RU.md) and [14 multi-panel figures](figures/v02). An independent high-order curved 3D FEM cross-check (`ngsolve==6.2.2608`, `requirements-fem.txt`, `experiments/v02/fem_validate.py`) agrees with `bem_fine` within `0.25–0.74%` mean field difference on 100 interior points and reproduces `z₀`, 2T switching (`-1.000`) and `N = 8` reservoir capacity (`MC₁₀ = 5.64` vs `5.79`, `IPC₂ = 3.26` vs `3.25`).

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
|[figures](figures)|Ten v0.1 figures and thirteen V0.2 multi-panel figures (`figures/v02`) in PNG and SVG|
|[tests](tests)|Unit tests for v0.1, temporal isolation, V0.2 physics/causal checks and Markdown links|
|[docs](docs)|Physical assumptions, V0.2 field provenance and execution protocols|
|[literature](literature)|Literature reviews, novelty assessment and BibTeX (`references.bib`, `v02.bib`)|
|[reports](reports)|V0.2 Russian report, v0.1 pilot report, feasibility and reproduction notes|

Read [contribution guidance](CONTRIBUTING.md) and [changes](CHANGELOG.md). Cite the exact revision via [CITATION.cff](CITATION.cff). No license has been selected for code or research materials.
