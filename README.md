# Coulomb neuromorphic computing

[Русский](README_RU.md) · [Report index](reports/README.md) · [V0.3 findings](reports/V03_FINAL_RU.md)

Which computations can charged microspheres perform in atmospheric air? We study how Coulomb interactions, air drag and electrical control affect memory, trainability and pulse response.

**V0.4 completes a comprehensive numerical PRC study; V0.3 completed PNN.** The three-architecture comparison comes from the earlier five-electrode series. Experimental implementation, general computational advantage and scientific priority remain unestablished.

## Trap and particles

Four vertical rods of diameter 0.7 mm sit 3.45 mm from the axis, leaving 3.1 mm clearance. The lower end cap measures 2.8 mm across. Gravity points down. The 16 mm rod length is assumed. We interpret 500–4000 V at 40–150 Hz as the peak of one rod relative to ground. Adjacent antiphase rods have twice that peak difference. The cap spans 100–300 V. Voltage traces still require calibration. A nominal 40 µm silica sphere at 2200 kg/m³ weighs 73.72 ng and carries 80,000 elementary charges in the model. [Geometry, provenance and assumptions](docs/V02_FIELD.md).

## Results and limits

- [PRC](reports/PRC.md) ([V0.4 study](reports/V04_FINAL_RU.md)): at `N = 8` (`AM+Cap`, 296 K, 0.5 µm), tracked coordinates reach `MC_lin = 3.623`, truncated `IPC_nl = 0.408`, `NARMA10 = 0.745`, and `MG-1 = 0.095`; exact tangent linearization isolates the memory–nonlinearity trade-off (`IPC_nl: 0.206 vs 0.018` at `D = 6`, Holm `p = 0.0112`), and optimum sits in the damped regular regime (`λ_cond = -0.0105/cyc`). Earlier six-observable comparison reached `2.614` vs `5.000` for a delay line.
- [PNN](reports/PNN.md) adjusts physical drive parameters. Across 1, 2, 4 and 8 particles and seven tasks, joint tuning beat gain tuning in 7 of 28 comparisons and lost in 3. The remaining 18 differences were inconclusive after Holm correction.
- [SNN](reports/SNN.md) probes pulse integration. All three controls passed for 20/20 identical pairs and 1/20 at 1% charge dispersion. Repeatable reset and propagation remain unresolved.

![Memory, training and pair rotation in the earlier comparison](figures/three.png)

## Reports

- V0.4 (PRC) · [Synthesis](reports/V04_FINAL_RU.md) · [Literature](reports/V04_LITERATURE_RU.md) · [Audit](reports/V04_AUDIT_RU.md) · [Memory & IPC](reports/V04_MEMORY_RU.md) · [Benchmarks](reports/V04_BENCHMARKS_RU.md) · [Dynamics](reports/V04_DYNAMICS_RU.md) · [Robustness](reports/V04_ROBUSTNESS_RU.md) · [Lab protocol](reports/V04_EXPERIMENTAL_RU.md) · [Experimental schematics](reports/V04_EXP_DIAGRAMS_RU.md)
- V0.3 (PNN) · [Synthesis](reports/V03_FINAL_RU.md) · [Audit](reports/V03_AUDIT_RU.md) · [Dynamics](reports/V03_DYNAMICS_RU.md) · [Training](reports/V03_PNN_RU.md) · [Robustness](reports/V03_ROBUSTNESS_RU.md) · [Lab proposal](reports/V03_EXPERIMENTAL_RU.md)
- V0.2 · [Historical report](reports/V02_RU.md) · [Corrected comparisons](reports/AUDIT_V02_RU.md) · [Three methods](reports/THREE_RU.md)
- V0.1 · [Pilot](reports/RESULTS_RU.md) · [WP1 replay](reports/REPRODUCTION.md) · [Feasibility](reports/FEASIBILITY_REPORT.md) · [Editorial note](reports/LETTER_OUTLINE.md)

## Reproduction

Clone the repository and activate a Python 3.12 environment. Run the checks from the repository root.

~~~sh
git clone https://github.com/snejokzboxik/coulomb-neuromorphic-computing.git
cd coulomb-neuromorphic-computing
python -m venv .venv
# Linux / macOS
. .venv/bin/activate
# Windows PowerShell instead
# .venv/Scripts/Activate.ps1
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python tests/smoke.py
~~~

The smoke test rebuilds figures in a temporary copy. Full runs below are expensive. Choose a new ID under runs/ per study. Use the [matching revision](docs/CONSOLIDATION.md) for historical numbers and the [three-method protocol](reports/THREE_RU.md) for separate runs.

~~~sh
python run.py pilot_copy
python run_v02.py baseline_copy all
python run_pnn03.py pnn_copy all
python run_prc04.py prc_copy all
~~~

[src](src) · [experiments](experiments) · [benchmarks](benchmarks) · [notebooks](notebooks) · [configs](configs) · [data](data/README.md) · [figures](figures) · [tests](tests) · [docs](docs) · [literature](literature) · [reports](reports/README.md)

Next steps include independent memory checks, device transfer, repeated reset tests and field calibration. Experiments await geometry approval. No license has been selected.

[Roadmap](ROADMAP.md) · [Tasks](RESEARCH_TASKS.md) · [Contributing](CONTRIBUTING.md) · [Changes](CHANGELOG.md) · [Citation](CITATION.cff)
