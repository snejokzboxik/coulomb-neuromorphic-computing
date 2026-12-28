# Coulomb neuromorphic computing

[Russian guide](README_RU.md) · [Roadmap](ROADMAP.md) · [Research tasks](RESEARCH_TASKS.md) · [Pilot report in Russian](reports/RESULTS_RU.md)

How do dissipation, particle interactions and electrical control shape computation in atmospheric air? We study classical charged microspheres in parametrized, Laplace-compatible fields. The electrode design awaits experimental review.

**Numerical research only.** The [v0.1 pilot](https://github.com/snejokzboxik/coulomb-neuromorphic-computing/tree/v0.1-pilot-study) tested two tunable field coefficients with a fixed optical threshold. Nominal XOR and rings reached 1000/1000 each, but a simple digital quadratic baseline matched both. With 1% diameter dispersion, rings fell to 72.25% in 400 trials. No laboratory performance or computational advantage has been established.

## Two main research tracks

- **Physical reservoir computing.** Hold internal dynamics fixed, drive continuously, train a readout and measure causal memory and prediction. The [temporal example](docs/TEMPORAL.md) is provisional.
- **Trainable physical neural networks.** Optimize electrical controls and measure changes in the mechanical response. Compare with fixed dynamics, digital controls and transfer to new configurations.

Spiking and oscillatory systems are secondary. The [field model](docs/PHYSICAL_MODEL.md) and [validation notes](docs/NUMERICAL_VALIDATION.md) describe the pilot assumptions.

## Reproduce from a fresh checkout

Use Python 3.12 and a virtual environment. Activate it with `.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` on Linux or macOS after the third command.

~~~sh
git clone https://github.com/snejokzboxik/coulomb-neuromorphic-computing.git
cd coulomb-neuromorphic-computing
python -m venv .venv
# Activate the environment here
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python run.py reproduction01
python benchmarks/temporal.py
~~~

Use the root runner for the pilot. It executes each historical stage in a **new** directory under runs/, including raw arrays, control scores, logs, all three plot formats and comparison.json. An existing run ID fails safely. The generated HTML combines archived prose with regenerated plots. Consult the comparison file for deviations. The temporal command reserves runs/temporal-example and refuses to overwrite it. Run from a fresh checkout for another copy. See [data provenance](data/README.md) and [clean-run checks](reports/REPRODUCTION.md).

|Path|Contents|
|---|---|
|[src](src)|RF pair physics and continuous-state reservoir|
|[experiments](experiments)|Many-body dynamics, parameter scans, validation and plotting|
|[benchmarks](benchmarks)|Classification, controls, transfer and temporal tasks|
|[notebooks](notebooks)|Read-only exploration of archived arrays|
|[configs](configs)|Reference parameters and temporal settings|
|[data](data)|Archived pilot, compact reproduction checks and provisional benchmark outputs|
|[figures](figures)|Ten pilot figures in PNG and SVG|
|[tests](tests)|Unit tests, audit and comparison|
|[docs](docs)|Physical assumptions and protocols|
|[literature](literature)|Review, novelty assessment and BibTeX|
|[reports](reports)|Pilot report, feasibility and reproduction notes|

Read [contribution guidance](CONTRIBUTING.md) and [changes](CHANGELOG.md). Cite the exact revision via [CITATION.cff](CITATION.cff). No license has been selected for code or research materials.
