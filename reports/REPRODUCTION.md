# WP1 clean-environment reproduction

The starting point was [the pilot tag](https://github.com/snejokzboxik/coulomb-neuromorphic-computing/tree/v0.1-pilot-study). After reorganization, the complete pilot pipeline ran locally on Windows with CPython 3.12.10 and a new virtual environment installed from requirements.txt. The working directory was runs/wp1-clean. This checks computational repeatability using the original algorithms. An independent research group's audit remains open.

~~~sh
python run.py wp1-clean
python tests/verify_archive.py runs/wp1-clean
~~~

The [comparison](../data/wp1-clean/comparison.json) found zero changes in all 45 accuracy rows, identical test RF projections for all five tasks and zero maximum difference in eight Floquet spectral radii. Ten plots were regenerated in each of PNG, SVG and PDF. The [file-level check](../data/wp1-clean/archive_check.json) compared array values, including equal NaNs, and normalized text lines. All 195 raw files and 26 of 27 processed files matched. In [switch.txt](../data/wp1-clean/switch.txt) the maximum difference from the [pilot](../data/pilot/processed/switch.txt) was 5.31 × 10⁻¹⁵ or less. The final signs and first positive sample indices agreed in every row. Original reference arrays remain unchanged.

The split audit reconstructs training, validation and test inputs from distinct seeds and checks for identical feature rows. The four logical inputs recur with independent noise. The pilot's random-setting and sensitivity controls reuse test examples and do not constitute independent confirmatory trials. Physical limits of actual electrodes, calibration uncertainty and a complete leakage review remain open in WP1. The pilot uses the legacy scikit-learn C parameter and emits a deprecation warning with the pinned release.

The primary source hashes at launch, configuration, Python version and installed distribution versions are under [data/wp1-clean](../data/wp1-clean). Repeated identical raw arrays are omitted. The separate temporal example and later tests are outside the pilot hash manifest.
