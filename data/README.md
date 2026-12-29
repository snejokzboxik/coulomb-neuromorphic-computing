# Data and provenance

The [review archive](review) supersedes affected [V0.4 tables](v04). See [measurement definitions](../reports/BENCHMARK_AUDIT_RU.md). The original platform timing table has been withdrawn from quantitative use. See [timing and control assumptions](../reports/EXPERIMENTAL_FEASIBILITY_RU.md).

- [v02](v02) preserves original runs and later extensions. See [revision guide](../docs/CONSOLIDATION.md).
- [audit_v02](audit_v02) takes precedence for [repeated comparisons](../reports/AUDIT_V02_RU.md).
- [three](three) covers the shared [five-electrode protocol](../reports/THREE_RU.md).
- [v03](v03) covers [PNN only](../reports/V03_FINAL_RU.md). Keep selection tables separate from held-out scores.
- [v04](v04) covers the [comprehensive PRC study](../reports/V04_FINAL_RU.md) (audit, DOP853 cross-check, surrogate-corrected IPC, 9 benchmarks, matched controls incl. exact tangent linearization, `(A, f)` maps, conditional FTLE, robustness, bandwidth/fps, and Holm-adjusted statistics).
- [v04_exp](v04_exp) stores provenance CSVs for the [proposed experimental schematics and waveforms](../reports/V04_EXP_DIAGRAMS_RU.md) (`trap_eq8_coords.csv`, `waveforms_v04_sample.csv`, `timecode_slots.csv`, `figure_manifest.csv`).

- [pilot/raw](pilot/raw) and [pilot/processed](pilot/processed) contain the tagged arrays and summaries. Historical paths raw/ and data/ in Russian reports map to these two directories. The [data dictionary](../docs/NUMERICAL_VALIDATION.md) documents units, fields and failure treatment. Load NumPy files with allow_pickle=False.
- [wp1-clean](wp1-clean) records the clean replay, including a separate copy of the only differing table. See [comparison notes](../reports/REPRODUCTION.md).
- [temporal-example](temporal-example) contains a separate exploratory run. The suffixes 0, 1 and 2 denote training, validation and test. Each stream contains input u, target, states, controls and min/max separation in L. Model files contain predictions, ridge indices and unclipped R². See [protocol](../docs/TEMPORAL.md).

The pilot JSON records the run settings. Constants and seeds for supplementary sweeps remain in the corresponding historical Python scripts. A new parameter choice requires a versioned script and matching configuration. Do not edit a published run. For the temporal example the JSON is read directly. Large downstream datasets should be regenerated from scripts or stored externally with documented access rights and a checksum.
