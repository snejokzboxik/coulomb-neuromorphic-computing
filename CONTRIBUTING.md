# Contributing

Start with a [research task](RESEARCH_TASKS.md). Describe the hypothesis, units, observable, failure criteria and negative controls before the sweep. Link a pull request to the issue. Explicitly mark simulations, theoretical claims and experimental data.

1. Preserve the pilot tag and all archived measurements of simulated quantities. Put new experiments in separate scripts, with a unique run ID under ignored runs/. Commit a small reviewed results directory only when justified.
2. Include the revision, exact command, dependency versions, configuration, all random seeds and a data dictionary. Retain raw data, failure masks, derived tables, controls, uncertainty intervals and figure generation scripts. For large arrays provide a retrieval manifest or deterministic generator and checksums.
3. State the potential, reference scales, pressure, drag, charge model and validity range. Count contact, loss and numerical failure separately. Demonstrate step convergence before claiming a physical effect.
4. Split time series chronologically or use independent sequences. Keep devices separate for transfer. Fit normalization and weights on training data only. Select hyperparameters on validation, then score once on test.
5. Run the tests in [README](README.md). Explain deviations from baselines and include negative results. Never upload secrets, personal data, third-party full texts, unpublished correspondence or unapproved hardware drawings.

No license has been selected. Public visibility alone does not grant general reuse rights. Discuss contributions and redistribution terms with the owner before submitting materials.
