# Contributing

Branch from current main. Review [version lineage](docs/CONSOLIDATION.md) before comparing numbers. Keep historical branches and tags intact. Use a regular merge and avoid rewriting shared history.

Publish reports in Markdown and link each from both guides and the [index](reports/README.md). Include the question, hypothesis, equations, parameter source, configuration, code, seeds, controls, uncertainty, failure cases, limitations and interpretation. Embed relative PNG or SVG figures and identify the table and script behind each. Keep public files free of credentials, private paths and third-party PDFs. Run `python -m unittest discover -s tests -v` and `python tests/smoke.py` in a clean clone before merging.

Start with a [research task](RESEARCH_TASKS.md). Describe the hypothesis, units, observable, failure criteria and negative controls before the sweep. Link a pull request to the issue. Explicitly mark simulations, theoretical claims and experimental data.

1. Preserve the pilot tag and all archived measurements of simulated quantities. Put new experiments in separate scripts, with a unique run ID under ignored runs/. Commit a small reviewed results directory only when justified.
2. Include the revision, exact command, dependency versions, configuration, all random seeds and a data dictionary. Retain raw data, failure masks, derived tables, controls, uncertainty intervals and figure generation scripts. For large arrays provide a retrieval manifest or deterministic generator and checksums.
3. State the potential, reference scales, pressure, drag, charge model and validity range. Count contact, loss and numerical failure separately. Demonstrate step convergence before claiming a physical effect.
4. Split time series chronologically or use independent sequences. Keep devices separate for transfer. Fit normalization and weights on training data only. Select hyperparameters on validation, then score once on test.
5. Run the tests in [README](README.md). Explain deviations from baselines and include negative results. Never upload secrets, personal data, third-party full texts, unpublished correspondence or unapproved hardware drawings.

No license has been selected. Public visibility alone does not grant general reuse rights. Discuss contributions and redistribution terms with the owner before submitting materials.
