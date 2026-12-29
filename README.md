# Human–AI and AI-Alone Analyses

Research code and selected aggregate outputs for clinical, cardiac, and CTG
human–AI comparison analyses. The repository includes analysis scripts, figures,
and summary tables intended to support review and reproducibility.

## Contents

- Root-level Python scripts: analysis pipelines and statistical methods for
	Modules A–C, CirCor/CTG, power, and secondary analyses.
- `exhibits/` and `assets/`: generated figures and an aggregate cohort table.
- `results/`: selected aggregate result tables and textual summaries, including
	the Collab-CXR H3 outputs in `results/moduleD/h3_collab_cxr/`.

## Collab-CXR H3

The H3 script downloads the public `data_public.txt.gz` file from OSF when run.
It performs paired analyses for Designs 2 and 3, with no clinical history as the
primary analysis and clinical history as a secondary analysis. It writes
aggregate tables, model summaries, and figures under
`results/moduleD/h3_collab_cxr/`.

The checked-in H3 results are preliminary: the binary outcome field
`gt_binary_simple_us` still requires confirmation against the dataset's data
dictionary before the results are used in a manuscript. No row-level H3
predictions or paired analytic records are included in this repository.

To run H3 from the repository root, install the packages listed in
`requirements-h3.txt`, then run:

```powershell
python run_h3_collab_cxr.py
```

An existing local dataset can be supplied with `--data-file`; use
`--bootstrap-reps` to change the number of bootstrap replicates.

## Data and privacy

Downloaded source datasets, patient-level records, row-level predictions,
compressed analytic tables, local caches, environments, and execution logs are
intentionally excluded. Obtain and use source datasets under their own access
and license terms. The aggregate outputs here do not replace validation against
the source data dictionaries or study protocols.

## Other analyses

Other scripts expect their source datasets and, where applicable, trained model
artifacts to be obtained separately. Run scripts from the repository root and
review each script's configuration and data requirements before use. The
aggregate outputs are provided for reference; they may not be sufficient to
reproduce every analysis without the original authorized data and environment.
