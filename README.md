# Reproduction repository

Reproduction materials for the study of online news signals
and food-crisis onset prediction.

## Installation

Python 3.11 is recommended.

    pip install -r requirements.txt

Run all scripts and notebooks from the repository root.

## Repository structure

- `data/`: prepared IPC and GDELT datasets.
- `data_preparation/`: upstream dataset construction scripts.
- `train_models.py`: temporal fold preparation and model training.
- `results/minimal_temporal_correction/`: experimental outputs,
  trained models, predictions, tables and figures.
- `RESULTS_GUIDE.md`: guide to experimental outputs.

## Analysis notebooks

| Notebook | Description |
|---|---|
| `01_Data_and_Coverage_Analysis.ipynb` | Dataset checks, temporal protocol and coverage sensitivity |
| `02_Model_Evaluation.ipynb` | Model performance, onset prediction and fixed-budget evaluation |
| `03_Geographic_and_Permutation_Analysis.ipynb` | Global and within-country permutation experiments |
| `04_Robustness_Analysis.ipynb` | Cluster bootstrap and country/period exclusion analyses |
| `05_National_vs_Local_Analysis.ipynb` | Comparison of national and district-level news features |
| `06_SHAP_and_Observation_Analysis.ipynb` | Observation-level predictions, thematic composition and SHAP |
| `07_Publication_Figures.ipynb` | Publication-ready figures, prioritising robustness and permutation analyses |

## Temporal evaluation protocol

The final experiments use:

- Five temporal folds, from October 2022 to February 2024.
- An eight-month prediction horizon.
- A 20-month training window, with inclusive endpoints.
- A 12-month gap between the latest training predictor
  period and the forecast issue date.
- News features from the previous completed four-month period.
- Spatial IPC features lagged by four months.
- Historical news coverage filtering performed separately
  for each fold.
- News standardisation based on fold-specific historical data.
- Identical training and evaluation samples for matched
  model comparisons.

Coverage thresholds of 0, 10, 25, 50 and 75 articles
per month are evaluated.

Threshold 50 is used for the detailed analyses.
This threshold was selected through exploratory sensitivity
analysis and should not be interpreted as independently validated.

## Reproduction workflow

### Using saved results

The repository contains saved predictions, trained models
and experimental outputs.

Run the analysis notebooks in numerical order.

Notebooks 04, 05 and 06 use saved results by default.
Keep `RECOMPUTE = False` to avoid unnecessary recomputation.

Notebook 03 supports resuming completed permutation experiments.
Existing replicate files should be retained when reviewing
the saved results.

### Regenerating experimental results

1. Run baseline model training:

       python train_models.py

2. Run notebooks 01 and 02 for dataset checks and evaluation.
3. Run notebook 03 for the geographic permutation experiments.
   A fresh experiment requires 200 repetitions per scheme
   across five temporal folds.
4. Set `RECOMPUTE = True` in notebook 04 to regenerate
   robustness results.
5. Set `RECOMPUTE = True` in notebook 05 to reconstruct
   national features and retrain the additional models.
6. Set `RECOMPUTE = True` in notebook 06 to regenerate
   observation-level exports and SHAP values using saved models.

Recomputation may overwrite existing result files.
Back up the outputs before starting a fresh experiment.

## Experimental outputs

All final experimental outputs are stored under:

`results/minimal_temporal_correction/`

The main threshold-50 evaluation contains:

- 1,463 evaluated observations.
- 1,067 evaluated onset-eligible observations.
- 99 observed crisis onsets.

See `RESULTS_GUIDE.md` for individual files and their purposes.

## Dataset construction

The main inputs for the final modelling pipeline are:

- `data/stage1_features.parquet`
- `data/ml_dataset_monthly.parquet`

Original upstream preprocessing scripts are retained in
`data_preparation/` for reference.

The modelling experiments use prepared datasets and do not
require downloading the complete raw GDELT archive.

## Reproduction status and limitations

- The final geographic permutation experiments have been
  rerun, reproducing the reported summary statistics.
- The original construction of spatial weights and geographic
  matching requires further verification.
- Actual IPC publication delays cannot be independently
  established from the available reporting-date fields.
- Upstream preprocessing paths and dependencies have not
  been fully verified.
- A complete fresh execution of all experiments following
  the final repository reorganisation has not yet been verified.
- Data redistribution permissions require confirmation.


## Additional documentation

- [RESULTS_GUIDE.md](RESULTS_GUIDE.md): detailed guide to
  saved experimental outputs and source data for figures.
- [FINAL_EXPERIMENTAL_REPORT.md](FINAL_EXPERIMENTAL_REPORT.md):
  methodology, experimental findings and limitations.

## Publication figures

Notebook `07_Publication_Figures.ipynb` generates editable
publication figures directly from saved experimental results.

Robustness checks, permutation distributions and bootstrap
confidence intervals are presented first.

Figures are exported as vector PDFs to
`results/publication_figures/`.

No model training is required.
