# Reproduction repository

Reproduction repository for the study of online news signals and food-crisis onset prediction.

## Installation

Python 3.11 is recommended.

    pip install -r requirements.txt

## Repository structure

- `data/`: modelling dataset, monthly GDELT features, IPC features and district filtering information.
- `data_preparation/`: original dataset construction and preprocessing scripts.
- `results/`: trained models, saved predictions, evaluation metrics, SHAP values and permutation results.
- `results/temporal_audit/`: results and predictions from the temporal protocol audit.
- `exports/`: tables, numerical results and figures used in the manuscript.

## Analysis

| File | Description |
|---|---|
| `01_train_models.py` | Rolling-window model training |
| `00_Model_Evaluation_Numbered.ipynb` | Model evaluation, sample statistics, robustness checks and figures |
| `01_SHAP_Analysis.ipynb` | SHAP analysis of onset predictions |
| `03_within_country_permutation.ipynb` | Within-country and IPC-period permutation experiment |
| `04_Temporal_Protocol_Audit.ipynb` | Temporal leakage checks and alternative evaluation protocols |
| `Temporal_Protocol_Audit_Report.pdf` | Summary of preliminary findings for Tasks 1–3 |

## Dataset construction

The original preprocessing scripts are available in `data_preparation/`.

| File | Description |
|---|---|
| `01_prepare_ipc_reference.py` | IPC reference data preparation |
| `02a_stage2_aggregate_articles_monthly.py` | Monthly article and thematic aggregation |
| `03a_stage2_aggregate_locations_monthly.py` | Geographic matching and monthly location aggregation |
| `04a_stage2_create_ml_dataset.py` | Construction of the monthly dataset |
| `build_dataset.py` | Construction of the final modelling dataset |
| `extend_stage1_with_2020.py` | Extension of the IPC feature dataset with 2020 observations |

Additional scripts for downloading, extracting and processing 2020 GDELT data are included in the same directory.

The original construction of the spatial weights still requires further verification.

## Reproduction

Run the original training script from the repository root:

    python 01_train_models.py

The trained models and predictions are saved in `results/window_2yr/`.

The evaluation and SHAP notebooks can also be run using the saved model outputs.

The within-country permutation notebook reproduces the 200-permutation robustness experiment.

## Temporal protocol audit

The notebook `04_Temporal_Protocol_Audit.ipynb` investigates potential temporal leakage and evaluates alternative temporal protocols:

- A 12-month gap between the latest training observation and the test observation.
- News features from the previous completed four-month period.
- Spatial IPC features from the previous period.
- Historical news coverage filtering of test observations.

The notebook also checks IPC assessment dates and the construction of the eight-month target.

The additional IPC dataset required for these checks is available in `data/stage1_features.parquet`.

Run the notebook from the repository root. Set `RERUN = True` to retrain the models, or `RERUN = False` to use the saved results where available.

The new experimental outputs are saved separately in `results/temporal_audit/`.

The findings are summarised in `Temporal_Protocol_Audit_Report.pdf`.

These results are preliminary. The final temporal protocol, IPC predictor availability and coverage filtering still need to be agreed upon before updating the remaining analyses.

## Reproduction notes

The original geographic permutation gains were transferred from the previous project. They are available in `exports/01_geographic_permutation_gains.csv`.

The corresponding figure was regenerated using these saved results. The original geographic permutation experiment has not been rerun in this repository. Its implementation still needs to be adapted to the current project structure.

The original evaluation, SHAP and permutation results have been retained separately from the temporal audit results.

The upstream preprocessing scripts have been included for reference, but their paths and dependencies still need to be checked.

A complete end-to-end execution after the final repository reorganisation has not yet been verified.