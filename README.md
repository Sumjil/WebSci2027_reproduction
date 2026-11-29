# Where and When Does Online News Improve Food-Crisis Onset Prediction?

Reproduction repository for the study of online news signals
and food-crisis onset prediction.

## Installation

Python 3.11 is recommended.

    pip install -r requirements.txt

## Repository structure

- `data/`: modelling dataset, monthly GDELT features and district filtering information.
- `results/`: trained models, saved predictions, evaluation metrics, SHAP values and permutation results.
- `exports/`: tables, numerical results and figures used in the manuscript.

## Analysis

| File | Description |
|---|---|
| `01_train_models.py` | Rolling-window model training |
| `00_Model_Evaluation_Numbered.ipynb` | Model evaluation, sample statistics, robustness checks and figures |
| `01_SHAP_Analysis.ipynb` | SHAP analysis of onset predictions |
| `03_within_country_permutation.ipynb` | Within-country and IPC-period permutation experiment |

## Reproduction

Run the training script from the repository root:

    python 01_train_models.py

The trained models and predictions are saved in
`results/window_2yr/`.

The evaluation and SHAP notebooks can also be run using
the saved model outputs.

The within-country permutation notebook reproduces the
200-permutation robustness experiment.

## Reproduction notes

The original geographic permutation gains were transferred
from the previous project. They are available in
`exports/01_geographic_permutation_gains.csv`.

The corresponding figure was regenerated using these
saved results. The original geographic permutation
experiment has not been rerun in this repository.
Its implementation still needs to be adapted to the
current project structure.

A complete end-to-end execution after the final repository
reorganisation has not yet been verified.
