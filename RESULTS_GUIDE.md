# Guide to Experimental Results and Figures

All paths below are relative to `results/minimal_temporal_correction/` unless otherwise stated. The main analysis uses the corrected temporal protocol and coverage threshold 50. The CSV files can be used to reproduce figures and descriptive statistics without retraining models.

## 1. Coverage and model performance

| File | Contents and intended use |
|---|---|
| [coverage_counts_by_fold.csv](results/minimal_temporal_correction/coverage_counts_by_fold.csv) | Fold-specific coverage and sample counts; sample selection figures. |
| [coverage_summary.csv](results/minimal_temporal_correction/coverage_summary.csv) | Coverage threshold versus sample size. |
| [coverage_country_onsets.csv](results/minimal_temporal_correction/coverage_country_onsets.csv) | Geographic composition across coverage thresholds. |
| [sensitivity_results.csv](results/minimal_temporal_correction/sensitivity_results.csv) | Predictive performance across coverage thresholds. |
| [fold_metrics.csv](results/minimal_temporal_correction/fold_metrics.csv) | Performance by forecast period and threshold. |
| [predictions_threshold_50.csv](results/minimal_temporal_correction/predictions_threshold_50.csv) | Observation-level AR and AR+News predictions; PR curves, pooled AP, temporal and geographic performance, fixed-budget alerts and custom resampling. |
| `predictions_threshold_{threshold}.csv` | Predictions for other evaluated coverage thresholds; sensitivity analyses. |

For the main prediction file, use `prob_ar` and `prob_combined` as scores, `target_crisis_binary` as the outcome, and `ipc_lag_1 == 0` to identify onset-eligible observations. Exclude missing outcomes when calculating AP or other outcome-based metrics. Use `fold_id` for period-specific comparisons and alert budgets, `district_id` for district clustering, and `ipc_country` for country clustering. Pooled AP and mean-fold AP are different estimands.

Notebook: [02_Model_Evaluation.ipynb](02_Model_Evaluation.ipynb) (including fixed-budget analysis).

## 2. Geographic permutations

Directory: `permutations_t50_rerun/`.

| File | Contents and intended use |
|---|---|
| [global_replicates.csv](results/minimal_temporal_correction/permutations_t50_rerun/global_replicates.csv) | Individual global permutation results; null distribution plots. |
| [within_country_replicates.csv](results/minimal_temporal_correction/permutations_t50_rerun/within_country_replicates.csv) | Individual within-country permutation results; null distribution plots. |
| [permutation_summary.csv](results/minimal_temporal_correction/permutations_t50_rerun/permutation_summary.csv) | Observed gains, null summaries and empirical p-values. |

Use replicate-level gains for histograms, density plots and empirical null quantiles. Add the observed gain as a reference line. The one-sided Monte Carlo p-value is (1 + number of permuted gains at least as large as observed)/(1 + number of repetitions). Null quantiles are not confidence intervals for the observed effect. Retain reassignment diagnostics and seeds.

Notebook: [03_Geographic_and_Permutation_Analysis.ipynb](03_Geographic_and_Permutation_Analysis.ipynb).

## 3. Robustness and confidence intervals

Directory: `robustness_t50/`.

| File | Contents and intended use |
|---|---|
| [bootstrap_replicates.csv](results/minimal_temporal_correction/robustness_t50/bootstrap_replicates.csv) | Paired district- and country-cluster bootstrap gains; distributions and custom percentile intervals. |
| [bootstrap_summary.csv](results/minimal_temporal_correction/robustness_t50/bootstrap_summary.csv) | Observed gains and confidence intervals; forest plots. |
| [country_exclusions.csv](results/minimal_temporal_correction/robustness_t50/country_exclusions.csv) | Performance after excluding individual countries; geographic sensitivity plots. |
| [period_exclusions.csv](results/minimal_temporal_correction/robustness_t50/period_exclusions.csv) | Performance after excluding individual forecast periods; temporal sensitivity plots. |

Calculate percentile intervals from valid replicate gains within the same metric, sample and resampling unit (2.5th and 97.5th percentiles for 95% intervals). Resampling uses fixed paired predictions, not retrained models. Exclusion analyses remove observations from evaluation, not training. The intervals are conditional on the selected coverage threshold.

Notebook: [04_Robustness_Analysis.ipynb](04_Robustness_Analysis.ipynb).

## 4. National versus local news

Directory: `national_vs_local_t50/`.

| File | Contents and intended use |
|---|---|
| [predictions.csv](results/minimal_temporal_correction/national_vs_local_t50/predictions.csv) | Matched predictions for AR, AR+Local, AR+National and AR+National+Local; PR curves and custom paired comparisons. |
| [national_features.csv](results/minimal_temporal_correction/national_vs_local_t50/national_features.csv) | Country-period aggregated news features; aggregation diagnostics. |
| [summary.csv](results/minimal_temporal_correction/national_vs_local_t50/summary.csv) | Pooled and mean-fold model performance; comparison figures. |
| [fold_metrics.csv](results/minimal_temporal_correction/national_vs_local_t50/fold_metrics.csv) | Model performance by period. |
| [pairwise_bootstrap_summary.csv](results/minimal_temporal_correction/national_vs_local_t50/pairwise_bootstrap_summary.csv) | Pairwise AP differences and confidence intervals. |
| [pairwise_bootstrap_replicates.csv](results/minimal_temporal_correction/national_vs_local_t50/pairwise_bootstrap_replicates.csv) | Replicate-level paired differences; custom intervals. |

National features are country-period averages of district news features, not an independent national news corpus. Compare models on matched observations. Pairwise intervals are exploratory and unadjusted for multiple comparisons.

Notebook: [05_National_vs_Local_Analysis.ipynb](05_National_vs_Local_Analysis.ipynb).

## 5. Observation-level and SHAP analysis

Directory: `task6_observation_data_t50/`.

| File | Contents and intended use |
|---|---|
| [all_onset_eligible_predictions.csv](results/minimal_temporal_correction/task6_observation_data_t50/all_onset_eligible_predictions.csv) | Predictions for all onset-eligible observations, including missing outcomes; threshold-independent risk ranking. |
| [all_observed_onsets_with_shap.csv](results/minimal_temporal_correction/task6_observation_data_t50/all_observed_onsets_with_shap.csv) | Observed onsets with predictions, reporting volume, thematic composition, previous-period composition, changes and SHAP values; custom observation-level analysis. |
| [onset_eligible_with_ranks.csv](results/minimal_temporal_correction/task6_observation_data_t50/onset_eligible_with_ranks.csv) | Within-fold model ranks and rank improvement. |
| [onset_thematic_summary.csv](results/minimal_temporal_correction/task6_observation_data_t50/onset_thematic_summary.csv) | Thematic summary for observed onsets. |
| [news_shap_summary.csv](results/minimal_temporal_correction/task6_observation_data_t50/news_shap_summary.csv) | Mean absolute SHAP, mean signed SHAP and percentage of positive attributions; importance and direction plots. |

Use all onset-eligible observations for risk ranking; restrict to known outcomes for evaluation. Positive rank improvement means a higher risk position under AR+News. SHAP values explain the AR+News raw model score, not the difference between AR and AR+News probabilities. The onset SHAP analysis is descriptive, not causal.

Notebook: [06_SHAP_and_Observation_Analysis.ipynb](06_SHAP_and_Observation_Analysis.ipynb).

## 6. Publication figures

Run `07_Publication_Figures.ipynb` from the repository root. It reads saved CSVs, with robustness and permutation plots first, and exports vector PDFs under `results/publication_figures/`. No model training is required. Edit plot settings and labels in the notebook. 

- [01_geographic_permutations.pdf](results/publication_figures/01_geographic_permutations.pdf)
- [02_cluster_bootstrap.pdf](results/publication_figures/02_cluster_bootstrap.pdf)
- [03_country_exclusions.pdf](results/publication_figures/03_country_exclusions.pdf)
- [04_period_exclusions.pdf](results/publication_figures/04_period_exclusions.pdf)
- [05_coverage_sensitivity.pdf](results/publication_figures/05_coverage_sensitivity.pdf)
- [06_national_vs_local.pdf](results/publication_figures/06_national_vs_local.pdf)
- [06b_national_local_bootstrap.pdf](results/publication_figures/06b_national_local_bootstrap.pdf)
- [07_pooled_performance.pdf](results/publication_figures/07_pooled_performance.pdf)
- [08_temporal_performance.pdf](results/publication_figures/08_temporal_performance.pdf)
- [09_shap_importance.pdf](results/publication_figures/09_shap_importance.pdf)

## 7. Additional outputs

- `models/ar_t{threshold}_fold{fold}.cbm` and `models/news_t{threshold}_fold{fold}.cbm`: baseline and combined models for thresholds 0, 10, 25, 50, 75 and folds 1–5.
- `national_vs_local_t50/`: additional national and national-local models.
- Root-level `bootstrap_summary.csv` and `bootstrap_replicates.csv`: earlier coverage-threshold bootstrap (25 and 50); use `robustness_t50/` for the final threshold-50 district/country intervals.
- `onset_detection_summary.csv`: probability-threshold 0.5 evaluation across coverage thresholds.
- `threshold_sensitivity.pdf`, `bootstrap_confidence_intervals.pdf`, `permutations_t50_rerun/onset_permutation_distributions.pdf`, and SHAP PDFs in `task6_observation_data_t50/`: existing figure exports.
- Fixed-budget results and their bootstrap intervals are computed in notebook 02 from the prediction CSV; separate CSV exports are not available. The notebook uses `budget`, `selection` and `rows` for the summary, selection masks and interval records respectively.
