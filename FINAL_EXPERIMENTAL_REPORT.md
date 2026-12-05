# WebSci 2027 — Final Experimental Update

## 1. Data and feature construction

The final modelling pipeline uses `data/stage1_features.parquet` (IPC and spatial features) and `data/ml_dataset_monthly.parquet` (monthly news aggregates). The audited inputs contained 44,429 IPC rows across 4,552 district identifiers and 114,012 monthly news rows across 4,572 identifiers. The IPC input spans February 2020–November 2024; monthly news spans January 2021–December 2024. District identifiers use full geographic names. Forecast issues are restricted to the first day of February, June and October; earlier irregular IPC assessments can still contribute to historical lags.

The binary target is IPC crisis status (IPC >= 3) eight months after the forecast issue. The supplied nonmissing `y_h8` targets were checked against exact district/date matches at +8 months (31,119 matches). Onset evaluation is restricted to observations whose previous observed IPC crisis indicator is zero. This is an operational proxy based on the previous available assessment, not necessarily the immediately preceding scheduled assessment.

AR predictors: previous observed binary IPC status, mean of up to six previous observations (minimum three) for persistence, spatial IPC lag from exactly four months earlier, seasonal quarter and country. Persistence falls back to the previous observed status if insufficient history is available. The spatial weights are supplied upstream; their exact construction is not independently verified.

News predictors: nine themes (conflict, displacement, economic, food security, governance, health, humanitarian, weather, other). Monthly relative coverage divides each theme count by the sum of the nine theme counts, clipped below at 1e-10. The previous completed four-month window supplies the mean monthly relative coverage for each theme and summed article count. The nine standardised features use district-specific historical monthly means and sample standard deviations fitted separately per fold. Article count is used for coverage eligibility and descriptive analysis, not as an additional predictor. AR+News adds 18 news features to the five AR predictors.

### Missing data and eligibility

- No missing IPC periods or news months are synthesised. News aggregation uses available monthly records; a partial four-month window can therefore contribute.
- Missing prior IPC status, persistence after fallback, exact lagged spatial feature or matching news window excludes a row from both models. The same eligibility and complete-case policy applies to AR and AR+News.
- Historical coverage is the mean article count over observed district-month records, not over a calendar grid with missing months treated as zero. Districts must meet the threshold using only the fold's historical news window.
- Invalid historical means or standard deviations, or standard deviations <= 1e-6, produce a standardised feature of zero. This is a standardisation fallback, not imputation of an absent news window.
- Missing training outcomes are excluded. Test rows with unknown outcomes still receive predictions; they are excluded only from outcome-based evaluation. At threshold 50, 1,532 rows receive predictions, 1,463 have known outcomes; 1,088 are onset-eligible, of which 1,067 have known outcomes and 99 are positive.

## 2. Temporal protocol and training

The corrected protocol uses lagged news and spatial IPC, fold-specific historical filtering and a 12-month gap between the latest training predictor period and forecast issuance. The nominal forecast horizon remains eight months. Training predictor dates span 20 months with inclusive endpoints (six regular issue dates). Historical monthly news for coverage and standardisation spans from four months before training start up to, but excluding, training end.

| Fold | Training start | Training end | Forecast issue |
|---|---|---|---|
| 1 | 2020-02-01 | 2021-10-01 | 2022-10-01 |
| 2 | 2020-06-01 | 2022-02-01 | 2023-02-01 |
| 3 | 2020-10-01 | 2022-06-01 | 2023-06-01 |
| 4 | 2021-02-01 | 2022-10-01 | 2023-10-01 |
| 5 | 2021-06-01 | 2023-02-01 | 2024-02-01 |

Training targets precede forecast issuance; the latest nominal target is four months before issue. Prior IPC dates, recorded reporting dates, spatial source dates and latest news months are checked to precede issue. The reporting-date field equals the IPC period start in the audited input, so these checks cannot establish actual publication availability. 

Both models use identical training rows, test rows and CatBoost settings: 1,000 iterations, depth 6, learning rate 0.03, Logloss objective, AUC evaluation metric, CPU, seed 42. Country and seasonal quarter are categorical. Test labels are not used to select prediction rows or fit models. 

## 3. Coverage sensitivity

| Threshold | Evaluated rows | Onset-eligible | Onsets | Overall AP gain | Onset AP gain |
|---:|---:|---:|---:|---:|---:|
| 0 | 10421 | 7655 | 722 | -0.0073 | 0.0166 |
| 10 | 3327 | 2460 | 235 | 0.0047 | 0.0250 |
| 25 | 1999 | 1477 | 146 | -0.0042 | 0.0101 |
| 50 | 1463 | 1067 | 99 | 0.0234 | 0.0695 |
| 75 | 1215 | 887 | 67 | 0.0306 | -0.0069 |

Coverage diagnostics additionally examine thresholds 100, 150 and 200 without corresponding model comparisons. Threshold 50 was chosen after exploratory sensitivity analysis; it is not independently validated. The mean eligible district count before other filters is 380 at threshold 50. The five folds contain 6,963 training rows in total. Higher thresholds change sample size and geography, so comparisons are not controlled estimates of the effect of reporting volume. In particular, the onset gain is not monotonic.

## 4. Main predictive results

| Metric | AR | AR+News | Gain |
|---|---:|---:|---:|
| Overall pooled AP | 0.7518 | 0.7752 | 0.0234 |
| Overall mean-fold AP | 0.7986 | 0.8158 | 0.0172 |
| Onset pooled AP | 0.1672 | 0.2367 | 0.0695 |

Pooled AP combines held-out predictions across periods; mean-fold AP averages period-specific AP. The overall sample contains 1,463 evaluated rows and 424 positives; the onset sample contains 99 positives. The relative pooled onset AP gain is 41.5%. Onset gains are positive in four of five folds, with 76 of 99 onsets in June and October 2023. This is evidence of heterogeneous performance, not a uniform improvement.

At probability threshold 0.5, both models detect three onsets: one common detection, two rescued and two lost under AR+News, 94 missed by both. There is no net improvement in onset detections at this threshold.

### Fixed-budget ranking

Within each fold, select the top ceil(k * n) evaluated onset-eligible rows by predicted risk, breaking ties by district identifier. Both models have the same alert budget.

| Budget | Alerts per model | AR TP | News TP | AR precision | News precision | AR recall | News recall |
|---|---:|---:|---:|---:|---:|---:|---:|
| Top 10% | 109 | 16 | 41 | 0.1468 | 0.3761 | 0.1616 | 0.4141 |
| Top 20% | 216 | 42 | 56 | 0.1944 | 0.2593 | 0.4242 | 0.5657 |

Paired district bootstrap (1,000 replicates, fixed selection masks, no reranking): top-10% precision gain 0.2294, 95% CI [0.1325, 0.3408]; recall gain 0.2525 [0.1290, 0.3895]. Top-20% precision gain 0.0648 [-0.0028, 0.1369]; recall gain 0.1414 [-0.0320, 0.3048]. These are retrospective evaluated-only budgets, not a prospective operational validation.

## 5. Geographic permutation tests

Shuffle the complete 18-feature news vector jointly within period (global) or country and period (within-country), independently in train and test. Refit AR+News for each permutation while retaining the fixed AR reference. Each scheme has 200 repetitions across five folds. The repeat run reproduced the summary to four decimal places.

| Scheme | Metric | Observed gain | Null mean | Central 95% null interval | One-sided p |
|---|---|---:|---:|---|---:|
| Global | Overall mean-fold | 0.0172 | -0.0208 | [-0.0411, 0.0004] | 0.0050 |
| Global | Overall pooled | 0.0234 | -0.0157 | [-0.0411, 0.0088] | 0.0050 |
| Global | Onset pooled | 0.0695 | -0.0032 | [-0.0246, 0.0272] | 0.0050 |
| Within-country | Overall mean-fold | 0.0172 | -0.0030 | [-0.0308, 0.0263] | 0.0945 |
| Within-country | Overall pooled | 0.0234 | 0.0107 | [-0.0265, 0.0422] | 0.2836 |
| Within-country | Onset pooled | 0.0695 | 0.0504 | [-0.0044, 0.1248] | 0.2736 |

The one-sided Monte Carlo p-value is (1 + number of null gains >= observed)/(201). These are null distribution quantiles, not confidence intervals for the observed effect. Mean fractions of changed news vectors among test onset-eligible rows are 99.2% and 87.4%, respectively. Replicate files retain seeds, singleton-group counts and reassignment diagnostics. Within-country shuffling retains approximately 72.6% of the observed onset gain on average. This is compatible with shared country-period information; it neither establishes a national mechanism nor rules out district-specific information. The tests are exploratory and conditional on the selected threshold.

## 6. Robustness checks

Paired cluster bootstrap resamples entire districts or countries with replacement, retaining all their observations and fixed paired predictions. AP differences are recomputed for each replicate; single-class samples are skipped. Percentile intervals are unadjusted and conditional on the chosen threshold.

| Sample | Cluster | Clusters | Observed gain | 95% CI | Valid replicates |
|---|---|---:|---:|---|---:|
| Overall | District | 352 | 0.0234 | [0.0056, 0.0424] | 1000 |
| Overall | Country | 17 | 0.0234 | [-0.0453, 0.0864] | 1000 |
| Onset | District | 271 | 0.0695 | [0.0192, 0.1281] | 1000 |
| Onset | Country | 15 | 0.0695 | [-0.1175, 0.2045] | 997 |

District-level intervals exclude zero; country-level intervals do not. Geographic generalisability remains uncertain.

### Country exclusions

| Excluded | Remaining onsets | Overall gain | Onset gain |
|---|---:|---:|---:|
| None | 99 | 0.0234 | 0.0695 |
| Sudan | 53 | 0.0083 | 0.0095 |
| Zimbabwe | 92 | 0.0237 | 0.0741 |
| Nigeria | 57 | 0.0069 | -0.0067 |

Sudan contributes 46/46 positive onset-eligible observations, Nigeria 42/693, Zimbabwe 7/25, Mozambique 3/70 and Kenya 1/63. The remaining ten countries contribute no observed onsets. Sudan alone cannot provide an informative within-country discrimination AP because all its onset-eligible outcomes are positive. Excluding Sudan sharply reduces the gain; excluding Nigeria reverses it. These are evaluation exclusions, not retraining or held-out-country validation.

### Forecast-period exclusions

| Excluded issue | Overall gain | Onset gain |
|---|---:|---:|
| 2022-10 | 0.0419 | 0.0868 |
| 2023-02 | 0.0210 | 0.1076 |
| 2023-06 | 0.0082 | 0.0424 |
| 2023-10 | 0.0405 | 0.0513 |
| 2024-02 | 0.0071 | 0.0808 |

Pooled gains remain positive after excluding any one forecast period. This is stronger evidence of temporal robustness within the observed periods than of geographic robustness, but is not an independent temporal validation.

## 7. National versus local news

For each fold and country-period, take the unweighted mean of each of the 18 district news features across historically eligible districts with available news and known country. Aggregation does not depend on IPC outcomes or AR completeness. Attach the national vector to each district in that country-period. All targets remain district-level; the national features are not a separate national news corpus. Reuse AR and AR+Local predictions and train two additional specifications on matched rows and settings.

| Model | Overall mean-fold AP | Overall pooled AP | Onset pooled AP |
|---|---:|---:|---:|
| AR | 0.7986 | 0.7518 | 0.1672 |
| AR+Local | 0.8158 | 0.7752 | 0.2367 |
| AR+National | 0.8049 | 0.7328 | 0.1871 |
| AR+National+Local | 0.7925 | 0.7601 | 0.2123 |

| Comparison | Overall pooled gain (95% CI) | Onset pooled gain (95% CI) |
|---|---|---|
| National minus AR | -0.0190 [-0.0342, -0.0035] | 0.0198 [0.0044, 0.0378] |
| Local minus National | 0.0425 [0.0222, 0.0628] | 0.0496 [0.0013, 0.1034] |
| Both minus Local | -0.0152 [-0.0314, 0.0027] | -0.0244 [-0.0523, -0.0006] |

These are paired district-cluster percentile intervals (1,000 replicates), unadjusted for multiple comparisons. Local features perform best on all three reported AP metrics. Simple national averaging does not reproduce the local model's gain; adding national features does not improve the local model. This does not contradict within-country permutation: shuffling preserves a distribution of district features, whereas averaging collapses it to one vector.

## 8. Observation-level analysis and SHAP

The exports provide probabilities for all 1,088 onset-eligible observations, including 21 with unknown outcomes, and detailed data for all 99 observed onsets. The latter include article count, nine thematic shares, previous-period shares, changes, model probabilities and SHAP values. Previous-period composition is available for all 99 observed onsets. Risk ranks are computed within fold over all eligible rows (rank 1 highest; average ties); positive AR rank minus AR+News rank indicates improved risk position. This ranking population differs from the evaluated-only fixed-budget analysis.

SHAP uses saved CatBoost AR+News models; predictions and raw-score additivity are checked in the generation code. Attributions explain raw log-odds relative to the fold-specific expected value, not the difference between AR and AR+News. The largest mean absolute news attributions among observed onsets are displacement relative coverage (0.3725), food security relative coverage (0.2513), weather relative coverage (0.2047) and conflict relative coverage (0.1801). These are descriptive conditional summaries, not causal effects or evidence of statistical significance. 

## 9. Conclusions and limitations

- News improves pooled onset risk ranking under the corrected protocol; no net detection gain is observed at probability threshold 0.5.
- District bootstrap and global permutation support the gain, but country bootstrap intervals include zero and country exclusions show substantial geographic dependence.
- Local news achieves the highest AP among the four evaluated model specifications.
- Coverage threshold 50 was selected exploratorily; intervals do not account for selection or multiple comparisons. Fixed-budget evaluation is retrospective.
- Actual IPC publication delays, upstream spatial weighting and geographic matching remain unverified.
