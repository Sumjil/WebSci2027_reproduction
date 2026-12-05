"""Final temporal protocol. Run from any directory: python scripts/train_models.py.
Existing outputs are not overwritten unless --overwrite is passed.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from catboost import CatBoostClassifier
from sklearn.metrics import average_precision_score


ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data"

RESULTS_DIR = ROOT / "results" / "minimal_temporal_correction"


THRESHOLDS = [0, 10, 25, 50, 75]
BOOT_THRESHOLDS = [25, 50]
MODELS_DIR = RESULTS_DIR / "models"


TARGET = "target_crisis_binary"
DISTRICT = "ipc_geographic_unit_full"

THEMES = [
    "conflict", "displacement", "economic",
    "food_security", "governance", "health",
    "humanitarian", "weather", "other"
]

THEME_COLS = [f"{t}_category" for t in THEMES]
COV_COLS = [f"{t}_relative_coverage" for t in THEMES]
Z_COLS = [f"{t}_zscore" for t in THEMES]

CAT_FEATURES = ["ipc_period", "ipc_country"]

AR_FEATURES = [
    "ipc_lag_1",
    "ipc_persistence_2yr",
    "spatial_lag"
] + CAT_FEATURES

COMBINED_FEATURES = AR_FEATURES + COV_COLS + Z_COLS

CATBOOST_PARAMS = dict(
    iterations=1000,
    depth=6,
    learning_rate=0.03,
    loss_function="Logloss",
    eval_metric="AUC",
    task_type="CPU",
    random_seed=42,
    verbose=0
)

def initialize():
    global s1, monthly, monthly_features, lagged_news, dataset, folds
    s1 = pd.read_parquet(RAW / "stage1_features.parquet")
    monthly = pd.read_parquet(RAW / "ml_dataset_monthly.parquet")
    s1["ipc_period_start"] = pd.to_datetime(s1["ipc_period_start"])
    monthly["month"] = pd.to_datetime(monthly["year_month"])
    print(s1.shape, monthly.shape)
    monthly_features = monthly[[DISTRICT, "month", "article_count"] + THEME_COLS].copy().rename(columns={DISTRICT: "district_id"})
    total = monthly_features[THEME_COLS].sum(axis=1).clip(lower=1e-10)
    for theme in THEMES:
        monthly_features[f"{theme}_relative_coverage"] = monthly_features[f"{theme}_category"] / total

    def month_to_ipc_period(ts):
        if ts.month in (2, 3, 4, 5): return pd.Timestamp(ts.year, 2, 1)
        if ts.month in (6, 7, 8, 9): return pd.Timestamp(ts.year, 6, 1)
        if ts.month >= 10: return pd.Timestamp(ts.year, 10, 1)
        return pd.Timestamp(ts.year - 1, 10, 1)

    news = monthly_features.copy()
    news["source_period"] = news["month"].apply(month_to_ipc_period)
    lagged_news = news.groupby(["district_id", "source_period"]).agg({**{c: "mean" for c in COV_COLS}, "article_count": "sum", "month": "max"}).reset_index().rename(columns={"month": "latest_news_month"})
    lagged_news["ipc_period_start"] = lagged_news["source_period"] + pd.DateOffset(months=4)
    assert (lagged_news["latest_news_month"] < lagged_news["ipc_period_start"]).all()
    assert not lagged_news.duplicated(["district_id", "ipc_period_start"]).any()
    ipc = s1[[DISTRICT, "ipc_country", "ipc_district", "ipc_period_start", "ipc_reporting_date", "ipc_binary_crisis", "Ls", "y_h8"]].copy()
    ipc["ipc_reporting_date"] = pd.to_datetime(ipc["ipc_reporting_date"])
    ipc = ipc.sort_values([DISTRICT, "ipc_period_start"]).reset_index(drop=True)
    grp = ipc.groupby(DISTRICT)
    ipc["previous_ipc_date"] = grp["ipc_period_start"].shift(1)
    ipc["previous_reporting_date"] = grp["ipc_reporting_date"].shift(1)
    ar = ipc.copy()
    grp = ar.groupby(DISTRICT)
    ar["ipc_lag_1"] = grp["ipc_binary_crisis"].shift(1)
    ar["ipc_persistence_2yr"] = grp["ipc_binary_crisis"].transform(lambda x: x.shift(1).rolling(6, min_periods=3).mean())
    ar["ipc_persistence_2yr"] = ar["ipc_persistence_2yr"].fillna(ar["ipc_lag_1"])
    spatial = ipc[[DISTRICT, "ipc_period_start", "Ls"]].copy().rename(columns={"Ls": "spatial_lag", "ipc_period_start": "spatial_source_date"})
    spatial["ipc_period_start"] = spatial["spatial_source_date"] + pd.DateOffset(months=4)
    ar = ar.merge(spatial, on=[DISTRICT, "ipc_period_start"], how="left", validate="one_to_one")
    ar["ipc_period"] = ar["ipc_period_start"].dt.to_period("Q").dt.quarter.map(lambda q: f"Q{q}")
    ar[TARGET] = ar["y_h8"]
    ar["target_date"] = ar["ipc_period_start"] + pd.DateOffset(months=8)
    ar = ar.rename(columns={DISTRICT: "district_id"})
    regular = ar["ipc_period_start"].dt.month.isin([2, 6, 10]) & ar["ipc_period_start"].dt.day.eq(1)
    ar = ar.loc[regular].copy()
    dataset = ar.merge(lagged_news, on=["district_id", "ipc_period_start"], how="left", validate="one_to_one")
    for col in ["previous_ipc_date", "previous_reporting_date", "spatial_source_date", "latest_news_month"]:
        valid = dataset[col].notna()
        assert (dataset.loc[valid, col] < dataset.loc[valid, "ipc_period_start"]).all()
    folds = []
    for k, issue in enumerate(pd.date_range("2022-10-01", "2024-02-01", freq="4MS"), 1):
        end = issue - pd.DateOffset(months=12)
        start = end - pd.DateOffset(months=20)
        historical = monthly_features[(monthly_features["month"] >= start - pd.DateOffset(months=4)) & (monthly_features["month"] < end)].copy()
        folds.append(dict(fold_id=k, train_start=start, train_end=end, test_start=issue, historical_news=historical))


def prepare_fold(fold, threshold):
    historical = fold["historical_news"]
    coverage = historical.groupby("district_id")["article_count"].mean()
    eligible = coverage[coverage >= threshold].index
    # Original inner-join policy: require a matching news period.
    # Original AR complete-case policy: require all four numeric/seasonal AR fields.
    required = ["ipc_lag_1", "ipc_persistence_2yr", "spatial_lag", "ipc_period", "latest_news_month"]
    candidates = dataset[dataset["district_id"].isin(eligible)]
    train = candidates[candidates["ipc_period_start"].between(fold["train_start"], fold["train_end"])].dropna(subset=required + [TARGET]).copy()
    # Do not use test labels to decide which rows receive predictions.
    test = candidates[candidates["ipc_period_start"] == fold["test_start"]].dropna(subset=required).copy()
    assert (train["target_date"] < fold["test_start"]).all()
    stats = historical.groupby("district_id")[COV_COLS].agg(["mean", "std"])
    for df in [train, test]:
        for theme in THEMES:
            col, zcol = f"{theme}_relative_coverage", f"{theme}_zscore"
            mean = df["district_id"].map(stats[(col, "mean")]).to_numpy()
            std = df["district_id"].map(stats[(col, "std")]).to_numpy()
            raw = df[col].to_numpy(dtype=float)
            valid = np.isfinite(mean) & np.isfinite(std) & (std > 1e-6)
            with np.errstate(divide="ignore", invalid="ignore"):
                df[zcol] = np.where(valid, (raw - mean) / std, 0.0)
    return train, test, eligible

def prepare_X(df, features):
    X = df[features].copy()
    for col in CAT_FEATURES:
        X[col] = X[col].astype(str)
    return X

def train():
    for threshold in THRESHOLDS:
        predictions = []
        for fold in folds:
            train, test, _ = prepare_fold(fold, threshold)
            y_train = train[TARGET].astype(int)
            assert len(test) > 0 and y_train.nunique() == 2, (threshold, fold["fold_id"])
            ar_model = CatBoostClassifier(**CATBOOST_PARAMS, cat_features=CAT_FEATURES)
            ar_model.fit(prepare_X(train, AR_FEATURES), y_train)
            prob_ar = ar_model.predict_proba(prepare_X(test, AR_FEATURES))[:, 1]
            news_model = CatBoostClassifier(**CATBOOST_PARAMS, cat_features=CAT_FEATURES)
            news_model.fit(prepare_X(train, COMBINED_FEATURES), y_train)
            prob_news = news_model.predict_proba(prepare_X(test, COMBINED_FEATURES))[:, 1]
            pred = test[["district_id", "ipc_country", "ipc_period_start", "previous_ipc_date", "previous_reporting_date", "spatial_source_date", "latest_news_month", "target_date", "ipc_lag_1", TARGET]].copy()
            pred = pred.assign(fold_id=fold["fold_id"], threshold=threshold, forecast_issue_date=fold["test_start"], prob_ar=prob_ar, prob_combined=prob_news)
            ar_model.save_model(str(MODELS_DIR / f"ar_t{threshold}_fold{fold['fold_id']}.cbm"))
            news_model.save_model(str(MODELS_DIR / f"news_t{threshold}_fold{fold['fold_id']}.cbm"))
            predictions.append(pred)
            print(f"Threshold {threshold}, fold {fold['fold_id']}: train={len(train)}, test={len(test)}", flush=True)
        pd.concat(predictions, ignore_index=True).to_csv(RESULTS_DIR / f"predictions_threshold_{threshold}.csv", index=False)

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    expected = [RESULTS_DIR / f"predictions_threshold_{t}.csv" for t in THRESHOLDS]
    expected += [MODELS_DIR / f"{m}_t{t}_fold{k}.cbm" for t in THRESHOLDS for k in range(1, 6) for m in ("ar", "news")]
    if not args.overwrite and any(p.exists() for p in expected):
        parser.error("Existing outputs found. Use --overwrite only for an intentional rerun.")
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    initialize()
    train()
