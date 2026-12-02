import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
)

warnings.filterwarnings("ignore")


class Config:
    BASE_DIR = Path(__file__).resolve().parent.parent
    DATA_DIR = BASE_DIR / "DATA"
    DATASET_PATH = DATA_DIR / "dataset_nowcast_shocks.parquet"
    MONTHLY_GDELT_PATH = DATA_DIR / "modelling" / "monthly_gdelt_features.parquet"
    STRICT_DISTRICTS_PATH = DATA_DIR / "filtering" / "strict_filtered_districts.csv"
    RESULTS_DIR = BASE_DIR / "results" / "nowcast"

    TRAIN_WINDOW_MONTHS = 20
    IPC_PERIOD_MONTHS = 4
    MONTHLY_DATA_START = pd.Timestamp("2020-02-01")
    THRESHOLD = 0.5
    SHOCK_K = "2_5"
    TARGET = "target_crisis_binary"

    NEWS_THEMES = [
        "conflict", "displacement", "economic", "food_security",
        "governance", "health", "humanitarian", "weather", "other",
    ]

    AR_FEATURES = [
        "ipc_lag_1",
        "ipc_persistence_2yr",
        "spatial_lag",
        "ipc_period",
        "ipc_country",
    ]

    BASE_NEWS_FEATURES = (
        [f"{t}_relative_coverage" for t in NEWS_THEMES]
        + [f"{t}_zscore" for t in NEWS_THEMES]
    )

    RELATIVE_SHOCK_FEATURES = [
        f"{t}_binary_shock_k2_5" for t in NEWS_THEMES
    ]

    ABSOLUTE_SHOCK_FEATURES = [
        f"{t}_abs_binary_shock_k2_5" for t in NEWS_THEMES
    ]

    FEATURE_SETS = {
        "AR": AR_FEATURES,
        "AR + News": AR_FEATURES + BASE_NEWS_FEATURES,
        "AR + News + Relative Shock":
            AR_FEATURES + BASE_NEWS_FEATURES + RELATIVE_SHOCK_FEATURES,
        "AR + News + Absolute Shock":
            AR_FEATURES + BASE_NEWS_FEATURES + ABSOLUTE_SHOCK_FEATURES,
    }

    CATBOOST_PARAMS = dict(
        iterations=1000,
        depth=6,
        learning_rate=0.03,
        loss_function="Logloss",
        eval_metric="AUC",
        task_type="CPU",
        random_seed=42,
        verbose=0,
    )


def generate_rolling_folds(df, cfg):
    all_starts = sorted(df["ipc_period_start"].unique())
    folds = []
    fold_id = 0

    for test_start in all_starts:
        test_start = pd.Timestamp(test_start)
        train_end = test_start - pd.DateOffset(months=cfg.IPC_PERIOD_MONTHS)
        train_start = train_end - pd.DateOffset(months=cfg.TRAIN_WINDOW_MONTHS)

        if train_start < cfg.MONTHLY_DATA_START:
            continue

        train_mask = (
            (df["ipc_period_start"] >= train_start)
            & (df["ipc_period_start"] <= train_end)
        )
        test_mask = df["ipc_period_start"] == test_start

        train_idx = df.index[train_mask].tolist()
        test_idx = df.index[test_mask].tolist()

        if len(train_idx) < 50 or len(test_idx) < 5:
            continue

        fold_id += 1
        folds.append({
            "fold_id": fold_id,
            "train_start": train_start,
            "train_end": train_end,
            "test_start": test_start,
            "train_idx": train_idx,
            "test_idx": test_idx,
        })

    return folds


def compute_fold_news_features(df_train, df_test, monthly_gdelt, train_end, cfg):
    baseline = monthly_gdelt[monthly_gdelt["month"] <= train_end].copy()
    cov_cols = [f"{t}_relative_coverage" for t in cfg.NEWS_THEMES]

    stats = baseline.groupby("district_id")[cov_cols].agg(["mean", "std"])
    stats.columns = [f"{a}__{b}" for a, b in stats.columns]

    def apply(df_split):
        out = df_split.copy()
        s = stats.reindex(out["district_id"].values)

        for theme in cfg.NEWS_THEMES:
            cov = f"{theme}_relative_coverage"
            z = f"{theme}_zscore"

            means = s[f"{cov}__mean"].values
            stds = s[f"{cov}__std"].values
            raw = out[cov].values.astype(float)

            valid = np.isfinite(means) & np.isfinite(stds) & (stds > 1e-6)
            out[z] = np.where(valid, (raw - means) / stds, 0.0)

        return out

    return apply(df_train), apply(df_test)


def prep_X(df, features):
    X = df[features].copy()
    if "ipc_period" in X.columns:
        X["ipc_period"] = X["ipc_period"].astype(str)
    if "ipc_country" in X.columns:
        X["ipc_country"] = X["ipc_country"].astype(str)
    return X


def categorical_indices(features):
    return [
        features.index(c)
        for c in ["ipc_period", "ipc_country"]
        if c in features
    ]


def compute_metrics(y_true, y_prob, threshold=0.5):
    y_true = np.asarray(y_true).astype(int)
    y_pred = (np.asarray(y_prob) >= threshold).astype(int)

    return {
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "roc_auc": float(roc_auc_score(y_true, y_prob))
            if len(np.unique(y_true)) == 2 else np.nan,
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }


def safe_name(model_name):
    return (
        model_name.lower()
        .replace(" + ", "_")
        .replace(" ", "_")
    )


def run_single_fold(fold, df, monthly_gdelt, cfg):
    train = df.loc[fold["train_idx"]].copy()
    test = df.loc[fold["test_idx"]].copy()

    train, test = compute_fold_news_features(
        train, test, monthly_gdelt, fold["train_end"], cfg
    )

    y_train = train[cfg.TARGET].astype(int).values
    y_test = test[cfg.TARGET].astype(int).values

    record = {
        "fold_id": fold["fold_id"],
        "train_start": str(fold["train_start"].date()),
        "train_end": str(fold["train_end"].date()),
        "test_start": str(fold["test_start"].date()),
        "n_train": len(train),
        "n_test": len(test),
        "n_pos_test": int(y_test.sum()),
        "prevalence_test": float(y_test.mean()),
    }

    pred_df = test[
        ["district_id", "ipc_period_start", cfg.TARGET, "ipc_lag_1"]
    ].copy()
    pred_df["fold_id"] = fold["fold_id"]

    fi_frames = []
    models = {}

    for model_name, features in cfg.FEATURE_SETS.items():
        X_train = prep_X(train, features)
        X_test = prep_X(test, features)

        model = CatBoostClassifier(
            **cfg.CATBOOST_PARAMS,
            cat_features=categorical_indices(features),
        )
        model.fit(X_train, y_train)

        prob = model.predict_proba(X_test)[:, 1]
        metrics = compute_metrics(y_test, prob, cfg.THRESHOLD)
        name = safe_name(model_name)

        pred_df[f"prob_{name}"] = prob
        pred_df[f"pred_{name}"] = (prob >= cfg.THRESHOLD).astype(int)

        for metric, value in metrics.items():
            record[f"{name}_{metric}"] = value

        fi_frames.append(pd.DataFrame({
            "feature": features,
            "importance": model.get_feature_importance(),
            "fold_id": fold["fold_id"],
            "model": model_name,
        }))
        models[model_name] = model

    return record, pred_df, pd.concat(fi_frames, ignore_index=True), models


def save_outputs(fold_records, predictions, fi_frames, model_sets, cfg):
    cfg.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    model_dir = cfg.RESULTS_DIR / "models"
    model_dir.mkdir(exist_ok=True)

    fold_df = pd.DataFrame(fold_records)
    pred_df = pd.concat(predictions, ignore_index=True)
    fi_df = pd.concat(fi_frames, ignore_index=True)

    fold_df.to_csv(cfg.RESULTS_DIR / "fold_results.csv", index=False)
    pred_df.to_csv(cfg.RESULTS_DIR / "fold_predictions.csv", index=False)

    fi_mean = (
        fi_df.groupby(["model", "feature"])["importance"]
        .mean()
        .reset_index()
        .rename(columns={"importance": "mean_importance"})
        .sort_values(["model", "mean_importance"], ascending=[True, False])
    )
    fi_mean.to_csv(cfg.RESULTS_DIR / "feature_importance.csv", index=False)

    file_prefix = {
        "AR": "ar",
        "AR + News": "ar_news",
        "AR + News + Relative Shock": "relative_shock",
        "AR + News + Absolute Shock": "absolute_shock",
    }

    for fold_id, models in model_sets:
        for model_name, model in models.items():
            model.save_model(
                str(model_dir / f"{file_prefix[model_name]}_fold_{fold_id}.cbm")
            )

    rows = []
    for model_name in cfg.FEATURE_SETS:
        name = safe_name(model_name)
        row = {"Model": model_name}

        for metric in ["pr_auc", "roc_auc", "precision", "recall", "f1"]:
            col = f"{name}_{metric}"
            row[f"{metric}_mean"] = fold_df[col].mean()
            row[f"{metric}_std"] = fold_df[col].std()

        rows.append(row)

    comparison = pd.DataFrame(rows)
    ar_news = comparison.loc[
        comparison["Model"] == "AR + News"
    ].iloc[0]

    comparison["delta_pr_auc_vs_ar_news"] = (
        comparison["pr_auc_mean"] - ar_news["pr_auc_mean"]
    )
    comparison["delta_f1_vs_ar_news"] = (
        comparison["f1_mean"] - ar_news["f1_mean"]
    )

    comparison.to_csv(
        cfg.RESULTS_DIR / "model_comparison.csv",
        index=False,
    )

    with open(cfg.RESULTS_DIR / "metrics_summary.json", "w") as f:
        json.dump(
            comparison.set_index("Model").to_dict(orient="index"),
            f,
            indent=2,
        )

    return comparison


def main():
    cfg = Config()

    print("=" * 78)
    print("NOWCAST EXPERIMENT: News_t -> IPC_t")
    print("=" * 78)

    df = pd.read_parquet(cfg.DATASET_PATH)
    df["ipc_period_start"] = pd.to_datetime(df["ipc_period_start"])

    monthly = pd.read_parquet(cfg.MONTHLY_GDELT_PATH)
    monthly["month"] = pd.to_datetime(monthly["month"])

    strict = pd.read_csv(cfg.STRICT_DISTRICTS_PATH)["district"].tolist()
    df = df[df["district_id"].isin(strict)].copy()

    required = sorted({
        feature
        for features in cfg.FEATURE_SETS.values()
        for feature in features
    })
    missing = [c for c in required if c not in df.columns]

    if missing:
        raise ValueError(f"Missing features: {missing}")

    print(f"Rows: {len(df):,}")
    print(f"Districts: {df['district_id'].nunique():,}")
    print(f"Nowcast prevalence: {df[cfg.TARGET].mean():.2%}")

    folds = generate_rolling_folds(df, cfg)
    print(f"Folds: {len(folds)}")

    fold_records = []
    predictions = []
    fi_frames = []
    model_sets = []

    for fold in folds:
        print(
            f"Fold {fold['fold_id']}: "
            f"train {fold['train_start'].date()} -> {fold['train_end'].date()} | "
            f"test {fold['test_start'].date()}"
        )

        record, pred_df, fi_df, models = run_single_fold(
            fold, df, monthly, cfg
        )

        fold_records.append(record)
        predictions.append(pred_df)
        fi_frames.append(fi_df)
        model_sets.append((fold["fold_id"], models))

        print(
            f"  PR-AUC | "
            f"AR {record['ar_pr_auc']:.4f} | "
            f"News {record['ar_news_pr_auc']:.4f} | "
            f"Relative {record['ar_news_relative_shock_pr_auc']:.4f} | "
            f"Absolute {record['ar_news_absolute_shock_pr_auc']:.4f}"
        )

    comparison = save_outputs(
        fold_records,
        predictions,
        fi_frames,
        model_sets,
        cfg,
    )

    cols = [
        "Model",
        "pr_auc_mean",
        "pr_auc_std",
        "roc_auc_mean",
        "precision_mean",
        "recall_mean",
        "f1_mean",
        "delta_pr_auc_vs_ar_news",
        "delta_f1_vs_ar_news",
    ]

    print("\n" + "=" * 78)
    print("NOWCAST MODEL COMPARISON")
    print("=" * 78)
    print(
        comparison[cols].to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )
    print(f"\nSaved to: {cfg.RESULTS_DIR}")


if __name__ == "__main__":
    main()
