"""
build_dataset.py
================
Reconstructs the three pipeline inputs from the two raw source files:

  DATA/raw/stage1_features.parquet
  DATA/raw/ml_dataset_monthly.parquet

Outputs:
  DATA/filtering/strict_filtered_districts.csv
  DATA/filtering/district_coverage_stats.csv
  DATA/dataset_binary_shock_multiwindow.parquet
  DATA/modelling/monthly_gdelt_features.parquet
"""

import warnings
warnings.filterwarnings("ignore")

import json
import numpy as np
import pandas as pd
from pathlib import Path


BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / "DATA"
RAW_DIR = DATA_DIR / "raw"

STRICT_THRESHOLD = 75

THEMES = [
    "conflict",
    "displacement",
    "economic",
    "food_security",
    "governance",
    "health",
    "humanitarian",
    "weather",
    "other",
]

THEME_COLS = [
    f"{t}_category"
    for t in THEMES
]

EPSILON = 1e-10


# ============================================================
# 1. DISTRICT FILTER
# ============================================================

def build_district_filter(
    df_monthly: pd.DataFrame
) -> list[str]:

    print(
        "\n-- 1. District filter "
        "-----------------------------------------"
    )

    stats = (
        df_monthly
        .groupby(
            "ipc_geographic_unit_full"
        )["article_count"]
        .agg([
            "mean",
            "median",
            "count",
            "sum",
        ])
        .reset_index()
        .rename(
            columns={
                "ipc_geographic_unit_full":
                    "district",
                "mean":
                    "mean_articles_per_month",
                "median":
                    "median_articles_per_month",
                "count":
                    "n_months_observed",
                "sum":
                    "total_articles",
            }
        )
        .sort_values(
            "mean_articles_per_month",
            ascending=False,
        )
        .reset_index(drop=True)
    )

    strict = stats[
        stats[
            "mean_articles_per_month"
        ] >= STRICT_THRESHOLD
    ].copy()

    print(
        f"   Total districts with any news : "
        f"{len(stats):,}"
    )

    print(
        f"   Strict (>= {STRICT_THRESHOLD}/month): "
        f"{len(strict):,}"
    )

    out_dir = (
        DATA_DIR
        / "filtering"
    )

    out_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    sensitivity_rows = []

    for t in [
        50,
        75,
        100,
        125,
        150,
        200,
    ]:

        n = int(
            (
                stats[
                    "mean_articles_per_month"
                ] >= t
            ).sum()
        )

        sensitivity_rows.append(
            {
                "threshold": t,
                "n_districts": n,
            }
        )

    sens_df = pd.DataFrame(
        sensitivity_rows
    )

    sens_df.to_csv(
        out_dir
        / "coverage_threshold_sensitivity.csv",
        index=False,
    )

    strict[
        [
            "district",
            "mean_articles_per_month",
            "n_months_observed",
        ]
    ].to_csv(
        out_dir
        / "strict_filtered_districts.csv",
        index=False,
    )

    stats.to_csv(
        out_dir
        / "district_coverage_stats.csv",
        index=False,
    )

    return (
        strict[
            "district"
        ].tolist()
    )


# ============================================================
# 2. AR FEATURES
# ============================================================

def build_ar_features(
    df_s1: pd.DataFrame,
    strict_districts: list[str],
) -> pd.DataFrame:

    print(
        "\n-- 2. AR features "
        "---------------------------------------------"
    )

    df = df_s1.copy()

    df[
        "ipc_period_start"
    ] = pd.to_datetime(
        df[
            "ipc_period_start"
        ]
    )

    df = df[
        df[
            "ipc_geographic_unit_full"
        ].isin(
            strict_districts
        )
    ].copy()

    df = (
        df
        .sort_values(
            [
                "ipc_geographic_unit_full",
                "ipc_period_start",
            ]
        )
        .reset_index(drop=True)
    )

    grp = df.groupby(
        "ipc_geographic_unit_full"
    )

    df["ipc_lag_1"] = (
        grp[
            "ipc_binary_crisis"
        ]
        .shift(1)
    )

    df[
        "ipc_persistence_2yr"
    ] = grp[
        "ipc_binary_crisis"
    ].transform(
        lambda x:
            x.shift(1)
            .rolling(
                window=6,
                min_periods=3,
            )
            .mean()
    )

    df[
        "spatial_lag"
    ] = df["Ls"]

    df[
        "ipc_period"
    ] = (
        "Q"
        + df[
            "ipc_period_start"
        ]
        .dt
        .quarter
        .astype(str)
    )

    df[
        "target_crisis_binary"
    ] = (
        df["y_h8"]
        .astype(float)
    )

    df = (
        df
        .dropna(
            subset=[
                "ipc_lag_1"
            ]
        )
        .reset_index(drop=True)
    )

    df[
        "ipc_persistence_2yr"
    ] = (
        df[
            "ipc_persistence_2yr"
        ]
        .fillna(
            df[
                "ipc_lag_1"
            ]
        )
    )

    df = (
        df
        .dropna(
            subset=[
                "target_crisis_binary"
            ]
        )
        .reset_index(drop=True)
    )

    keep = [
        "ipc_geographic_unit_full",
        "ipc_country",
        "ipc_district",
        "ipc_period_start",
        "ipc_lag_1",
        "ipc_persistence_2yr",
        "spatial_lag",
        "ipc_period",
        "target_crisis_binary",
    ]

    return df[
        keep
    ].copy()


# ============================================================
# 3. MONTHLY GDELT FEATURES
# ============================================================

def build_monthly_gdelt_features(
    df_monthly: pd.DataFrame,
    strict_districts: list[str],
) -> pd.DataFrame:

    print(
        "\n-- 3. Monthly GDELT features "
        "------------------------------"
    )

    df = df_monthly[
        df_monthly[
            "ipc_geographic_unit_full"
        ].isin(
            strict_districts
        )
    ].copy()

    df[
        "month"
    ] = pd.to_datetime(
        df[
            "year_month"
        ]
    )

    total = (
        df[
            THEME_COLS
        ]
        .sum(axis=1)
        .clip(
            lower=EPSILON
        )
    )

    for theme, col in zip(
        THEMES,
        THEME_COLS,
    ):

        df[
            f"{theme}_relative_coverage"
        ] = (
            df[col]
            / total
        )

    df[
        "district_id"
    ] = (
        df[
            "ipc_geographic_unit_full"
        ]
    )

    keep = (
        [
            "district_id",
            "month",
            "article_count",
        ]
        + THEME_COLS
        + [
            f"{t}_relative_coverage"
            for t in THEMES
        ]
    )

    return (
        df[
            keep
        ]
        .copy()
        .reset_index(drop=True)
    )


# ============================================================
# 4. FINAL DATASET
# ============================================================

def build_final_dataset(
    ar_df: pd.DataFrame,
    df_monthly: pd.DataFrame,
    strict_districts: list[str],
) -> pd.DataFrame:

    print(
        "\n-- 4. Merge -> "
        "dataset_binary_shock_multiwindow.parquet "
        "----------------"
    )

    df = df_monthly[
        df_monthly[
            "ipc_geographic_unit_full"
        ].isin(
            strict_districts
        )
    ].copy()

    df[
        "month_dt"
    ] = pd.to_datetime(
        df[
            "year_month"
        ]
    )

    # --------------------------------------------------------
    # Month -> 4-month IPC period
    # --------------------------------------------------------

    def month_to_ipc_period(ts):

        m = ts.month
        y = ts.year

        if m in (
            2,
            3,
            4,
            5,
        ):
            return pd.Timestamp(
                y,
                2,
                1,
            )

        if m in (
            6,
            7,
            8,
            9,
        ):
            return pd.Timestamp(
                y,
                6,
                1,
            )

        if m >= 10:
            return pd.Timestamp(
                y,
                10,
                1,
            )

        return pd.Timestamp(
            y - 1,
            10,
            1,
        )

    df[
        "ipc_period_start"
    ] = (
        df[
            "month_dt"
        ]
        .apply(
            month_to_ipc_period
        )
    )

    # --------------------------------------------------------
    # Monthly relative coverage
    # --------------------------------------------------------

    total = (
        df[
            THEME_COLS
        ]
        .sum(axis=1)
        .clip(
            lower=EPSILON
        )
    )

    for theme, col in zip(
        THEMES,
        THEME_COLS,
    ):

        df[
            f"{theme}_relative_coverage"
        ] = (
            df[col]
            / total
        )

    df = df.sort_values(
        [
            "ipc_geographic_unit_full",
            "month_dt",
        ]
    )

    # --------------------------------------------------------
    # Binary shock grid
    # --------------------------------------------------------

    K_VALUES = [
        1.5,
        2.0,
        2.5,
        3.0,
    ]

    ROLLING_WINDOWS = [
        3,
        6,
        12,
    ]

    for theme in THEMES:

        cov = (
            f"{theme}_relative_coverage"
        )

        for window in ROLLING_WINDOWS:

            min_periods = max(
                2,
                window // 2,
            )

            rolling_mean = (
                df
                .groupby(
                    "ipc_geographic_unit_full"
                )[cov]
                .transform(
                    lambda x:
                        x.shift(1)
                        .rolling(
                            window=window,
                            min_periods=min_periods,
                        )
                        .mean()
                )
            )

            rolling_std = (
                df
                .groupby(
                    "ipc_geographic_unit_full"
                )[cov]
                .transform(
                    lambda x:
                        x.shift(1)
                        .rolling(
                            window=window,
                            min_periods=min_periods,
                        )
                        .std()
                )
            )

            window_name = (
                f"w{window}"
            )

            for k in K_VALUES:

                k_name = (
                    str(k)
                    .replace(
                        ".",
                        "_",
                    )
                )

                threshold = (
                    rolling_mean
                    + k
                    * rolling_std
                )

                df[
                    f"{theme}_binary_shock_"
                    f"{window_name}_"
                    f"k{k_name}"
                ] = (
                    (
                        df[cov]
                        > threshold
                    )
                    & rolling_mean.notna()
                    & rolling_std.notna()
                ).astype(int)

    # --------------------------------------------------------
    # Global rolling z-scores
    # --------------------------------------------------------

    df = df.sort_values(
        [
            "ipc_geographic_unit_full",
            "month_dt",
        ]
    )

    for theme, col in zip(
        THEMES,
        THEME_COLS,
    ):

        log_col = (
            f"{theme}_log"
        )

        df[
            log_col
        ] = np.log1p(
            df[col]
        )

        grp = df.groupby(
            "ipc_geographic_unit_full"
        )[log_col]

        mu = grp.transform(
            lambda x:
                x.rolling(
                    12,
                    min_periods=6,
                )
                .mean()
                .shift(1)
        )

        sig = grp.transform(
            lambda x:
                x.rolling(
                    12,
                    min_periods=6,
                )
                .std()
                .shift(1)
        )

        df[
            f"{theme}_zscore"
        ] = (
            (
                df[
                    log_col
                ]
                - mu
            )
            / (
                sig
                + EPSILON
            )
        ).fillna(0)

    # --------------------------------------------------------
    # Monthly -> IPC period aggregation
    # --------------------------------------------------------

    binary_shock_cols = [
        (
            f"{theme}_binary_shock_"
            f"w{window}_"
            f"k{str(k).replace('.', '_')}"
        )
        for theme in THEMES
        for window in ROLLING_WINDOWS
        for k in K_VALUES
    ]

    keys = [
        "ipc_geographic_unit_full",
        "ipc_period_start",
    ]

    relative_cols = [
        f"{t}_relative_coverage"
        for t in THEMES
    ]

    zscore_cols = [
        f"{t}_zscore"
        for t in THEMES
    ]

    # continuous features -> mean
    relative_period = (
        df
        .groupby(
            keys
        )[
            relative_cols
        ]
        .mean()
    )

    zscore_period = (
        df
        .groupby(
            keys
        )[
            zscore_cols
        ]
        .mean()
    )

    # binary shocks -> max
    binary_shock_period = (
        df
        .groupby(
            keys
        )[
            binary_shock_cols
        ]
        .max()
    )

    news_period_coverage = (
        relative_period
        .join(
            zscore_period
        )
        .join(
            binary_shock_period
        )
        .reset_index()
    )

    # article volume -> sum
    article_count_period = (
        df
        .groupby(
            keys
        )[
            "article_count"
        ]
        .sum()
        .reset_index()
    )

    news_period = (
        news_period_coverage
        .merge(
            article_count_period,
            on=keys,
            how="left",
        )
    )

    # --------------------------------------------------------
    # Merge AR + news
    # --------------------------------------------------------

    merged = ar_df.merge(
        news_period,
        on=[
            "ipc_geographic_unit_full",
            "ipc_period_start",
        ],
        how="inner",
    )

    print(
        f"   AR rows:   "
        f"{len(ar_df):,}"
    )

    print(
        f"   News rows: "
        f"{len(news_period):,}"
    )

    print(
        f"   Merged:    "
        f"{len(merged):,}"
    )

    merged = merged.rename(
        columns={
            "ipc_geographic_unit_full":
                "district_id"
        }
    )

    id_cols = [
        "district_id",
        "ipc_country",
        "ipc_district",
        "ipc_period_start",
    ]

    ar_feats = [
        "ipc_lag_1",
        "ipc_persistence_2yr",
        "spatial_lag",
        "ipc_period",
    ]

    news_cols = (
        relative_cols
        + zscore_cols
        + binary_shock_cols
        + [
            "article_count"
        ]
    )

    target_col = [
        "target_crisis_binary"
    ]

    final = merged[
        id_cols
        + ar_feats
        + news_cols
        + target_col
    ].copy()

    final = (
        final
        .dropna(
            subset=(
                ar_feats
                + target_col
            )
        )
        .reset_index(drop=True)
    )

    print(
        f"   Final dataset: "
        f"{len(final):,} rows × "
        f"{len(final.columns)} columns"
    )

    return final


# ============================================================
# MAIN
# ============================================================

def main():

    print(
        "=" * 70
    )

    print(
        "BUILD MULTI-WINDOW BINARY SHOCK DATASET"
    )

    print(
        "=" * 70
    )

    print(
        "\nLoading raw sources..."
    )

    df_s1 = pd.read_parquet(
        RAW_DIR
        / "stage1_features.parquet"
    )

    print(
        f"  stage1_features: "
        f"{len(df_s1):,} rows"
    )

    df_monthly = pd.read_parquet(
        RAW_DIR
        / "ml_dataset_monthly.parquet"
    )

    print(
        f"  ml_dataset_monthly: "
        f"{len(df_monthly):,} rows"
    )

    strict_districts = (
        build_district_filter(
            df_monthly
        )
    )

    ar_df = build_ar_features(
        df_s1,
        strict_districts,
    )

    monthly_feats = (
        build_monthly_gdelt_features(
            df_monthly,
            strict_districts,
        )
    )

    modelling_dir = (
        DATA_DIR
        / "modelling"
    )

    modelling_dir.mkdir(
        exist_ok=True
    )

    monthly_feats.to_parquet(
        modelling_dir
        / "monthly_gdelt_features.parquet",
        index=False,
    )

    final_df = build_final_dataset(
        ar_df,
        df_monthly,
        strict_districts,
    )

    output_path = (
        DATA_DIR
        / "dataset_binary_shock_multiwindow_rebuilt.parquet"
    )

    final_df.to_parquet(
        output_path,
        index=False,
    )

    print(
        f"\nSaved: {output_path}"
    )

    print(
        f"Rows: {len(final_df):,}"
    )

    print(
        f"Columns: "
        f"{len(final_df.columns)}"
    )

    print(
        "\n"
        + "=" * 70
    )


if __name__ == "__main__":
    main()