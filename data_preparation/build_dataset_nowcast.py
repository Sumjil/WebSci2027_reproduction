"""
build_dataset_nowcast.py
========================

Constructs a nowcasting dataset for:

    News_t -> IPC_t

using exactly the same observations and feature definitions as the existing
forecasting experiment.

Sources
-------
DATA/raw/stage1_features.parquet
    Current IPC status: ipc_binary_crisis

DATA/dataset_binary_shock.parquet
    AR features
    News features
    Relative-coverage Binary Shock features

DATA/dataset_absolute_binary_shock.parquet
    Absolute-count Binary Shock features

Output
------
DATA/dataset_nowcast_shocks.parquet

The original forecasting target is retained as `target_forecast`.
The current IPC status becomes `target_crisis_binary`.
"""

from pathlib import Path
import pandas as pd


# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------

BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / "DATA"
RAW_DIR = DATA_DIR / "raw"

STAGE1_PATH = RAW_DIR / "stage1_features.parquet"
RELATIVE_PATH = DATA_DIR / "dataset_binary_shock.parquet"
ABSOLUTE_PATH = DATA_DIR / "dataset_absolute_binary_shock.parquet"

OUTPUT_PATH = DATA_DIR / "dataset_nowcast_shocks.parquet"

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

K = "2_5"


# ---------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------

def main():

    print("=" * 70)
    print("BUILD NOWCAST DATASET")
    print("News_t -> IPC_t")
    print("=" * 70)

    # -------------------------------------------------------------
    # 1. Load existing datasets
    # -------------------------------------------------------------

    stage1 = pd.read_parquet(STAGE1_PATH)
    relative = pd.read_parquet(RELATIVE_PATH)
    absolute = pd.read_parquet(ABSOLUTE_PATH)

    stage1["ipc_period_start"] = pd.to_datetime(
        stage1["ipc_period_start"]
    )

    relative["ipc_period_start"] = pd.to_datetime(
        relative["ipc_period_start"]
    )

    absolute["ipc_period_start"] = pd.to_datetime(
        absolute["ipc_period_start"]
    )

    print(f"\nStage1 rows:   {len(stage1):,}")
    print(f"Relative rows: {len(relative):,}")
    print(f"Absolute rows: {len(absolute):,}")

    # -------------------------------------------------------------
    # 2. Current IPC target
    # -------------------------------------------------------------

    current_ipc = stage1[
        [
            "ipc_geographic_unit_full",
            "ipc_period_start",
            "ipc_binary_crisis",
        ]
    ].copy()

    current_ipc = current_ipc.rename(
        columns={
            "ipc_geographic_unit_full": "district_id",
            "ipc_binary_crisis": "target_nowcast",
        }
    )

    # Ensure one IPC target per district-period
    duplicated = current_ipc.duplicated(
        ["district_id", "ipc_period_start"]
    ).sum()

    if duplicated > 0:
        raise ValueError(
            f"Current IPC table contains {duplicated} duplicated "
            "district-period observations."
        )

    # -------------------------------------------------------------
    # 3. Start from existing relative-shock dataset
    # -------------------------------------------------------------

    nowcast = relative.copy()

    # Preserve the original 8-month-ahead target
    nowcast = nowcast.rename(
        columns={
            "target_crisis_binary": "target_forecast"
        }
    )

    # Add current IPC status
    nowcast = nowcast.merge(
        current_ipc,
        on=["district_id", "ipc_period_start"],
        how="left",
        validate="one_to_one",
    )

    # -------------------------------------------------------------
    # 4. Add absolute-count Binary Shocks
    # -------------------------------------------------------------

    abs_shock_cols = [
        f"{theme}_abs_binary_shock_k{K}"
        for theme in THEMES
    ]

    absolute_for_merge = absolute[
        ["district_id", "ipc_period_start"]
        + abs_shock_cols
    ].copy()

    nowcast = nowcast.merge(
        absolute_for_merge,
        on=["district_id", "ipc_period_start"],
        how="left",
        validate="one_to_one",
    )

    # -------------------------------------------------------------
    # 5. Make current IPC the modelling target
    # -------------------------------------------------------------

    nowcast["target_crisis_binary"] = (
        nowcast["target_nowcast"].astype(float)
    )

    # -------------------------------------------------------------
    # 6. Validation
    # -------------------------------------------------------------

    relative_shock_cols = [
        f"{theme}_binary_shock_k{K}"
        for theme in THEMES
    ]

    missing_relative = [
        c for c in relative_shock_cols
        if c not in nowcast.columns
    ]

    missing_absolute = [
        c for c in abs_shock_cols
        if c not in nowcast.columns
    ]

    if missing_relative:
        raise ValueError(
            f"Missing relative shock features: {missing_relative}"
        )

    if missing_absolute:
        raise ValueError(
            f"Missing absolute shock features: {missing_absolute}"
        )

    if nowcast["target_crisis_binary"].isna().any():
        raise ValueError(
            "Missing current IPC target after merge."
        )

    assert (
        nowcast["target_crisis_binary"]
        == nowcast["target_nowcast"]
    ).all()

    # -------------------------------------------------------------
    # 7. Summary
    # -------------------------------------------------------------

    print("\nNowcast dataset:")
    print(f"Rows:      {len(nowcast):,}")
    print(
        f"Districts: {nowcast['district_id'].nunique():,}"
    )

    print(
        "Nowcast crisis prevalence: "
        f"{nowcast['target_crisis_binary'].mean():.2%}"
    )

    print(
        "Forecast crisis prevalence: "
        f"{nowcast['target_forecast'].mean():.2%}"
    )

    print("\nRelative shocks:")
    for col in relative_shock_cols:
        print(
            f"  {col:<45} "
            f"{nowcast[col].mean():.2%}"
        )

    print("\nAbsolute shocks:")
    for col in abs_shock_cols:
        print(
            f"  {col:<45} "
            f"{nowcast[col].mean():.2%}"
        )

    # -------------------------------------------------------------
    # 8. Save
    # -------------------------------------------------------------

    nowcast.to_parquet(
        OUTPUT_PATH,
        index=False,
    )

    print(
        f"\nSaved: {OUTPUT_PATH}"
    )

    print("=" * 70)


if __name__ == "__main__":
    main()