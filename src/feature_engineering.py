
import pandas as pd


def assess_feature_readiness(
    df,
    date_col=None,
    target_col=None,
    group_col=None
):
    """
    Evaluate whether a dataset supports time-series
    feature engineering.
    """

    print("\n" + "=" * 55)
    print("        SIS FEATURE READINESS ASSESSMENT")
    print("=" * 55)

    results = {}

    # 1. Validate required columns
    print("\n[1] REQUIRED COLUMN VALIDATION")

    required_columns = [date_col, target_col]

    if group_col:
        required_columns.append(group_col)

    missing_columns = [
        col for col in required_columns
        if col is None or col not in df.columns
    ]

    if missing_columns:
        print(f"Missing or invalid columns: {missing_columns}")
        results["ready"] = False
        return results

    print("Required columns are available.")

    # 2. Validate date and target
    dates = pd.to_datetime(
        df[date_col],
        errors="coerce"
    )

    target = pd.to_numeric(
        df[target_col],
        errors="coerce"
    )

    valid_mask = dates.notna() & target.notna()

    valid_rows = int(valid_mask.sum())
    invalid_rows = len(df) - valid_rows

    print("\n[2] VALID OBSERVATIONS")
    print(f"Valid rows   : {valid_rows:,}")
    print(f"Invalid rows : {invalid_rows:,}")

    # 3. Temporal coverage
    print("\n[3] TEMPORAL COVERAGE")

    if valid_rows:
        start_date = dates[valid_mask].min()
        end_date = dates[valid_mask].max()

        print(f"Start date: {start_date}")
        print(f"End date  : {end_date}")

        results["start_date"] = str(start_date)
        results["end_date"] = str(end_date)

    # 4. Target statistics
    print("\n[4] TARGET STATISTICS")

    print(target.describe())

    results["target_mean"] = float(target.mean())
    results["target_std"] = float(target.std())

    # 5. Group analysis
    if group_col:
        print("\n[5] GROUP DISTRIBUTION")

        group_count = df[group_col].nunique()

        print(f"Unique groups: {group_count:,}")

        results["unique_groups"] = int(group_count)

    # 6. Duplicate time observations
    print("\n[6] DUPLICATE TIME OBSERVATIONS")

    if group_col:
        duplicate_count = df.duplicated(
            subset=[group_col, date_col]
        ).sum()
    else:
        duplicate_count = df.duplicated(
            subset=[date_col]
        ).sum()

    print(f"Duplicate observations: {duplicate_count:,}")

    results["duplicate_time_observations"] = int(
        duplicate_count
    )

    # 7. Final assessment
    print("\n[7] FEATURE READINESS SUMMARY")

    ready = (
        valid_rows > 0
        and duplicate_count == 0
    )

    print(f"Basic feature readiness: {ready}")

    print("\n" + "=" * 55)

    results["ready"] = bool(ready)
    results["valid_rows"] = valid_rows
    results["invalid_rows"] = invalid_rows

    return results


def build_time_features(
    df,
    date_col,
    target_col,
    group_col=None,
    lags=(1, 7, 14, 28),
    rolling_windows=(7, 14, 28)
):
    """
    Generate lag, rolling and calendar features.

    Input must already be aggregated to a regular
    time frequency for each time series.

    Lag and rolling features use historical values only.
    """

    print("\n" + "=" * 55)
    print("          SIS TIME FEATURE ENGINEERING")
    print("=" * 55)

    data = df.copy()

    # 1. Validate columns
    required = [date_col, target_col]

    if group_col:
        required.append(group_col)

    if any(col not in data.columns for col in required):
        raise ValueError("One or more required columns are missing.")

    # 2. Prepare data
    data[date_col] = pd.to_datetime(
        data[date_col],
        errors="coerce"
    )

    data[target_col] = pd.to_numeric(
        data[target_col],
        errors="coerce"
    )

    data = data.dropna(
        subset=[date_col, target_col]
    ).copy()

    sort_columns = (
        [group_col, date_col]
        if group_col else [date_col]
    )

    data = data.sort_values(sort_columns).reset_index(drop=True)

    # Check uniqueness
    duplicate_subset = (
        [group_col, date_col]
        if group_col else [date_col]
    )

    if data.duplicated(subset=duplicate_subset).any():
        raise ValueError(
            "Duplicate time observations detected. "
            "Aggregate the data before feature engineering."
        )

    # 3. Grouped or single time series
    if group_col:
        grouped = data.groupby(
            group_col,
            sort=False
        )[target_col]
    else:
        grouped = None

    # 4. Lag features
    print("\n[1] GENERATING LAG FEATURES")

    for lag in lags:
        if group_col:
            data[f"lag_{lag}"] = grouped.shift(lag)
        else:
            data[f"lag_{lag}"] = data[target_col].shift(lag)

        print(f"Created lag_{lag}")

    # 5. Rolling features
    print("\n[2] GENERATING ROLLING FEATURES")

    for window in rolling_windows:

        if group_col:
            data[f"rolling_mean_{window}"] = (
                data.groupby(group_col)[target_col]
                .transform(
                    lambda x: x.shift(1).rolling(
                        window,
                        min_periods=window
                    ).mean()
                )
            )

            data[f"rolling_std_{window}"] = (
                data.groupby(group_col)[target_col]
                .transform(
                    lambda x: x.shift(1).rolling(
                        window,
                        min_periods=window
                    ).std()
                )
            )

        else:
            historical = data[target_col].shift(1)

            data[f"rolling_mean_{window}"] = (
                historical.rolling(
                    window,
                    min_periods=window
                ).mean()
            )

            data[f"rolling_std_{window}"] = (
                historical.rolling(
                    window,
                    min_periods=window
                ).std()
            )

        print(f"Created rolling window: {window}")

    # 6. Calendar features
    print("\n[3] GENERATING CALENDAR FEATURES")

    data["year"] = data[date_col].dt.year
    data["month"] = data[date_col].dt.month
    data["day"] = data[date_col].dt.day
    data["day_of_week"] = data[date_col].dt.dayofweek
    data["quarter"] = data[date_col].dt.quarter
    data["is_weekend"] = (
        data[date_col].dt.dayofweek >= 5
    ).astype(int)

    # 7. Final output
    feature_columns = [
        col for col in data.columns
        if col.startswith("lag_")
        or col.startswith("rolling_")
        or col in [
            "year",
            "month",
            "day",
            "day_of_week",
            "quarter",
            "is_weekend"
        ]
    ]

    print("\n[4] FEATURE SUMMARY")
    print(f"Total observations : {len(data):,}")
    print(f"Generated features : {len(feature_columns):,}")

    print("\nGenerated feature columns:")
    print(feature_columns)

    print("\n" + "=" * 55)

    return data
