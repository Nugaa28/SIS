
import pandas as pd


def assess_feature_readiness(
    df,
    date_col=None,
    target_col=None,
    group_col=None,
    freq="D"
):
    """
    Assess time-series feature readiness.

    Supports:
    - Date column
    - DatetimeIndex
    - Single time series
    - Grouped time series
    """

    print("\n" + "=" * 55)
    print("        SIS FEATURE READINESS ASSESSMENT")
    print("=" * 55)

    results = {}

    # 1. Prepare data
    print("\n[1] REQUIRED COLUMN VALIDATION")

    data = df.copy()

    if date_col is None:
        if isinstance(data.index, pd.DatetimeIndex):
            data = data.reset_index()
            date_col = data.columns[0]
        else:
            print("Date column or DatetimeIndex unavailable.")
            results["ready"] = False
            return results

    required_columns = [date_col, target_col]

    if group_col:
        required_columns.append(group_col)

    missing_columns = [
        col for col in required_columns
        if col is None or col not in data.columns
    ]

    if missing_columns:
        print(f"Missing columns: {missing_columns}")
        results["ready"] = False
        return results

    print("Required columns are available.")

    # 2. Validate observations
    print("\n[2] VALID OBSERVATIONS")

    data[date_col] = pd.to_datetime(
        data[date_col],
        errors="coerce"
    )

    data[target_col] = pd.to_numeric(
        data[target_col],
        errors="coerce"
    )

    valid_mask = (
        data[date_col].notna()
        & data[target_col].notna()
    )

    if group_col:
        valid_mask &= data[group_col].notna()

    valid_data = data.loc[valid_mask].copy()

    valid_rows = len(valid_data)
    invalid_rows = len(data) - valid_rows

    print(f"Valid rows   : {valid_rows:,}")
    print(f"Invalid rows : {invalid_rows:,}")

    results["valid_rows"] = valid_rows
    results["invalid_rows"] = invalid_rows

    if valid_rows == 0:
        print("No valid observations available.")
        results["ready"] = False
        return results

    # 3. Temporal coverage
    print("\n[3] TEMPORAL COVERAGE")

    start_date = valid_data[date_col].min()
    end_date = valid_data[date_col].max()

    print(f"Start date: {start_date}")
    print(f"End date  : {end_date}")

    results["start_date"] = str(start_date)
    results["end_date"] = str(end_date)

    # 4. Target statistics
    print("\n[4] TARGET STATISTICS")

    print(valid_data[target_col].describe())

    results["target_mean"] = float(
        valid_data[target_col].mean()
    )

    results["target_std"] = float(
        valid_data[target_col].std()
    )

    # 5. Group analysis
    if group_col:
        print("\n[5] GROUP DISTRIBUTION")

        group_count = valid_data[group_col].nunique()

        print(f"Unique groups: {group_count:,}")

        results["unique_groups"] = int(group_count)

    # 6. Duplicate time observations
    print("\n[5] DUPLICATE TIME OBSERVATIONS")

    duplicate_subset = (
        [group_col, date_col]
        if group_col
        else [date_col]
    )

    duplicate_count = int(
        valid_data.duplicated(
            subset=duplicate_subset
        ).sum()
    )

    print(f"Duplicate observations: {duplicate_count:,}")

    results["duplicate_time_observations"] = duplicate_count

    # 7. Temporal continuity
    print("\n[6] TEMPORAL CONTINUITY")

    if group_col:
        missing_periods = 0

        for _, group_data in valid_data.groupby(group_col):
            observed_dates = pd.DatetimeIndex(
                group_data[date_col].dt.normalize().unique()
            ).sort_values()

            expected_dates = pd.date_range(
                start=observed_dates.min(),
                end=observed_dates.max(),
                freq=freq
            )

            missing_periods += len(
                expected_dates.difference(observed_dates)
            )

    else:
        observed_dates = pd.DatetimeIndex(
            valid_data[date_col].dt.normalize().unique()
        ).sort_values()

        expected_dates = pd.date_range(
            start=observed_dates.min(),
            end=observed_dates.max(),
            freq=freq
        )

        missing_periods = len(
            expected_dates.difference(observed_dates)
        )

    print(f"Missing time periods: {missing_periods:,}")

    results["missing_time_periods"] = int(missing_periods)

    # 8. Final assessment
    print("\n[7] FEATURE READINESS SUMMARY")

    ready = (
        valid_rows > 0
        and invalid_rows == 0
        and duplicate_count == 0
        and missing_periods == 0
    )

    print(f"Basic feature readiness: {ready}")

    print("\n" + "=" * 55)

    results["ready"] = bool(ready)
    results["frequency"] = freq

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
    """

    print("\n" + "=" * 55)
    print("          SIS TIME FEATURE ENGINEERING")
    print("=" * 55)

    data = df.copy()

    required = [date_col, target_col]

    if group_col:
        required.append(group_col)

    if any(col not in data.columns for col in required):
        raise ValueError(
            "One or more required columns are missing."
        )

    # 1. Prepare data
    data[date_col] = pd.to_datetime(
        data[date_col],
        errors="coerce"
    )

    data[target_col] = pd.to_numeric(
        data[target_col],
        errors="coerce"
    )

    data = data.dropna(
        subset=required
    ).copy()

    sort_columns = (
        [group_col, date_col]
        if group_col
        else [date_col]
    )

    data = data.sort_values(
        sort_columns
    ).reset_index(drop=True)

    # 2. Check duplicate observations
    duplicate_subset = (
        [group_col, date_col]
        if group_col
        else [date_col]
    )

    if data.duplicated(
        subset=duplicate_subset
    ).any():
        raise ValueError(
            "Duplicate time observations detected. "
            "Aggregate data before feature engineering."
        )

    # 3. Generate lag features
    print("\n[1] GENERATING LAG FEATURES")

    for lag in lags:

        if group_col:
            data[f"lag_{lag}"] = (
                data.groupby(group_col)[target_col]
                .shift(lag)
            )
        else:
            data[f"lag_{lag}"] = (
                data[target_col].shift(lag)
            )

        print(f"Created lag_{lag}")

    # 4. Generate rolling features
    print("\n[2] GENERATING ROLLING FEATURES")

    for window in rolling_windows:

        if group_col:
            grouped_target = data.groupby(
                group_col
            )[target_col]

            historical = grouped_target.shift(1)

            data[f"rolling_mean_{window}"] = (
                historical.groupby(data[group_col])
                .transform(
                    lambda x: x.rolling(
                        window,
                        min_periods=window
                    ).mean()
                )
            )

            data[f"rolling_std_{window}"] = (
                historical.groupby(data[group_col])
                .transform(
                    lambda x: x.rolling(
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

    # 5. Calendar features
    print("\n[3] GENERATING CALENDAR FEATURES")

    data["year"] = data[date_col].dt.year
    data["month"] = data[date_col].dt.month
    data["day"] = data[date_col].dt.day
    data["day_of_week"] = data[date_col].dt.dayofweek
    data["quarter"] = data[date_col].dt.quarter
    data["is_weekend"] = (
        data[date_col].dt.dayofweek >= 5
    ).astype(int)

    # 6. Feature summary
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
