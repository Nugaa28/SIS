
import pandas as pd


def analyze_temporal(
    df,
    date_col="date",
    quantity_col="gross_quantity",
    revenue_col="gross_revenue",
    freq="D"
):
    """
    Analyze temporal characteristics of aggregated business data.

    Expected input:
        Daily aggregated DataFrame.
        Date can be stored in the index or a column.

    freq:
        D  = Daily
        W  = Weekly
        MS = Monthly
    """

    print("\n" + "=" * 55)
    print("           SIS TEMPORAL ANALYSIS")
    print("=" * 55)

    results = {}

    if not isinstance(df, pd.DataFrame) or df.empty:
        print("\nNo valid daily data available.")
        return results

    # 1. Prepare date index
    analysis_df = df.copy()

    if date_col in analysis_df.columns:
        dates = pd.to_datetime(
            analysis_df[date_col],
            errors="coerce"
        )
    else:
        dates = pd.to_datetime(
            analysis_df.index,
            errors="coerce"
        )

    invalid_dates = int(dates.isna().sum())

    analysis_df = analysis_df.loc[~dates.isna()].copy()
    analysis_df.index = pd.DatetimeIndex(
        dates[~dates.isna()]
    )

    analysis_df.index.name = "date"
    analysis_df = analysis_df.sort_index()

    # Normalize timestamps to calendar dates
    analysis_df.index = analysis_df.index.normalize()

    if analysis_df.empty:
        print("\nNo valid datetime observations found.")
        return results

    # Avoid silently combining duplicate daily records
    duplicate_dates = int(analysis_df.index.duplicated().sum())

    if duplicate_dates > 0:
        print(
            f"Duplicate dates detected: {duplicate_dates:,}. "
            "Aggregating duplicate dates."
        )

        analysis_df = analysis_df.groupby(
            level=0
        ).sum(numeric_only=True)

    print("\n[1] DATE VALIDATION")
    print(f"Invalid dates       : {invalid_dates:,}")
    print(f"Valid daily records : {len(analysis_df):,}")
    print(f"Duplicate dates     : {duplicate_dates:,}")

    # 2. Date range
    print("\n[2] DATASET DATE RANGE")

    start_date = analysis_df.index.min()
    end_date = analysis_df.index.max()
    duration = (end_date - start_date).days

    print(f"Start date : {start_date.date()}")
    print(f"End date   : {end_date.date()}")
    print(f"Duration   : {duration:,} days")

    results["start_date"] = str(start_date.date())
    results["end_date"] = str(end_date.date())
    results["duration_days"] = int(duration)
    results["invalid_dates"] = invalid_dates
    results["duplicate_dates"] = duplicate_dates

    # 3. Select primary metric
    print("\n[3] TEMPORAL AGGREGATION")

    if quantity_col and quantity_col in analysis_df.columns:
        metric_col = quantity_col
        metric_name = quantity_col

    elif revenue_col and revenue_col in analysis_df.columns:
        metric_col = revenue_col
        metric_name = revenue_col

    else:
        metric_col = None
        metric_name = "Daily observation count"

    if metric_col:
        analysis_df[metric_col] = pd.to_numeric(
            analysis_df[metric_col],
            errors="coerce"
        ).fillna(0)

        temporal_series = (
            analysis_df[metric_col]
            .resample(freq)
            .sum()
        )
    else:
        temporal_series = (
            analysis_df
            .resample(freq)
            .size()
        )

    print(f"Metric    : {metric_name}")
    print(f"Frequency : {freq}")
    print(f"Periods   : {len(temporal_series):,}")

    results["metric"] = metric_name
    results["frequency"] = freq
    results["total_periods"] = int(len(temporal_series))

    # 4. Calendar coverage
    print("\n[4] CALENDAR COVERAGE")

    expected_dates = pd.date_range(
        start=start_date,
        end=end_date,
        freq="D"
    )

    missing_dates = expected_dates.difference(
        analysis_df.index
    )

    print(f"Missing calendar dates: {len(missing_dates):,}")

    results["missing_calendar_dates"] = int(
        len(missing_dates)
    )

    # Distinguish zero-transaction days from missing dates
    if "line_count" in analysis_df.columns:
        zero_transaction_days = int(
            (analysis_df["line_count"] == 0).sum()
        )

        print(
            "Days with zero recorded lines: "
            f"{zero_transaction_days:,}"
        )

        results["zero_transaction_days"] = (
            zero_transaction_days
        )

    print(
        "Note: Zero recorded transactions do not automatically "
        "mean zero customer demand or store closure."
    )

    # 5. Metric statistics
    print("\n[5] TEMPORAL METRIC SUMMARY")

    if len(temporal_series) > 0:
        print(f"Total : {temporal_series.sum():,.2f}")
        print(f"Mean  : {temporal_series.mean():,.2f}")
        print(f"Median: {temporal_series.median():,.2f}")
        print(f"Max   : {temporal_series.max():,.2f}")
        print(f"Min   : {temporal_series.min():,.2f}")

        results["total_metric"] = float(
            temporal_series.sum()
        )
        results["mean_per_period"] = float(
            temporal_series.mean()
        )
        results["median_per_period"] = float(
            temporal_series.median()
        )
        results["maximum_period_value"] = float(
            temporal_series.max()
        )
        results["minimum_period_value"] = float(
            temporal_series.min()
        )

    # 6. First and last period comparison
    print("\n[6] TEMPORAL TREND")

    if len(temporal_series) >= 2:
        first_value = float(temporal_series.iloc[0])
        last_value = float(temporal_series.iloc[-1])

        if first_value != 0:
            change_pct = (
                (last_value - first_value)
                / abs(first_value)
            ) * 100
        else:
            change_pct = None

        print(f"First period value: {first_value:,.2f}")
        print(f"Last period value : {last_value:,.2f}")

        if change_pct is not None:
            print(f"Change             : {change_pct:.2f}%")
        else:
            print("Change             : Cannot calculate.")

        results["first_period_value"] = first_value
        results["last_period_value"] = last_value
        results["change_percentage"] = (
            float(change_pct)
            if change_pct is not None else None
        )

    # 7. Weekday distribution
    print("\n[7] WEEKDAY DISTRIBUTION")

    if metric_col:
        weekday_distribution = (
            analysis_df
            .groupby(analysis_df.index.day_name())[metric_col]
            .sum()
            .sort_values(ascending=False)
        )
    else:
        weekday_distribution = (
            analysis_df.groupby(
                analysis_df.index.day_name()
            ).size().sort_values(ascending=False)
        )

    print(weekday_distribution)

    results["weekday_distribution"] = {
        str(key): float(value)
        for key, value in weekday_distribution.items()
    }

    # 8. Monthly distribution
    print("\n[8] MONTHLY DISTRIBUTION")

    if metric_col:
        monthly_distribution = (
            analysis_df
            .groupby(analysis_df.index.to_period("M"))[
                metric_col
            ]
            .sum()
        )
    else:
        monthly_distribution = (
            analysis_df.groupby(
                analysis_df.index.to_period("M")
            ).size()
        )

    print(monthly_distribution)

    results["monthly_distribution"] = {
        str(key): float(value)
        for key, value in monthly_distribution.items()
    }

    print("\n" + "=" * 55)

    return results
