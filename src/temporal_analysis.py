
import pandas as pd


def analyze_temporal(
    df,
    date_col=None,
    quantity_col=None,
    revenue_col=None,
    freq="D"
):
    """
    Analyze temporal characteristics of business data.

    freq:
        D  = Daily
        W  = Weekly
        MS = Monthly
    """

    print("\n" + "=" * 55)
    print("           SIS TEMPORAL ANALYSIS")
    print("=" * 55)

    results = {}

    # 1. Validate date column
    if date_col is None or date_col not in df.columns:
        print("\nDate column not specified or not found.")
        return results

    # 2. Prepare datetime data
    analysis_df = df.copy()

    analysis_df[date_col] = pd.to_datetime(
        analysis_df[date_col],
        errors="coerce"
    )

    invalid_dates = analysis_df[date_col].isna().sum()

    analysis_df = analysis_df.dropna(
        subset=[date_col]
    ).copy()

    if analysis_df.empty:
        print("\nNo valid datetime observations found.")
        return results

    print("\n[1] DATE VALIDATION")
    print(f"Invalid dates: {invalid_dates:,}")
    print(f"Valid dates  : {len(analysis_df):,}")

    # 3. Date range
    print("\n[2] DATASET DATE RANGE")

    start_date = analysis_df[date_col].min()
    end_date = analysis_df[date_col].max()

    duration = (end_date - start_date).days

    print(f"Start date : {start_date}")
    print(f"End date   : {end_date}")
    print(f"Duration   : {duration:,} days")

    results["start_date"] = str(start_date)
    results["end_date"] = str(end_date)
    results["duration_days"] = int(duration)
    results["invalid_dates"] = int(invalid_dates)

    # 4. Determine analysis metric
    print("\n[3] TEMPORAL AGGREGATION")

    if quantity_col and quantity_col in analysis_df.columns:
        metric_col = quantity_col

        analysis_df[metric_col] = pd.to_numeric(
            analysis_df[metric_col],
            errors="coerce"
        )

        metric_name = "Quantity"

    elif revenue_col and revenue_col in analysis_df.columns:
        metric_col = revenue_col

        analysis_df[metric_col] = pd.to_numeric(
            analysis_df[metric_col],
            errors="coerce"
        )

        metric_name = "Revenue"

    else:
        metric_col = None
        metric_name = "Transaction Count"

    if metric_col:
        temporal_series = (
            analysis_df
            .set_index(date_col)[metric_col]
            .resample(freq)
            .sum()
        )
    else:
        temporal_series = (
            analysis_df
            .set_index(date_col)
            .resample(freq)
            .size()
        )

    print(f"Metric    : {metric_name}")
    print(f"Frequency : {freq}")
    print(f"Periods   : {len(temporal_series):,}")

    results["metric"] = metric_name
    results["frequency"] = freq
    results["total_periods"] = len(temporal_series)

    # 5. Missing time periods
    print("\n[4] MISSING TIME PERIODS")

    observed_dates = pd.Index(
        analysis_df[date_col].dt.normalize().unique()
    )

    expected_dates = pd.date_range(
        start=start_date.normalize(),
        end=end_date.normalize(),
        freq="D"
    )

    missing_dates = expected_dates.difference(
        observed_dates
    )

    print(f"Missing calendar days: {len(missing_dates):,}")
    print(
        "Note: A missing day does not necessarily mean "
        "missing data."
    )

    results["missing_calendar_days"] = len(missing_dates)

    # 6. Trend analysis
    print("\n[5] TEMPORAL TREND")

    if len(temporal_series) >= 2:

        first_value = temporal_series.iloc[0]
        last_value = temporal_series.iloc[-1]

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

        results["first_period_value"] = float(first_value)
        results["last_period_value"] = float(last_value)
        results["change_percentage"] = (
            float(change_pct)
            if change_pct is not None else None
        )

    # 7. Weekday pattern
    print("\n[6] WEEKDAY DISTRIBUTION")

    weekday_distribution = (
        analysis_df
        .groupby(analysis_df[date_col].dt.day_name())
        .size()
        .sort_values(ascending=False)
    )

    print(weekday_distribution)

    results["weekday_distribution"] = (
        weekday_distribution.to_dict()
    )

    # 8. Monthly pattern
    print("\n[7] MONTHLY DISTRIBUTION")

    monthly_distribution = (
        analysis_df
        .groupby(analysis_df[date_col].dt.month)
        .size()
        .sort_values(ascending=False)
    )

    print(monthly_distribution)

    results["monthly_distribution"] = (
        monthly_distribution.to_dict()
    )

    # 9. Final summary
    print("\n[8] TEMPORAL SUMMARY")

    print(f"Date range       : {start_date.date()} - {end_date.date()}")
    print(f"Duration         : {duration:,} days")
    print(f"Valid observations: {len(analysis_df):,}")
    print(f"Analysis metric  : {metric_name}")
    print(f"Frequency        : {freq}")

    print("\n" + "=" * 55)

    return results
