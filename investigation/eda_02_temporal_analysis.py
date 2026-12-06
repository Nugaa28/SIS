from pathlib import Path
import sys
import calendar

import pandas as pd
import matplotlib.pyplot as plt


# =====================================================
# 0. PROJECT ROOT CONFIGURATION
# =====================================================

BASE_DIR = Path(__file__).resolve().parent.parent

if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.temporal_analysis import analyze_temporal


# =====================================================
# 1. CONFIGURATION
# =====================================================

DATA_PATH = (
    BASE_DIR
    / "data"
    / "processed"
    / "daily_sales_v3.csv"
)

OUTPUT_DIR = (
    BASE_DIR
    / "reports"
    / "eda"
    / "temporal"
)

TABLE_DIR = OUTPUT_DIR / "tables"
FIGURE_DIR = OUTPUT_DIR / "figures"

for directory in [TABLE_DIR, FIGURE_DIR]:
    directory.mkdir(parents=True, exist_ok=True)


# =====================================================
# 2. LOAD DATA
# =====================================================

def load_data():

    print("\n[1] LOADING DAILY SALES DATA")
    print(f"Dataset path: {DATA_PATH}")

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    df = pd.read_csv(
        DATA_PATH,
        index_col=0,
        parse_dates=True
    )

    df.index = pd.to_datetime(
        df.index,
        errors="coerce"
    )

    df = df.loc[~df.index.isna()].copy()
    df.index.name = "date"
    df = df.sort_index()

    print(f"Daily observations: {len(df):,}")
    print(f"Total columns: {len(df.columns)}")

    return df


# =====================================================
# 3. VALIDATE AND PREPARE DATA
# =====================================================

def prepare_data(df):

    print("\n[2] VALIDATING TEMPORAL DATA")

    required_columns = [
        "gross_revenue",
        "gross_quantity",
        "line_count",
        "transaction_count",
        "unique_customers"
    ]

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    data = df.copy()

    numeric_columns = [
        "gross_revenue",
        "gross_quantity",
        "line_count",
        "transaction_count",
        "unique_customers"
    ]

    for col in numeric_columns:
        data[col] = pd.to_numeric(
            data[col],
            errors="coerce"
        )

    duplicate_dates = int(
        data.index.duplicated().sum()
    )

    if duplicate_dates > 0:
        raise ValueError(
            f"Duplicate dates found: {duplicate_dates}. "
            "Resolve duplicate daily records before EDA."
        )

    expected_dates = pd.date_range(
        start=data.index.min(),
        end=data.index.max(),
        freq="D"
    )

    missing_dates = expected_dates.difference(data.index)

    zero_transaction_days = int(
        (data["line_count"].fillna(0) == 0).sum()
    )

    print(f"Start date: {data.index.min().date()}")
    print(f"End date: {data.index.max().date()}")
    print(f"Daily observations: {len(data):,}")
    print(f"Missing calendar dates: {len(missing_dates):,}")
    print(f"Zero-transaction days: {zero_transaction_days:,}")
    print(f"Duplicate dates: {duplicate_dates:,}")

    return data


# =====================================================
# 4. REUSABLE TEMPORAL ANALYSIS
# =====================================================

def run_temporal_module(data):

    print("\n[3] RUNNING SIS TEMPORAL ANALYSIS MODULE")

    # The module prioritizes quantity when both metrics
    # are supplied. Set quantity_col=None to analyze revenue.

    results = analyze_temporal(
        data,
        date_col="date",
        quantity_col=None,
        revenue_col="gross_revenue",
        freq="D"
    )

    return results


# =====================================================
# 5. BUILD TEMPORAL SERIES
# =====================================================

def build_temporal_series(data):

    print(
        "\n[4] BUILDING DAILY, WEEKLY, "
        "AND MONTHLY SERIES"
    )

    daily_revenue = (
        data["gross_revenue"]
        .fillna(0)
        .asfreq("D", fill_value=0)
    )

    weekly_revenue = daily_revenue.resample("W").sum()
    monthly_revenue = daily_revenue.resample("MS").sum()

    daily_quantity = (
        data["gross_quantity"]
        .fillna(0)
        .asfreq("D", fill_value=0)
    )

    weekly_quantity = daily_quantity.resample("W").sum()
    monthly_quantity = daily_quantity.resample("MS").sum()

    series = {
        "daily_revenue": daily_revenue,
        "weekly_revenue": weekly_revenue,
        "monthly_revenue": monthly_revenue,
        "daily_quantity": daily_quantity,
        "weekly_quantity": weekly_quantity,
        "monthly_quantity": monthly_quantity
    }

    for name, values in series.items():

        output = values.rename(name).to_frame()
        output.index.name = "date"

        output.to_csv(
            TABLE_DIR / f"{name}.csv"
        )

    print(f"Daily periods: {len(daily_revenue):,}")
    print(f"Weekly periods: {len(weekly_revenue):,}")
    print(f"Monthly periods: {len(monthly_revenue):,}")

    return series


# =====================================================
# 6. WEEKDAY ANALYSIS
# =====================================================

def analyze_weekdays(data):

    print("\n[5] DAY-OF-WEEK ANALYSIS")

    weekday_order = [
        "Monday",
        "Tuesday",
        "Wednesday",
        "Thursday",
        "Friday",
        "Saturday",
        "Sunday"
    ]

    weekday_data = data.copy()

    weekday_data["weekday"] = (
        weekday_data.index.day_name()
    )

    # A day is active when at least one transaction line
    # is recorded in the daily aggregation.
    weekday_data["is_active"] = (
        weekday_data["line_count"].fillna(0) > 0
    )

    weekday_summary = (
        weekday_data
        .groupby("weekday")
        .agg(
            gross_revenue=("gross_revenue", "sum"),
            gross_quantity=("gross_quantity", "sum"),
            transaction_count=("transaction_count", "sum"),
            line_count=("line_count", "sum"),
            average_revenue_per_observed_day=(
                "gross_revenue", "mean"
            ),
            observed_days=("gross_revenue", "size"),
            active_days=("is_active", "sum"),
            zero_transaction_days=(
                "is_active",
                lambda values: (~values).sum()
            )
        )
        .reindex(weekday_order)
        .fillna(0)
    )

    weekday_summary["average_revenue_per_active_day"] = (
        weekday_summary["gross_revenue"]
        / weekday_summary["active_days"].replace(0, float("nan"))
    )

    weekday_summary["average_transactions_per_active_day"] = (
        weekday_summary["transaction_count"]
        / weekday_summary["active_days"].replace(0, float("nan"))
    )

    print(weekday_summary.to_string())

    weekday_summary.to_csv(
        TABLE_DIR / "weekday_sales_summary.csv"
    )

    return weekday_summary


# =====================================================
# 7. PERIOD SUMMARY AND PEAK ANALYSIS
# =====================================================

def analyze_periods(series, data):

    print("\n[6] PERIOD SUMMARY AND PEAK ANALYSIS")

    rows = []

    for metric_name in [
        "daily_revenue",
        "weekly_revenue",
        "monthly_revenue"
    ]:

        values = series[metric_name].dropna()

        if values.empty:
            continue

        peak_date = values.idxmax()
        low_date = values.idxmin()

        row = {
            "period_type": metric_name.replace(
                "_revenue", ""
            ),
            "period_count": len(values),
            "total_revenue": values.sum(),
            "mean_revenue": values.mean(),
            "median_revenue": values.median(),
            "std_revenue": values.std(),
            "minimum_revenue": values.min(),
            "minimum_period": str(low_date.date()),
            "maximum_revenue": values.max(),
            "maximum_period": str(peak_date.date())
        }

        rows.append(row)

        print(f"\n{row['period_type'].upper()}")
        print(f"Periods: {row['period_count']:,}")
        print(f"Total revenue: {row['total_revenue']:,.2f}")
        print(f"Mean revenue: {row['mean_revenue']:,.2f}")
        print(f"Median revenue: {row['median_revenue']:,.2f}")
        print(
            f"Peak: {row['maximum_period']} "
            f"({row['maximum_revenue']:,.2f})"
        )
        print(
            f"Lowest: {row['minimum_period']} "
            f"({row['minimum_revenue']:,.2f})"
        )

    summary = pd.DataFrame(rows)

    summary.to_csv(
        TABLE_DIR / "period_summary.csv",
        index=False
    )

    # Monthly coverage audit: explicitly identify partial months.
    monthly_coverage = data.resample("MS").agg(
        observed_days=("gross_revenue", "size"),
        active_days=(
            "line_count",
            lambda values: (values.fillna(0) > 0).sum()
        ),
        gross_revenue=("gross_revenue", "sum")
    )

    monthly_coverage["calendar_days_in_month"] = [
        calendar.monthrange(index.year, index.month)[1]
        for index in monthly_coverage.index
    ]

    monthly_coverage["coverage_ratio"] = (
        monthly_coverage["observed_days"]
        / monthly_coverage["calendar_days_in_month"]
    )

    monthly_coverage["is_partial_month"] = (
        monthly_coverage["observed_days"]
        < monthly_coverage["calendar_days_in_month"]
    )

    monthly_coverage.index.name = "month"

    print("\n[7] MONTHLY DATA COVERAGE")
    print(monthly_coverage.to_string())

    monthly_coverage.to_csv(
        TABLE_DIR / "monthly_coverage.csv"
    )

    return summary, monthly_coverage


# =====================================================
# 8. VISUALIZATION
# =====================================================

def create_visualizations(series, weekday_summary):

    print("\n[8] CREATING TEMPORAL VISUALIZATIONS")

    # DAILY REVENUE
    plt.figure(figsize=(13, 5))

    plt.plot(
        series["daily_revenue"].index,
        series["daily_revenue"].values
    )

    plt.title("Daily Gross Revenue")
    plt.xlabel("Date")
    plt.ylabel("Gross Revenue")
    plt.xticks(rotation=30)
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "daily_revenue_trend.png",
        dpi=300
    )

    plt.close()

    # WEEKLY REVENUE
    plt.figure(figsize=(13, 5))

    plt.plot(
        series["weekly_revenue"].index,
        series["weekly_revenue"].values,
        marker="o",
        markersize=3
    )

    plt.title("Weekly Gross Revenue")
    plt.xlabel("Week Ending (Sunday)")
    plt.ylabel("Gross Revenue")
    plt.xticks(rotation=30)
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "weekly_revenue_trend.png",
        dpi=300
    )

    plt.close()

    # MONTHLY REVENUE
    plt.figure(figsize=(11, 5))

    plt.bar(
        series["monthly_revenue"].index.strftime("%Y-%m"),
        series["monthly_revenue"].values
    )

    plt.title("Monthly Gross Revenue (Partial Months Included)")
    plt.xlabel("Month")
    plt.ylabel("Gross Revenue")
    plt.xticks(rotation=45)
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "monthly_revenue_trend.png",
        dpi=300
    )

    plt.close()

    # WEEKDAY TOTAL REVENUE
    plt.figure(figsize=(10, 5))

    plt.bar(
        weekday_summary.index,
        weekday_summary["gross_revenue"].values
    )

    plt.title("Total Gross Revenue by Day of Week")
    plt.xlabel("Day of Week")
    plt.ylabel("Gross Revenue")
    plt.xticks(rotation=30)
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "weekday_revenue_distribution.png",
        dpi=300
    )

    plt.close()

    # WEEKDAY AVERAGE REVENUE PER ACTIVE DAY
    plt.figure(figsize=(10, 5))

    plt.bar(
        weekday_summary.index,
        weekday_summary["average_revenue_per_active_day"].values
    )

    plt.title("Average Gross Revenue per Active Day")
    plt.xlabel("Day of Week")
    plt.ylabel("Average Gross Revenue per Active Day")
    plt.xticks(rotation=30)
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "weekday_average_revenue_per_active_day.png",
        dpi=300
    )

    plt.close()

    # WEEKDAY ACTIVITY COUNTS
    plt.figure(figsize=(10, 5))

    plt.bar(
        weekday_summary.index,
        weekday_summary["active_days"].values,
        label="Active days"
    )

    plt.bar(
        weekday_summary.index,
        weekday_summary["zero_transaction_days"].values,
        bottom=weekday_summary["active_days"].values,
        label="Zero-transaction days"
    )

    plt.title("Observed Days by Weekday and Activity")
    plt.xlabel("Day of Week")
    plt.ylabel("Number of Observed Days")
    plt.xticks(rotation=30)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "weekday_activity_days.png",
        dpi=300
    )

    plt.close()

    print("Temporal visualizations saved.")


# =====================================================
# 9. MAIN EXECUTION
# =====================================================

def main():

    print("=" * 65)
    print("       SIS EDA-02: TEMPORAL SALES ANALYSIS")
    print("=" * 65)

    df = load_data()
    data = prepare_data(df)

    temporal_results = run_temporal_module(data)

    series = build_temporal_series(data)

    weekday_summary = analyze_weekdays(data)

    period_summary, monthly_coverage = analyze_periods(
        series,
        data
    )

    create_visualizations(
        series,
        weekday_summary
    )

    print("\n" + "=" * 65)
    print("EDA-02 COMPLETED")
    print("=" * 65)

    print(
        f"Temporal module date range: "
        f"{temporal_results.get('start_date')} "
        f"to {temporal_results.get('end_date')}"
    )

    print(f"Period summary rows: {len(period_summary)}")
    print(f"Monthly coverage rows: {len(monthly_coverage)}")

    print(
        "\nNote: Partial months are identified in "
        "monthly_coverage.csv."
    )


# =====================================================
# 10. SCRIPT ENTRY POINT
# =====================================================

if __name__ == "__main__":
    main()
