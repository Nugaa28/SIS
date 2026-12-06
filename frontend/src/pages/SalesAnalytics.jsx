import { useEffect, useState } from "react";

import {
  ResponsiveContainer,
  AreaChart,
  Area,
  BarChart,
  Bar,
  CartesianGrid,
  XAxis,
  YAxis,
  Tooltip,
} from "recharts";

import {
  getAnalyticsOverview,
  getDailyRevenue,
  getMonthlyRevenue,
  getWeekdaySales,
  getRevenueDistribution,
} from "../services/analyticsService";

import Header from "../components/layout/Header";


const formatNumber = (value) =>
  new Intl.NumberFormat("en-US").format(value ?? 0);

const formatRevenue = (value) =>
  new Intl.NumberFormat("en-US", {
    maximumFractionDigits: 0,
  }).format(value ?? 0);


function StatCard({ title, value, description, format = "number" }) {
  const displayValue =
    format === "currency"
      ? new Intl.NumberFormat("en-GB", {
          style: "currency",
          currency: "GBP",
          maximumFractionDigits: 0,
        }).format(value ?? 0)
      : formatNumber(value);

  return (
    <div className="bg-white border border-slate-200 rounded-2xl p-5">
      <p className="text-sm text-slate-500">{title}</p>
      <h3 className="text-2xl font-bold text-slate-800 mt-2">
        {displayValue}
      </h3>
      <p className="text-xs text-slate-400 mt-2">{description}</p>
    </div>
  );
}

function ChartCard({ title, subtitle, children }) {
  return (
    <div className="bg-white border border-slate-200 rounded-2xl p-5">
      <div className="mb-5">
        <h2 className="font-semibold text-slate-800">{title}</h2>
        <p className="text-sm text-slate-500 mt-1">{subtitle}</p>
      </div>

      {children}
    </div>
  );
}


export default function SalesAnalytics() {
  const [overview, setOverview] = useState(null);
  const [dailyRevenue, setDailyRevenue] = useState([]);
  const [monthlyRevenue, setMonthlyRevenue] = useState([]);
  const [weekdaySales, setWeekdaySales] = useState([]);
  const [revenueDistribution, setRevenueDistribution] = useState([]);

  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  useEffect(() => {
    let isMounted = true;

    async function loadAnalytics() {
      try {
        setLoading(true);
        setError(null);

        const [
          overviewData,
          dailyData,
          monthlyData,
          weekdayData,
          distributionData,
        ] = await Promise.all([
          getAnalyticsOverview(),
          getDailyRevenue(),
          getMonthlyRevenue(),
          getWeekdaySales(),
          getRevenueDistribution(),
        ]);

        if (!isMounted) return;

        setOverview(overviewData);
        setDailyRevenue(dailyData.data ?? []);
        setMonthlyRevenue(monthlyData.data ?? []);
        setWeekdaySales(weekdayData.data ?? []);
        setRevenueDistribution(distributionData.data ?? []);
      } catch (err) {
        if (!isMounted) return;

        console.error("Analytics API Error:", err);

        setError(
          err.response?.data?.detail ||
          "Failed to load analytics data. Please check the backend connection."
        );
      } finally {
        if (isMounted) {
          setLoading(false);
        }
      }
    }

    loadAnalytics();

    return () => {
      isMounted = false;
    };
  }, []);


  const dailyChartData = dailyRevenue.map((item) => ({
    ...item,
    date: item.date,
    revenue: Number(item.daily_revenue),
  }));

  const monthlyChartData = monthlyRevenue.map((item) => ({
    ...item,
    month: item.date.slice(0, 7),
    revenue: Number(item.monthly_revenue),
  }));

  const weekdayChartData = weekdaySales.map((item) => ({
    ...item,
    revenue: Number(item.gross_revenue),
    transactions: Number(item.transaction_count),
  }));

  const distributionStats = revenueDistribution.filter(
    (item) => ["mean", "50%", "std", "max"].includes(item.metric)
  );

  // DATA-DRIVEN ANALYTICAL INSIGHTS
  const activeWeekdays = weekdaySales.filter(
    (item) => Number(item.active_days) > 0
  );

  const bestRevenueWeekday = [...activeWeekdays].sort(
    (a, b) =>
      Number(b.average_revenue_per_active_day) -
      Number(a.average_revenue_per_active_day)
  )[0];

  const saturdayData = weekdaySales.find(
    (item) => item.weekday === "Saturday"
  );

  const meanRevenue = Number(
    revenueDistribution.find((item) => item.metric === "mean")?.value ?? 0
  );

  const medianRevenue = Number(
    revenueDistribution.find((item) => item.metric === "50%")?.value ?? 0
  );

  const maxRevenue = Number(
    revenueDistribution.find((item) => item.metric === "max")?.value ?? 0
  );

  const revenueSkewness = Number(
    revenueDistribution.find((item) => item.metric === "skewness")?.value ?? 0
  );

  const formatCurrency = (value) =>
    new Intl.NumberFormat("en-GB", {
      style: "currency",
      currency: "GBP",
      maximumFractionDigits: 0,
    }).format(Number(value) || 0);


  if (loading) {
    return (
      <main className="flex-1 min-w-0 p-5 md:p-8">
        <Header
          title="Sales Analytics"
          subtitle="Analyze historical sales performance"
        />

        <div className="bg-white border border-slate-200 rounded-2xl p-10 text-center">
          <p className="text-slate-500">
            Loading analytics data...
          </p>
        </div>
      </main>
    );
  }


  if (error) {
    return (
      <main className="flex-1 min-w-0 p-5 md:p-8">
        <Header
          title="Sales Analytics"
          subtitle="Analyze historical sales performance"
        />

        <div className="bg-red-50 border border-red-200 rounded-2xl p-6">
          <h2 className="font-semibold text-red-700">
            Unable to load analytics
          </h2>

          <p className="text-sm text-red-600 mt-2">
            {error}
          </p>
        </div>
      </main>
    );
  }


  return (
    <main className="flex-1 min-w-0 p-5 md:p-8">
      <Header
        title="Sales Analytics"
        subtitle="Analyze historical sales performance"
      />


      <div className="flex flex-wrap items-center gap-3 mb-6">
        <span className="inline-flex items-center rounded-full bg-cyan-50 px-3 py-1.5 text-xs font-medium text-cyan-700">
          Analysis Period: 1 Dec 2009 to 9 Dec 2010
        </span>
        <span className="inline-flex items-center rounded-full bg-slate-100 px-3 py-1.5 text-xs font-medium text-slate-600">
          Currency: GBP (Pound Sterling)
        </span>
        <span className="text-xs text-slate-400">
          Based on historical Online Retail transaction data
        </span>
      </div>

      {/* KPI OVERVIEW */}
      <section className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-5 gap-4 mb-6">
        <StatCard
          title="Temporal Gross Revenue"
          value={overview?.temporal_gross_revenue}
          description="Gross revenue across temporal sales records"
          format="currency"
        />
        <StatCard
          title="Eligible Product Revenue"
          value={overview?.eligible_product_gross_revenue}
          description="Revenue from eligible product sales"
          format="currency"
        />
        <StatCard
          title="Total Invoices"
          value={overview?.unique_invoices}
          description="Distinct invoice count"
        />
        <StatCard
          title="Total Customers"
          value={overview?.unique_customers}
          description="Distinct customer count"
        />
        <StatCard
          title="Total Products"
          value={overview?.unique_products}
          description="Distinct product count"
        />
      </section>

      {/* FINANCIAL SUMMARY */}
      <section className="bg-white border border-slate-200 rounded-2xl p-5 mb-6">
        <div className="mb-5">
          <h2 className="font-semibold text-slate-800">
            Financial Summary
          </h2>
          <p className="text-sm text-slate-500 mt-1">
            Revenue reconciliation and financial adjustments
          </p>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-3 gap-4">
          {[
            {
              label: "Temporal Net Revenue",
              value: overview?.temporal_net_revenue,
            },
            {
              label: "Net Revenue After Bad Debt",
              value: overview?.temporal_net_revenue_after_bad_debt,
            },
            {
              label: "Eligible Product Net Revenue",
              value: overview?.eligible_product_net_revenue,
            },
            {
              label: "Cancellation Value",
              value: overview?.total_cancellation_value,
            },
            {
              label: "Bad Debt Adjustment",
              value: overview?.total_bad_debt_adjustment,
            },
          ].map((item) => (
            <div
              key={item.label}
              className="bg-slate-50 border border-slate-100 rounded-xl p-5 min-h-28 flex flex-col justify-between"
            >
              <p className="text-xs text-slate-500">{item.label}</p>
              <h3 className="text-lg font-bold text-slate-800 mt-2">
                {new Intl.NumberFormat("en-GB", {
                  style: "currency",
                  currency: "GBP",
                  maximumFractionDigits: 0,
                }).format(item.value ?? 0)}
              </h3>
            </div>
          ))}
        </div>
      </section>

      {/* ANALYTICAL INSIGHTS */}
      <section className="mb-6">
        <div className="mb-4">
          <h2 className="text-lg font-semibold text-slate-800">
            Analytical Insights
          </h2>
          <p className="text-sm text-slate-500 mt-1">
            Key observations generated from historical sales data
          </p>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">

          {/* BEST PERFORMING WEEKDAY */}
          <div className="bg-white border border-slate-200 rounded-2xl p-5">
            <div className="flex items-center gap-2 mb-4">
              <div className="w-9 h-9 rounded-xl bg-cyan-50 flex items-center justify-center text-cyan-700 font-bold">
                01
              </div>
              <p className="text-sm font-semibold text-slate-700">
                Best Performing Weekday
              </p>
            </div>

            {bestRevenueWeekday ? (
              <>
                <h3 className="text-2xl font-bold text-slate-800">
                  {bestRevenueWeekday.weekday.trim()}
                </h3>
                <p className="text-sm text-slate-500 mt-2">
                  Highest average revenue per active day
                </p>
                <p className="text-xl font-semibold text-cyan-700 mt-3">
                  {formatCurrency(bestRevenueWeekday.average_revenue_per_active_day)}
                </p>
                <p className="text-xs text-slate-400 mt-3">
                  {Number(bestRevenueWeekday.average_transactions_per_active_day).toFixed(1)} average transactions per active day
                </p>
              </>
            ) : (
              <p className="text-sm text-slate-400">No weekday data available.</p>
            )}
          </div>

          {/* UNUSUAL SALES ACTIVITY */}
          <div className="bg-white border border-slate-200 rounded-2xl p-5">
            <div className="flex items-center gap-2 mb-4">
              <div className="w-9 h-9 rounded-xl bg-amber-50 flex items-center justify-center text-amber-700 font-bold">
                02
              </div>
              <p className="text-sm font-semibold text-slate-700">
                Unusual Sales Activity
              </p>
            </div>

            {saturdayData ? (
              <>
                <h3 className="text-2xl font-bold text-slate-800">
                  Saturday
                </h3>
                <p className="text-sm text-slate-500 mt-2">
                  Days without recorded transactions
                </p>
                <p className="text-xl font-semibold text-amber-600 mt-3">
                  {saturdayData.zero_transaction_days} / {saturdayData.observed_days} days
                </p>
                <p className="text-xs text-slate-400 mt-3">
                  Only {saturdayData.active_days} active day recorded. Validate this pattern before drawing operational conclusions.
                </p>
              </>
            ) : (
              <p className="text-sm text-slate-400">No Saturday data available.</p>
            )}
          </div>

          {/* REVENUE DISTRIBUTION */}
          <div className="bg-white border border-slate-200 rounded-2xl p-5">
            <div className="flex items-center gap-2 mb-4">
              <div className="w-9 h-9 rounded-xl bg-indigo-50 flex items-center justify-center text-indigo-700 font-bold">
                03
              </div>
              <p className="text-sm font-semibold text-slate-700">
                Revenue Distribution
              </p>
            </div>

            <div className="grid grid-cols-2 gap-3">
              <div>
                <p className="text-xs text-slate-400">Mean</p>
                <p className="text-lg font-bold text-slate-800">
                  {formatCurrency(meanRevenue)}
                </p>
              </div>
              <div>
                <p className="text-xs text-slate-400">Median</p>
                <p className="text-lg font-bold text-slate-800">
                  {formatCurrency(medianRevenue)}
                </p>
              </div>
              <div>
                <p className="text-xs text-slate-400">Maximum</p>
                <p className="text-lg font-bold text-slate-800">
                  {formatCurrency(maxRevenue)}
                </p>
              </div>
              <div>
                <p className="text-xs text-slate-400">Skewness</p>
                <p className="text-lg font-bold text-indigo-700">
                  {revenueSkewness.toFixed(2)}
                </p>
              </div>
            </div>

            <p className="text-xs text-slate-400 mt-4">
              Mean exceeds median, indicating a strongly right-skewed distribution.
            </p>
          </div>

        </div>
      </section>

      {/* DAILY REVENUE */}

      <section className="mb-6">
        <ChartCard
          title="Daily Revenue Trend"
          subtitle="Historical daily revenue from December 2009 to December 2010"
        >
          <div className="h-80">
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={dailyChartData}>
                <defs>
                  <linearGradient
                    id="revenueGradient"
                    x1="0"
                    y1="0"
                    x2="0"
                    y2="1"
                  >
                    <stop
                      offset="5%"
                      stopColor="#06b6d4"
                      stopOpacity={0.3}
                    />
                    <stop
                      offset="95%"
                      stopColor="#06b6d4"
                      stopOpacity={0}
                    />
                  </linearGradient>
                </defs>

                <CartesianGrid
                  strokeDasharray="3 3"
                  vertical={false}
                />

                <XAxis
                  dataKey="date"
                  tick={{ fontSize: 10 }}
                  tickFormatter={(value) => value.slice(5)}
                  minTickGap={35}
                />

                <YAxis
                  tick={{ fontSize: 11 }}
                  tickFormatter={formatRevenue}
                  width={75}
                />

                <Tooltip
                  formatter={(value) => [
                    formatRevenue(value),
                    "Revenue",
                  ]}
                />

                <Area
                  type="monotone"
                  dataKey="revenue"
                  stroke="#06b6d4"
                  strokeWidth={2}
                  fill="url(#revenueGradient)"
                />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        </ChartCard>
      </section>


      {/* MONTHLY AND WEEKDAY */}

      <section className="grid grid-cols-1 xl:grid-cols-2 gap-6 mb-6">

        <ChartCard
          title="Monthly Revenue"
          subtitle="Revenue comparison by month"
        >
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={monthlyChartData}>
                <CartesianGrid
                  strokeDasharray="3 3"
                  vertical={false}
                />

                <XAxis
                  dataKey="month"
                  tick={{ fontSize: 10 }}
                />

                <YAxis
                  tick={{ fontSize: 11 }}
                  tickFormatter={formatRevenue}
                  width={75}
                />

                <Tooltip
                  formatter={(value) => [
                    formatRevenue(value),
                    "Revenue",
                  ]}
                />

                <Bar
                  dataKey="revenue"
                  fill="#0891b2"
                  radius={[5, 5, 0, 0]}
                />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </ChartCard>


        <ChartCard
          title="Weekday Performance"
          subtitle="Gross revenue by day of the week"
        >
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={weekdayChartData}>
                <CartesianGrid
                  strokeDasharray="3 3"
                  vertical={false}
                />

                <XAxis
                  dataKey="weekday"
                  tick={{ fontSize: 10 }}
                />

                <YAxis
                  tick={{ fontSize: 11 }}
                  tickFormatter={formatRevenue}
                  width={75}
                />

                <Tooltip
                  formatter={(value) => [
                    formatRevenue(value),
                    "Gross Revenue",
                  ]}
                />

                <Bar
                  dataKey="revenue"
                  fill="#6366f1"
                  radius={[5, 5, 0, 0]}
                />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </ChartCard>

      </section>


      {/* REVENUE DISTRIBUTION */}

      <section className="mb-6">
        <ChartCard
          title="Revenue Distribution"
          subtitle="Statistical summary of eligible product sales values"
        >
          <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
            {distributionStats.map((item) => (
              <div
                key={item.metric}
                className="bg-slate-50 rounded-xl p-4"
              >
                <p className="text-sm text-slate-500">
                  {item.metric === "50%"
                    ? "Median"
                    : item.metric === "mean"
                    ? "Mean"
                    : item.metric === "std"
                    ? "Standard Deviation"
                    : "Maximum"}
                </p>

                <h3 className="text-xl font-bold text-slate-800 mt-2">
                  {formatRevenue(Number(item.value))}
                </h3>
              </div>
            ))}
          </div>
        </ChartCard>
      </section>


      {/* DATA PERIOD */}

      <p className="text-xs text-slate-400 text-right">
        Data period: 1 December 2009 – 9 December 2010
      </p>

    </main>
  );
}
