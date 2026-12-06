import { useEffect, useState } from "react";

import {
  ResponsiveContainer,
  PieChart,
  Pie,
  Cell,
  Tooltip,
  Legend,
  BarChart,
  Bar,
  CartesianGrid,
  XAxis,
  YAxis,
} from "recharts";

import Header from "../components/layout/Header";

import {
  getSegmentationOverview,
  getSegmentationProfiles,
  getSegmentationDistribution,
} from "../services/segmentationService";


const COLORS = ["#f59e0b", "#64748b", "#06b6d4", "#8b5cf6"];

const SEGMENT_INFO = {
  0: {
    name: "Long-Inactive Low-Value",
    strategy: "Win-back campaigns and customer reactivation",
    color: "amber",
  },
  1: {
    name: "Moderate-Value Customers",
    strategy: "Increase purchase frequency and cross-selling",
    color: "slate",
  },
  2: {
    name: "High-Value Active",
    strategy: "Retention and exclusive customer engagement",
    color: "cyan",
  },
  3: {
    name: "Recent Low-Value",
    strategy: "Encourage repeat purchases and higher order value",
    color: "violet",
  },
};

const formatNumber = (value) =>
  new Intl.NumberFormat("en-US", {
    maximumFractionDigits: 0,
  }).format(Number(value) || 0);

const formatCurrency = (value) =>
  new Intl.NumberFormat("en-GB", {
    style: "currency",
    currency: "GBP",
    maximumFractionDigits: 0,
  }).format(Number(value) || 0);

const formatPercent = (value) =>
  `${Number(value || 0).toFixed(1)}%`;


function StatCard({ title, value, description }) {
  return (
    <div className="bg-white border border-slate-200 rounded-2xl p-5">
      <p className="text-sm text-slate-500">{title}</p>
      <h3 className="text-2xl font-bold text-slate-800 mt-2">
        {value}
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


export default function CustomerSegmentation() {
  const [overview, setOverview] = useState(null);
  const [profiles, setProfiles] = useState([]);
  const [distribution, setDistribution] = useState([]);

  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  useEffect(() => {
    let isMounted = true;

    async function loadSegmentation() {
      try {
        setLoading(true);
        setError(null);

        const [overviewData, profileData, distributionData] =
          await Promise.all([
            getSegmentationOverview(),
            getSegmentationProfiles(),
            getSegmentationDistribution(),
          ]);

        if (!isMounted) return;

        setOverview(overviewData);
        setProfiles(profileData.data ?? []);
        setDistribution(distributionData.data ?? []);
      } catch (err) {
        if (!isMounted) return;

        console.error("Segmentation API Error:", err);

        setError(
          err.response?.data?.detail ||
          "Unable to load customer segmentation data."
        );
      } finally {
        if (isMounted) setLoading(false);
      }
    }

    loadSegmentation();

    return () => {
      isMounted = false;
    };
  }, []);

  const chartDistribution = distribution.map((item) => ({
    ...item,
    name: `Cluster ${item.cluster}`,
    customers: Number(item.customer_count),
    customerShare: Number(item.customer_percentage),
    revenueShare: Number(item.revenue_percentage),
  }));

  const profileChartData = profiles.map((item) => ({
    name: `Cluster ${item.cluster}`,
    recency: Number(item.recency_median),
    frequency: Number(item.frequency_median),
    monetary: Number(item.monetary_median),
  }));

  if (loading) {
    return (
      <main className="flex-1 min-w-0 p-5 md:p-8">
        <Header
          title="Customer Segmentation"
          subtitle="Understand customer behavior through RFM analysis"
        />
        <div className="bg-white border border-slate-200 rounded-2xl p-10 text-center text-slate-500">
          Loading customer segmentation...
        </div>
      </main>
    );
  }

  if (error) {
    return (
      <main className="flex-1 min-w-0 p-5 md:p-8">
        <Header
          title="Customer Segmentation"
          subtitle="Understand customer behavior through RFM analysis"
        />
        <div className="bg-red-50 border border-red-200 rounded-2xl p-6">
          <h2 className="font-semibold text-red-700">
            Unable to load segmentation
          </h2>
          <p className="text-sm text-red-600 mt-2">{error}</p>
        </div>
      </main>
    );
  }

  return (
    <main className="flex-1 min-w-0 p-5 md:p-8">
      <Header
        title="Customer Segmentation"
        subtitle="Understand customer behavior through RFM analysis"
      />

      {/* MODEL CONTEXT */}
      <div className="flex flex-wrap gap-3 mb-6">
        <span className="rounded-full bg-cyan-50 text-cyan-700 px-3 py-1.5 text-xs font-medium">
          Algorithm: {overview?.algorithm}
        </span>
        <span className="rounded-full bg-slate-100 text-slate-600 px-3 py-1.5 text-xs font-medium">
          Features: Recency, Frequency, Monetary
        </span>
        <span className="rounded-full bg-slate-100 text-slate-600 px-3 py-1.5 text-xs font-medium">
          Preprocessing: log1p + RobustScaler
        </span>
      </div>

      {/* KPI OVERVIEW */}
      <section className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-4 mb-6">
        <StatCard
          title="Total Customers"
          value={formatNumber(overview?.total_customers)}
          description="Customers included in segmentation"
        />
        <StatCard
          title="Customer Segments"
          value={formatNumber(overview?.total_clusters)}
          description="K-Means customer clusters"
        />
        <StatCard
          title="Total Segment Revenue"
          value={formatCurrency(overview?.total_revenue)}
          description="Revenue represented by segmented customers"
        />
        <StatCard
          title="Algorithm"
          value={overview?.algorithm || "K-Means"}
          description="Unsupervised learning model"
        />
      </section>

      {/* DISTRIBUTION CHARTS */}
      <section className="grid grid-cols-1 xl:grid-cols-2 gap-6 mb-6">

        <ChartCard
          title="Customer Distribution"
          subtitle="Customer count by cluster"
        >
          <div className="h-80">
            <ResponsiveContainer width="100%" height="100%">
              <PieChart>
                <Pie
                  data={chartDistribution}
                  dataKey="customers"
                  nameKey="name"
                  cx="50%"
                  cy="50%"
                  outerRadius={105}
                  paddingAngle={3}
                  label={({ name, percent }) =>
                    `${name}: ${(percent * 100).toFixed(1)}%`
                  }
                >
                  {chartDistribution.map((item) => (
                    <Cell
                      key={item.cluster}
                      fill={COLORS[Number(item.cluster) % COLORS.length]}
                    />
                  ))}
                </Pie>
                <Tooltip
                  formatter={(value) => [
                    formatNumber(value),
                    "Customers",
                  ]}
                />
                <Legend />
              </PieChart>
            </ResponsiveContainer>
          </div>
        </ChartCard>

        <ChartCard
          title="Customer Share vs Revenue Share"
          subtitle="Compare customer population with revenue contribution"
        >
          <div className="h-80">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={chartDistribution}>
                <CartesianGrid strokeDasharray="3 3" vertical={false} />
                <XAxis dataKey="name" tick={{ fontSize: 11 }} />
                <YAxis
                  tick={{ fontSize: 11 }}
                  tickFormatter={(value) => `${value}%`}
                />
                <Tooltip
                  formatter={(value) => [
                    formatPercent(value),
                  ]}
                />
                <Legend />
                <Bar
                  dataKey="customerShare"
                  name="Customer Share"
                  fill="#94a3b8"
                  radius={[5, 5, 0, 0]}
                />
                <Bar
                  dataKey="revenueShare"
                  name="Revenue Share"
                  fill="#06b6d4"
                  radius={[5, 5, 0, 0]}
                />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </ChartCard>
      </section>

      {/* RFM PROFILE */}
      <section className="mb-6">
        <div className="mb-4">
          <h2 className="text-lg font-semibold text-slate-800">
            RFM Segment Comparison
          </h2>
          <p className="text-sm text-slate-500 mt-1">
            Median Recency, Frequency, and Monetary value for each customer cluster
          </p>
        </div>

        <div className="grid grid-cols-1 xl:grid-cols-3 gap-5">

          {/* RECENCY */}
          <ChartCard
            title="Recency"
            subtitle="Median days since the last purchase"
          >
            <div className="h-72">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={profileChartData}>
                  <CartesianGrid strokeDasharray="3 3" vertical={false} />
                  <XAxis dataKey="name" tick={{ fontSize: 11 }} />
                  <YAxis
                    tick={{ fontSize: 11 }}
                    tickFormatter={(value) => `${value}d`}
                  />
                  <Tooltip
                    formatter={(value) => [
                      `${formatNumber(value)} days`,
                      "Median Recency",
                    ]}
                  />
                  <Bar
                    dataKey="recency"
                    name="Median Recency"
                    fill="#f59e0b"
                    radius={[5, 5, 0, 0]}
                  />
                </BarChart>
              </ResponsiveContainer>
            </div>
            <p className="text-xs text-slate-400 mt-2">
              Lower recency indicates a more recent customer purchase.
            </p>
          </ChartCard>

          {/* FREQUENCY */}
          <ChartCard
            title="Frequency"
            subtitle="Median number of purchases"
          >
            <div className="h-72">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={profileChartData}>
                  <CartesianGrid strokeDasharray="3 3" vertical={false} />
                  <XAxis dataKey="name" tick={{ fontSize: 11 }} />
                  <YAxis
                    tick={{ fontSize: 11 }}
                    allowDecimals={false}
                  />
                  <Tooltip
                    formatter={(value) => [
                      `${formatNumber(value)} purchases`,
                      "Median Frequency",
                    ]}
                  />
                  <Bar
                    dataKey="frequency"
                    name="Median Frequency"
                    fill="#06b6d4"
                    radius={[5, 5, 0, 0]}
                  />
                </BarChart>
              </ResponsiveContainer>
            </div>
            <p className="text-xs text-slate-400 mt-2">
              Higher frequency indicates more repeated customer purchases.
            </p>
          </ChartCard>

          {/* MONETARY */}
          <ChartCard
            title="Monetary"
            subtitle="Median customer spending"
          >
            <div className="h-72">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={profileChartData}>
                  <CartesianGrid strokeDasharray="3 3" vertical={false} />
                  <XAxis dataKey="name" tick={{ fontSize: 11 }} />
                  <YAxis
                    tick={{ fontSize: 11 }}
                    tickFormatter={(value) =>
                      `?${new Intl.NumberFormat("en-GB", {
                        notation: "compact",
                        maximumFractionDigits: 1,
                      }).format(value)}`
                    }
                  />
                  <Tooltip
                    formatter={(value) => [
                      formatCurrency(value),
                      "Median Monetary",
                    ]}
                  />
                  <Bar
                    dataKey="monetary"
                    name="Median Monetary"
                    fill="#6366f1"
                    radius={[5, 5, 0, 0]}
                  />
                </BarChart>
              </ResponsiveContainer>
            </div>
            <p className="text-xs text-slate-400 mt-2">
              Higher monetary value indicates greater historical customer spending.
            </p>
          </ChartCard>

        </div>

        <div className="mt-4 rounded-xl border border-slate-200 bg-slate-50 p-4">
          <p className="text-sm font-medium text-slate-700">
            How to read RFM
          </p>
          <div className="grid grid-cols-1 md:grid-cols-3 gap-3 mt-3 text-sm">
            <div>
              <p className="font-semibold text-amber-600">Recency</p>
              <p className="text-slate-500 text-xs mt-1">
                Lower is better: the customer purchased more recently.
              </p>
            </div>
            <div>
              <p className="font-semibold text-cyan-600">Frequency</p>
              <p className="text-slate-500 text-xs mt-1">
                Higher is better: the customer purchased more frequently.
              </p>
            </div>
            <div>
              <p className="font-semibold text-indigo-600">Monetary</p>
              <p className="text-slate-500 text-xs mt-1">
                Higher means greater historical spending.
              </p>
            </div>
          </div>
        </div>
      </section>

      {/* SEGMENT PROFILES */}
      <section className="mb-6">
        <div className="mb-4">
          <h2 className="text-lg font-semibold text-slate-800">
            Segment Profiles
          </h2>
          <p className="text-sm text-slate-500 mt-1">
            Customer characteristics and business contribution
          </p>
        </div>

        <div className="grid grid-cols-1 xl:grid-cols-2 gap-4">
          {profiles.map((item) => {
            const info = SEGMENT_INFO[Number(item.cluster)];

            return (
              <div
                key={item.cluster}
                className="bg-white border border-slate-200 rounded-2xl p-5"
              >
                <div className="flex flex-wrap items-start justify-between gap-3">
                  <div>
                    <p className="text-xs text-slate-400">
                      CLUSTER {item.cluster}
                    </p>
                    <h3 className="text-lg font-bold text-slate-800 mt-1">
                      {info.name}
                    </h3>
                  </div>
                  <span className="bg-slate-100 text-slate-600 rounded-full px-3 py-1 text-xs font-medium">
                    {formatPercent(item.customer_percentage)}
                  </span>
                </div>

                <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 mt-5">
                  <div>
                    <p className="text-xs text-slate-400">Customers</p>
                    <p className="font-bold text-slate-800 mt-1">
                      {formatNumber(item.customer_count)}
                    </p>
                  </div>
                  <div>
                    <p className="text-xs text-slate-400">Median R</p>
                    <p className="font-bold text-slate-800 mt-1">
                      {formatNumber(item.recency_median)} days
                    </p>
                  </div>
                  <div>
                    <p className="text-xs text-slate-400">Median F</p>
                    <p className="font-bold text-slate-800 mt-1">
                      {formatNumber(item.frequency_median)}
                    </p>
                  </div>
                  <div>
                    <p className="text-xs text-slate-400">Median M</p>
                    <p className="font-bold text-slate-800 mt-1">
                      {formatCurrency(item.monetary_median)}
                    </p>
                  </div>
                </div>

                <div className="grid grid-cols-2 gap-3 mt-4 pt-4 border-t border-slate-100">
                  <div>
                    <p className="text-xs text-slate-400">Total Revenue</p>
                    <p className="font-bold text-slate-800 mt-1">
                      {formatCurrency(item.total_revenue)}
                    </p>
                  </div>
                  <div>
                    <p className="text-xs text-slate-400">Revenue Share</p>
                    <p className="font-bold text-cyan-700 mt-1">
                      {formatPercent(item.revenue_percentage)}
                    </p>
                  </div>
                </div>

                <div className="mt-4 bg-slate-50 rounded-xl p-3">
                  <p className="text-xs text-slate-500">
                    Business Strategy
                  </p>
                  <p className="text-sm text-slate-700 mt-1">
                    {info.strategy}
                  </p>
                </div>
              </div>
            );
          })}
        </div>
      </section>

      {/* MODEL EVALUATION */}
      <section className="bg-white border border-slate-200 rounded-2xl p-5 mb-6">
        <div className="mb-5">
          <h2 className="font-semibold text-slate-800">
            Model Evaluation
          </h2>
          <p className="text-sm text-slate-500 mt-1">
            Clustering quality metrics from the trained model
          </p>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
          <div className="bg-slate-50 rounded-xl p-4">
            <p className="text-sm text-slate-500">
              Silhouette Score
            </p>
            <h3 className="text-2xl font-bold text-slate-800 mt-2">
              {Number(
                overview?.evaluation_metrics?.silhouette_score ?? 0
              ).toFixed(4)}
            </h3>
            <p className="text-xs text-slate-400 mt-2">
              Measures cluster separation and cohesion
            </p>
          </div>

          <div className="bg-slate-50 rounded-xl p-4">
            <p className="text-sm text-slate-500">
              Davies-Bouldin Index
            </p>
            <h3 className="text-2xl font-bold text-slate-800 mt-2">
              {Number(
                overview?.evaluation_metrics?.davies_bouldin_index ?? 0
              ).toFixed(4)}
            </h3>
            <p className="text-xs text-slate-400 mt-2">
              Lower values indicate better cluster separation
            </p>
          </div>
        </div>

        <p className="text-xs text-slate-400 mt-4">
          Model: {overview?.model_name} | Created: {overview?.created_at}
        </p>
      </section>

      <p className="text-xs text-slate-400 text-right">
        Segmentation based on {formatNumber(overview?.total_customers)} customers using K-Means clustering
      </p>
    </main>
  );
}
