import { useEffect, useState } from "react";
import {
  TrendingUp,
  Users,
  ShoppingBasket,
  Receipt,
  Sparkles,
  BrainCircuit,
  Package,
  LoaderCircle,
  AlertCircle,
  ArrowUpRight,
} from "lucide-react";

import Header from "../components/layout/Header";
import StatCard from "../components/dashboard/StatCard";
import RevenueChart from "../components/dashboard/RevenueChart";
import api from "../services/api";

const currency = (value) =>
  new Intl.NumberFormat("en-GB", {
    style: "currency",
    currency: "GBP",
    notation: "compact",
    maximumFractionDigits: 2,
  }).format(value || 0);

const number = (value) =>
  new Intl.NumberFormat("en-GB").format(value || 0);

const segmentNames = {
  0: "Long-Inactive Low-Value",
  1: "Moderate-Value Customers",
  2: "High-Value Active",
  3: "Recent Low-Value",
};

export default function Overview() {
  const [analytics, setAnalytics] = useState(null);
  const [dailyRevenue, setDailyRevenue] = useState([]);
  const [segmentation, setSegmentation] = useState(null);
  const [segments, setSegments] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  useEffect(() => {
    const loadDashboard = async () => {
      try {
        setLoading(true);
        setError("");

        const [analyticsRes, revenueRes, segmentationRes, distributionRes] =
          await Promise.all([
            api.get("/api/v1/analytics/overview"),
            api.get("/api/v1/analytics/revenue/daily"),
            api.get("/api/v1/segmentation/overview"),
            api.get("/api/v1/segmentation/distribution"),
          ]);

        setAnalytics(analyticsRes.data);
        setDailyRevenue(
          (revenueRes.data.data || []).map((item) => ({
            day: item.date,
            revenue: item.daily_revenue,
          }))
        );
        setSegmentation(segmentationRes.data);
        setSegments(distributionRes.data.data || []);
      } catch (err) {
        setError(
          err.response?.data?.detail ||
          "Unable to load dashboard data. Check the backend connection."
        );
      } finally {
        setLoading(false);
      }
    };

    loadDashboard();
  }, []);

  if (loading) {
    return (
      <main className="flex-1 min-w-0 p-5 md:p-8">
        <Header
          title="Overview"
          subtitle="Monitor your business performance"
        />
        <div className="flex items-center justify-center min-h-80 text-slate-500 gap-3">
          <LoaderCircle className="animate-spin" size={22} />
          Loading dashboard data...
        </div>
      </main>
    );
  }

  if (error || !analytics) {
    return (
      <main className="flex-1 min-w-0 p-5 md:p-8">
        <Header
          title="Overview"
          subtitle="Monitor your business performance"
        />
        <div className="flex items-center gap-3 p-5 bg-red-50 border border-red-200 rounded-xl text-red-700">
          <AlertCircle size={22} />
          <p className="text-sm">{error || "Dashboard data unavailable."}</p>
        </div>
      </main>
    );
  }

  return (
    <main className="flex-1 min-w-0 p-5 md:p-8 space-y-6">
      <Header
        title="Overview"
        subtitle="Monitor your business performance"
      />

      {/* KPI Cards */}
      <section className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-5">
        <StatCard
          title="Net Revenue"
          value={currency(analytics.temporal_net_revenue_after_bad_debt)}
          change="After cancellation and bad debt"
          icon={TrendingUp}
        />

        <StatCard
          title="Transactions"
          value={number(analytics.unique_invoices)}
          change="Unique invoices"
          icon={Receipt}
        />

        <StatCard
          title="Total Customers"
          value={number(analytics.unique_customers)}
          change="Analytics population"
          icon={Users}
        />

        <StatCard
          title="Unique Products"
          value={number(analytics.unique_products)}
          change="Product catalog"
          icon={ShoppingBasket}
        />
      </section>

      {/* Revenue and AI Status */}
      <section className="grid grid-cols-1 xl:grid-cols-3 gap-5">
        <div className="xl:col-span-2">
          <RevenueChart data={dailyRevenue} />
        </div>

        <div className="bg-slate-950 text-white rounded-2xl p-6">
          <div className="flex items-center gap-2 text-cyan-400">
            <Sparkles size={18} />
            <p className="text-sm font-medium">AI Intelligence</p>
          </div>

          <h3 className="text-xl font-semibold mt-3">
            Intelligent Services
          </h3>

          <div className="space-y-5 mt-7">
            <div className="border-b border-slate-800 pb-4">
              <div className="flex items-center gap-2">
                <span className="w-2 h-2 rounded-full bg-emerald-400" />
                <p className="text-sm">Customer Segmentation</p>
              </div>
              <p className="text-xs text-slate-400 mt-2">
                KMeans · {segmentation?.total_clusters || 4} customer segments
              </p>
            </div>

            <div className="border-b border-slate-800 pb-4">
              <div className="flex items-center gap-2">
                <span className="w-2 h-2 rounded-full bg-emerald-400" />
                <p className="text-sm">Product Recommendation</p>
              </div>
              <p className="text-xs text-slate-400 mt-2">
                FP-Growth · Association rules
              </p>
            </div>

            <div>
              <div className="flex items-center gap-2">
                <span className="w-2 h-2 rounded-full bg-amber-400" />
                <p className="text-sm">Sales Forecasting</p>
              </div>
              <p className="text-xs text-slate-400 mt-2">
                Backend API available · UI integration pending
              </p>
            </div>
          </div>
        </div>
      </section>

      {/* Customer Intelligence */}
      <section className="bg-white border border-slate-200 rounded-2xl p-5">
        <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2 mb-5">
          <div>
            <h3 className="font-semibold text-slate-900">
              Customer Intelligence
            </h3>
            <p className="text-xs text-slate-500 mt-1">
              Customer distribution and revenue contribution by segment
            </p>
          </div>

          <div className="text-xs text-slate-500">
            {number(segmentation?.total_customers)} segmented customers
          </div>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          {segments.map((segment) => (
            <div
              key={segment.cluster}
              className="border border-slate-100 rounded-xl p-4"
            >
              <div className="flex items-start justify-between gap-3">
                <div>
                  <p className="text-xs text-slate-400">
                    Cluster {segment.cluster}
                  </p>
                  <h4 className="text-sm font-semibold text-slate-800 mt-1">
                    {segmentNames[segment.cluster] || `Cluster ${segment.cluster}`}
                  </h4>
                </div>

                <span className="text-sm font-semibold text-indigo-600">
                  {segment.customer_percentage.toFixed(1)}%
                </span>
              </div>

              <div className="w-full bg-slate-100 h-2 rounded-full mt-4 overflow-hidden">
                <div
                  className="bg-indigo-500 h-full rounded-full"
                  style={{ width: `${segment.customer_percentage}%` }}
                />
              </div>

              <div className="flex justify-between gap-3 mt-3 text-xs">
                <span className="text-slate-500">
                  {number(segment.customer_count)} customers
                </span>
                <span className="font-medium text-slate-700">
                  {currency(segment.total_revenue)}
                </span>
              </div>

              <p className="text-xs text-slate-400 mt-1">
                Revenue contribution: {segment.revenue_percentage.toFixed(2)}%
              </p>
            </div>
          ))}
        </div>
      </section>

      {/* Dataset Summary */}
      <section className="grid grid-cols-1 sm:grid-cols-3 gap-4">
        <div className="bg-white border border-slate-200 rounded-xl p-4">
          <div className="flex items-center gap-2 text-slate-500 text-xs">
            <Package size={15} />
            Eligible Product Sales Lines
          </div>
          <p className="text-xl font-bold text-slate-800 mt-2">
            {number(analytics.eligible_product_sales_lines)}
          </p>
        </div>

        <div className="bg-white border border-slate-200 rounded-xl p-4">
          <div className="flex items-center gap-2 text-slate-500 text-xs">
            <Users size={15} />
            Segmented Customers
          </div>
          <p className="text-xl font-bold text-slate-800 mt-2">
            {number(segmentation?.total_customers)}
          </p>
        </div>

        <div className="bg-white border border-slate-200 rounded-xl p-4">
          <div className="flex items-center gap-2 text-slate-500 text-xs">
            <BrainCircuit size={15} />
            Segmentation Quality
          </div>
          <p className="text-xl font-bold text-slate-800 mt-2">
            {segmentation?.evaluation_metrics?.silhouette_score?.toFixed(3) || "N/A"}
          </p>
          <p className="text-xs text-slate-400 mt-1">
            Silhouette Score
          </p>
        </div>
      </section>

      <div className="flex items-center justify-center gap-2 text-xs text-slate-400 pt-2">
        <ArrowUpRight size={13} />
        SIS - Sales Intelligence System
      </div>
    </main>
  );
}

