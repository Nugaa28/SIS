import { useEffect, useState } from "react";

import {
  ResponsiveContainer,
  AreaChart,
  Area,
  CartesianGrid,
  XAxis,
  YAxis,
  Tooltip,
} from "recharts";

import { getSalesForecast } from "../services/forecastingService";
import Header from "../components/layout/Header";

const formatRevenue = (value) =>
  new Intl.NumberFormat("en-GB", {
    style: "currency",
    currency: "GBP",
    maximumFractionDigits: 0,
  }).format(Number(value ?? 0));

const formatDate = (value) =>
  new Date(`${value}T00:00:00`).toLocaleDateString("en-GB", {
    day: "2-digit",
    month: "short",
    year: "numeric",
  });

function StatCard({ title, value, description }) {
  return (
    <div className="bg-white border border-slate-200 rounded-2xl p-5">
      <p className="text-sm text-slate-500">{title}</p>
      <h3 className="text-2xl font-bold text-slate-800 mt-2">{value}</h3>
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

export default function Forecasting() {
  const [horizon, setHorizon] = useState(7);
  const [forecast, setForecast] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  useEffect(() => {
    let isMounted = true;

    async function loadForecast() {
      try {
        setLoading(true);
        setError(null);

        const data = await getSalesForecast(horizon);

        if (isMounted) {
          setForecast(data);
        }
      } catch (err) {
        if (!isMounted) return;

        console.error("Forecasting API Error:", err);

        setError(
          err.response?.data?.detail ||
          "Failed to load forecasting data. Please check the backend connection."
        );
        setForecast(null);
      } finally {
        if (isMounted) {
          setLoading(false);
        }
      }
    }

    loadForecast();

    return () => {
      isMounted = false;
    };
  }, [horizon]);

  const forecasts = (forecast?.forecasts ?? []).map((item) => ({
    ...item,
    predicted_revenue: Number(item.predicted_revenue),
  }));

  const totalForecast = forecasts.reduce(
    (sum, item) => sum + item.predicted_revenue,
    0
  );

  const averageForecast =
    forecasts.length > 0 ? totalForecast / forecasts.length : 0;

  const highestForecast = forecasts.length
    ? [...forecasts].sort(
        (a, b) => b.predicted_revenue - a.predicted_revenue
      )[0]
    : null;

  return (
    <main className="flex-1 p-8 overflow-y-auto">
      <Header
        title="Sales Forecasting"
        subtitle="Predictive analysis of future product revenue"
      />

      <section className="bg-white border border-slate-200 rounded-2xl p-5 mb-6">
        <div className="flex flex-col md:flex-row md:items-center md:justify-between gap-4">
          <div>
            <h2 className="font-semibold text-slate-800">
              Forecast Configuration
            </h2>
            <p className="text-sm text-slate-500 mt-1">
              Select the number of days to forecast
            </p>
          </div>

          <div className="flex flex-wrap gap-2">
            {[7, 14, 30, 90].map((days) => (
              <button
                key={days}
                onClick={() => setHorizon(days)}
                disabled={loading}
                className={`px-5 py-2 rounded-xl text-sm font-medium transition ${
                  horizon === days
                    ? "bg-cyan-600 text-white"
                    : "bg-slate-100 text-slate-600 hover:bg-slate-200"
                } disabled:opacity-50`}
              >
                {days} Days
              </button>
            ))}
          </div>
        </div>
      </section>

      {error && (
        <div className="bg-red-50 border border-red-200 text-red-700 rounded-xl p-4 mb-6">
          <p className="font-medium">Forecasting Error</p>
          <p className="text-sm mt-1">{error}</p>
        </div>
      )}

      {loading ? (
        <div className="bg-white border border-slate-200 rounded-2xl p-12 text-center text-slate-500">
          Generating sales forecast...
        </div>
      ) : forecast ? (
        <>
          <section className="grid grid-cols-1 md:grid-cols-3 gap-5 mb-6">
            <StatCard
              title="Total Predicted Revenue"
              value={formatRevenue(totalForecast)}
              description={`Cumulative prediction for ${horizon} days`}
            />

            <StatCard
              title="Average Daily Revenue"
              value={formatRevenue(averageForecast)}
              description="Average predicted revenue per day"
            />

            <StatCard
              title="Highest Predicted Revenue"
              value={formatRevenue(highestForecast?.predicted_revenue)}
              description={
                highestForecast
                  ? `Expected on ${formatDate(highestForecast.date)}`
                  : "No forecast data available"
              }
            />
          </section>

          <section className="mb-6">
            <ChartCard
              title="Revenue Forecast"
              subtitle="Daily predicted net product revenue"
            >
              {forecasts.length > 0 ? (
                <div className="h-80">
                  <ResponsiveContainer width="100%" height="100%">
                    <AreaChart data={forecasts}>
                      <defs>
                        <linearGradient
                          id="forecastGradient"
                          x1="0"
                          y1="0"
                          x2="0"
                          y2="1"
                        >
                          <stop
                            offset="5%"
                            stopColor="#0891b2"
                            stopOpacity={0.3}
                          />
                          <stop
                            offset="95%"
                            stopColor="#0891b2"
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
                        tickFormatter={(value) => formatDate(value)}
                        tick={{ fontSize: 10 }}
                      />

                      <YAxis
                        tickFormatter={(value) =>
                          new Intl.NumberFormat("en-GB", {
                            notation: "compact",
                            maximumFractionDigits: 1,
                          }).format(value)
                        }
                        tick={{ fontSize: 11 }}
                        width={75}
                      />

                      <Tooltip
                        labelFormatter={(value) => formatDate(value)}
                        formatter={(value) => [
                          formatRevenue(value),
                          "Predicted Revenue",
                        ]}
                      />

                      <Area
                        type="monotone"
                        dataKey="predicted_revenue"
                        stroke="#0891b2"
                        strokeWidth={2}
                        fill="url(#forecastGradient)"
                      />
                    </AreaChart>
                  </ResponsiveContainer>
                </div>
              ) : (
                <p className="text-sm text-slate-500 py-10 text-center">
                  No forecast data available.
                </p>
              )}
            </ChartCard>
          </section>

          <section className="bg-white border border-slate-200 rounded-2xl p-5 mb-6">
            <h2 className="font-semibold text-slate-800 mb-4">
              Forecast Information
            </h2>

            <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-5">
              <div>
                <p className="text-xs text-slate-500">Forecast Model</p>
                <p className="text-sm font-semibold text-slate-800 mt-1">
                  {forecast.model}
                </p>
              </div>

              <div>
                <p className="text-xs text-slate-500">Prediction Target</p>
                <p className="text-sm font-semibold text-slate-800 mt-1">
                  {forecast.target || "Not specified"}
                </p>
              </div>

              <div>
                <p className="text-xs text-slate-500">Forecast Start</p>
                <p className="text-sm font-semibold text-slate-800 mt-1">
                  {formatDate(forecast.forecast_start)}
                </p>
              </div>

              <div>
                <p className="text-xs text-slate-500">Forecast End</p>
                <p className="text-sm font-semibold text-slate-800 mt-1">
                  {formatDate(forecast.forecast_end)}
                </p>
              </div>
            </div>
          </section>

          <section className="bg-white border border-slate-200 rounded-2xl p-5">
            <h2 className="font-semibold text-slate-800 mb-4">
              Daily Forecast Details
            </h2>

            <div className="overflow-x-auto">
              <table className="w-full text-sm text-left">
                <thead className="text-xs uppercase text-slate-500 bg-slate-50">
                  <tr>
                    <th className="px-4 py-3">Date</th>
                    <th className="px-4 py-3 text-right">
                      Predicted Revenue
                    </th>
                  </tr>
                </thead>

                <tbody>
                  {forecasts.map((item) => (
                    <tr
                      key={item.date}
                      className="border-t border-slate-100"
                    >
                      <td className="px-4 py-3 text-slate-700">
                        {formatDate(item.date)}
                      </td>
                      <td className="px-4 py-3 text-right font-medium text-slate-800">
                        {formatRevenue(item.predicted_revenue)}
                      </td>
                    </tr>
                  ))}
                </tbody>

                <tfoot className="bg-slate-50 font-semibold">
                  <tr>
                    <td className="px-4 py-3">Total</td>
                    <td className="px-4 py-3 text-right">
                      {formatRevenue(totalForecast)}
                    </td>
                  </tr>
                </tfoot>
              </table>
            </div>
          </section>

          <p className="text-xs text-slate-400 text-right mt-5">
            Forecast period: {formatDate(forecast.forecast_start)} –{" "}
            {formatDate(forecast.forecast_end)}
          </p>
        </>
      ) : !error ? (
        <div className="bg-white border border-slate-200 rounded-2xl p-10 text-center text-slate-500">
          No forecast data available.
        </div>
      ) : null}
    </main>
  );
}
