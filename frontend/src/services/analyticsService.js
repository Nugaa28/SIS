import api from "./api";

export const getAnalyticsOverview = async () => {
  const response = await api.get("/api/v1/analytics/overview");
  return response.data;
};

export const getDailyRevenue = async () => {
  const response = await api.get("/api/v1/analytics/revenue/daily");
  return response.data;
};

export const getMonthlyRevenue = async () => {
  const response = await api.get("/api/v1/analytics/revenue/monthly");
  return response.data;
};

export const getWeekdaySales = async () => {
  const response = await api.get("/api/v1/analytics/sales/weekday");
  return response.data;
};

export const getRevenueDistribution = async () => {
  const response = await api.get("/api/v1/analytics/revenue/distribution");
  return response.data;
};
