import api from "./api";

export const getSalesForecast = async (horizon = 7) => {
  const response = await api.post("/api/v1/ai/forecasting", {
    horizon,
  });

  return response.data;
};
