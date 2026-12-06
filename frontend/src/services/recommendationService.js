import api from "./api";

export const searchProducts = async (query, limit = 20) => {
  const response = await api.get("/api/v1/recommendations/catalog", {
    params: { q: query, limit },
  });

  return response.data;
};

export const getRecommendations = async (products, topN = 5) => {
  const response = await api.post("/api/v1/ai/recommendation", {
    products,
    top_n: topN,
  });

  return response.data;
};
