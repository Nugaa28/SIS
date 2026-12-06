import { default as api } from "./api";

export const getSegmentationOverview = async () => {
  const response = await api.get("/api/v1/segmentation/overview");
  return response.data;
};

export const getSegmentationProfiles = async () => {
  const response = await api.get("/api/v1/segmentation/profiles");
  return response.data;
};

export const getSegmentationDistribution = async () => {
  const response = await api.get("/api/v1/segmentation/distribution");
  return response.data;
};
