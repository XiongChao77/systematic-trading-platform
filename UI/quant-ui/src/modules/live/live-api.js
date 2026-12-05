import { apiRequest } from "../../shared/api-client.js";

export function loadLiveOverview(options) {
  return apiRequest("/api/live/overview", options);
}

export function loadPortfolioAssets({ viewerId, ...options } = {}) {
  const query = new URLSearchParams({ viewer_id: viewerId || "", crypto_only: "true" });
  return apiRequest(`/api/live/strategies?${query}`, options);
}

export function loadLiveStrategies({ viewerId, ...options } = {}) {
  return apiRequest(`/api/live/strategies?viewer_id=${encodeURIComponent(viewerId || "")}`, options);
}

export function loadLiveStrategy(instanceId, { viewerId, ...options } = {}) {
  return apiRequest(
    `/api/live/strategies/${encodeURIComponent(instanceId)}?viewer_id=${encodeURIComponent(viewerId || "")}`,
    options,
  );
}

export function loadLiveStrategyCurve(instanceId, options) {
  return apiRequest(`/api/live/strategies/${encodeURIComponent(instanceId)}/curve`, options);
}

export function releaseLiveViewer(viewerId) {
  return apiRequest(`/api/live/viewers/${encodeURIComponent(viewerId)}`, {
    method: "DELETE", keepalive: true,
  });
}
