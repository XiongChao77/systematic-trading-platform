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

export function loadLiveStrategy(strategyId, { viewerId, ...options } = {}) {
  return apiRequest(
    `/api/live/strategies/${encodeURIComponent(strategyId)}?viewer_id=${encodeURIComponent(viewerId || "")}`,
    options,
  );
}

export function loadLiveStrategyCurve(strategyId, options) {
  return apiRequest(`/api/live/strategies/${encodeURIComponent(strategyId)}/curve`, options);
}

export function releaseLiveViewer(viewerId) {
  return apiRequest(`/api/live/viewers/${encodeURIComponent(viewerId)}`, {
    method: "DELETE", keepalive: true,
  });
}
