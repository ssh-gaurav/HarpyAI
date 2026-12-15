import type {
  AlertRecord,
  CaptureSession,
  CaptureStatus,
  CSVPredictionSummary,
  HealthResponse,
  InterfaceInfo,
  LiveStats,
  ModelInfo,
  SingleFlowPrediction,
} from "@/types/api";

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init);
  if (!res.ok) {
    let detail = `Request failed (${res.status})`;
    try {
      const err = await res.json();
      if (err?.detail) detail = String(err.detail);
    } catch {
      // ignore non-JSON error body
    }
    throw new Error(detail);
  }
  return res.json() as Promise<T>;
}

export const api = {
  getHealth: () => requestJson<HealthResponse>("/api/health"),
  getInterfaces: () => requestJson<InterfaceInfo[]>("/api/interfaces"),
  getModel: () => requestJson<ModelInfo>("/api/model"),
  selectModel: (model: "improved" | "baseline") =>
    requestJson<ModelInfo>("/api/model/select", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model }),
    }),
  getCaptureStatus: () => requestJson<CaptureStatus>("/api/capture/status"),
  startCapture: (payload: {
    interface: string;
    duration_s?: number | null;
    batch_size?: number;
    log_benign?: boolean;
  }) =>
    requestJson<CaptureStatus>("/api/capture/start", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  stopCapture: () => requestJson<CaptureStatus>("/api/capture/stop", { method: "POST" }),
  getStats: () => requestJson<LiveStats>("/api/stats"),
  getAlerts: (params: { limit?: number; attacks_only?: boolean; label?: string }) => {
    const qs = new URLSearchParams();
    if (params.limit) qs.set("limit", String(params.limit));
    if (params.attacks_only !== undefined) qs.set("attacks_only", String(params.attacks_only));
    if (params.label) qs.set("label", params.label);
    return requestJson<AlertRecord[]>(`/api/alerts?${qs.toString()}`);
  },
  getSessions: (limit = 20) => requestJson<CaptureSession[]>(`/api/sessions?limit=${limit}`),
  predictFlow: (flow: Record<string, number>) =>
    requestJson<SingleFlowPrediction>("/api/predict/flow", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ flow }),
    }),
  predictCsv: (file: File) => {
    const form = new FormData();
    form.append("file", file);
    return requestJson<CSVPredictionSummary>("/api/predict/csv", {
      method: "POST",
      body: form,
    });
  },
};
