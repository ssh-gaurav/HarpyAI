import { create } from "zustand";
import type { AlertRecord, CaptureStatus, LiveStats } from "@/types/api";

export type DashboardTab = "overview" | "alerts" | "explorer" | "model-csv";
export type WsConnectionState = "connecting" | "connected" | "reconnecting" | "disconnected";

export interface TrafficPoint {
  time: string;
  packetsPerSec: number;
  flowsPerSec: number;
  benign: number;
  attacks: number;
}

interface LiveStoreState {
  activeTab: DashboardTab;
  setActiveTab: (tab: DashboardTab) => void;

  selectedInterface: string;
  setSelectedInterface: (iface: string) => void;

  selectedAlert: AlertRecord | null;
  setSelectedAlert: (alert: AlertRecord | null) => void;

  wsState: WsConnectionState;
  status: CaptureStatus | null;
  stats: LiveStats | null;
  trafficHistory: TrafficPoint[];
  liveAlerts: AlertRecord[];

  connectWebSocket: () => () => void;
}

export const useLiveStore = create<LiveStoreState>((set, get) => ({
  activeTab: "overview",
  setActiveTab: (tab) => set({ activeTab: tab }),

  selectedInterface: "",
  setSelectedInterface: (iface) => set({ selectedInterface: iface }),

  selectedAlert: null,
  setSelectedAlert: (alert) => set({ selectedAlert: alert }),

  wsState: "disconnected",
  status: null,
  stats: null,
  trafficHistory: [],
  liveAlerts: [],

  connectWebSocket: () => {
    let ws: WebSocket | null = null;
    let retryMs = 1000;
    let closedByCleanup = false;
    let timerId: number | undefined;

    const connect = () => {
      if (closedByCleanup) return;
      set({ wsState: get().wsState === "disconnected" ? "connecting" : "reconnecting" });

      const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
      const url = `${proto}//${window.location.host}/ws/live`;
      ws = new WebSocket(url);

      ws.onopen = () => {
        retryMs = 1000;
        set({ wsState: "connected" });
      };

      ws.onmessage = (evt) => {
        try {
          const msg = JSON.parse(evt.data) as {
            status: CaptureStatus;
            stats: LiveStats;
            new_alerts: AlertRecord[];
          };
          const nowLabel = new Date().toLocaleTimeString([], {
            hour12: false,
            hour: "2-digit",
            minute: "2-digit",
            second: "2-digit",
          });

          set((state) => {
            const point: TrafficPoint = {
              time: nowLabel,
              packetsPerSec: msg.stats.packets_per_sec ?? 0,
              flowsPerSec: msg.stats.flows_per_sec ?? 0,
              benign: msg.stats.benign_predictions ?? 0,
              attacks: msg.stats.attack_predictions ?? 0,
            };
            const nextHistory = [...state.trafficHistory, point].slice(-45);
            const mergedAlerts =
              msg.new_alerts && msg.new_alerts.length > 0
                ? [...msg.new_alerts, ...state.liveAlerts].slice(0, 200)
                : state.liveAlerts;

            return {
              status: msg.status,
              stats: msg.stats,
              trafficHistory: nextHistory,
              liveAlerts: mergedAlerts,
            };
          });
        } catch {
          // ignore malformed frames
        }
      };

      ws.onclose = () => {
        if (closedByCleanup) {
          set({ wsState: "disconnected" });
          return;
        }
        set({ wsState: "reconnecting" });
        timerId = window.setTimeout(() => {
          retryMs = Math.min(retryMs * 2, 10_000);
          connect();
        }, retryMs);
      };

      ws.onerror = () => {
        ws?.close();
      };
    };

    connect();

    return () => {
      closedByCleanup = true;
      if (timerId !== undefined) window.clearTimeout(timerId);
      ws?.close();
    };
  },
}));
