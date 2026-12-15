import { useEffect } from "react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import {
  Activity,
  AlertOctagon,
  FileSpreadsheet,
  Radar,
  Shield,
  Wifi,
  WifiOff,
} from "lucide-react";

import { useLiveStore } from "@/store/useLiveStore";
import type { DashboardTab } from "@/store/useLiveStore";
import { Badge } from "@/components/ui/badge";
import { OverviewPage } from "@/components/OverviewPage";
import { AlertsPage } from "@/components/AlertsPage";
import { FlowExplorerPage } from "@/components/FlowExplorerPage";
import { ModelCsvPage } from "@/components/ModelCsvPage";

const queryClient = new QueryClient({
  defaultOptions: {
    queries: { retry: 1, refetchOnWindowFocus: false },
  },
});

const NAV_ITEMS: Array<{ id: DashboardTab; label: string; icon: typeof Activity }> = [
  { id: "overview", label: "Overview", icon: Activity },
  { id: "alerts", label: "Security Alerts", icon: AlertOctagon },
  { id: "explorer", label: "Flow Explorer", icon: Radar },
  { id: "model-csv", label: "Model & CSV", icon: FileSpreadsheet },
];

function DashboardShell() {
  const { activeTab, setActiveTab, wsState, connectWebSocket } = useLiveStore();

  useEffect(() => {
    const disconnect = connectWebSocket();
    return () => disconnect();
  }, [connectWebSocket]);

  return (
    <div className="min-h-screen bg-[#090d16] text-slate-100">
      <header className="sticky top-0 z-20 border-b border-slate-800/80 bg-[#090d16]/90 backdrop-blur">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-4 px-4 py-3 sm:px-6">
          <div className="flex items-center gap-3">
            <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-cyan-500/15 text-cyan-400">
              <Shield className="h-5 w-5" />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <h1 className="text-base font-bold tracking-tight">HarpyAI IDS</h1>
                <Badge variant="warning">Experimental Model</Badge>
              </div>
              <p className="text-xs text-slate-400">
                Real-Time Network Intrusion Detection Dashboard
              </p>
            </div>
          </div>

          <nav className="flex flex-wrap items-center gap-1">
            {NAV_ITEMS.map((item) => {
              const Icon = item.icon;
              const active = activeTab === item.id;
              return (
                <button
                  key={item.id}
                  onClick={() => setActiveTab(item.id)}
                  className={`flex items-center gap-2 rounded-lg px-3 py-1.5 text-xs font-medium transition-colors ${
                    active
                      ? "bg-cyan-500/15 text-cyan-300"
                      : "text-slate-400 hover:bg-slate-800/60 hover:text-slate-200"
                  }`}
                >
                  <Icon className="h-4 w-4" />
                  {item.label}
                </button>
              );
            })}
          </nav>

          <div className="flex items-center gap-2 text-xs">
            {wsState === "connected" ? (
              <Badge variant="success" className="gap-1.5">
                <Wifi className="h-3.5 w-3.5" />
                Live WS
              </Badge>
            ) : (
              <Badge variant="warning" className="gap-1.5">
                <WifiOff className="h-3.5 w-3.5" />
                WS: {wsState}
              </Badge>
            )}
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-7xl px-4 py-6 sm:px-6">
        {activeTab === "overview" && <OverviewPage />}
        {activeTab === "alerts" && <AlertsPage />}
        {activeTab === "explorer" && <FlowExplorerPage />}
        {activeTab === "model-csv" && <ModelCsvPage />}
      </main>
    </div>
  );
}

export default function App() {
  return (
    <QueryClientProvider client={queryClient}>
      <DashboardShell />
    </QueryClientProvider>
  );
}
