import { useEffect, useMemo, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { motion } from "framer-motion";
import {
  Activity,
  AlertTriangle,
  Cpu,
  Network,
  Play,
  ShieldCheck,
  Square,
} from "lucide-react";
import type { EChartsOption } from "echarts";

import { api } from "@/lib/api";
import { useLiveStore } from "@/store/useLiveStore";
import { EChart } from "@/components/charts/EChart";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";

export function OverviewPage() {
  const queryClient = useQueryClient();
  const {
    status,
    stats,
    trafficHistory,
    selectedInterface,
    setSelectedInterface,
    setSelectedAlert,
    setActiveTab,
  } = useLiveStore();

  const [logBenign, setLogBenign] = useState(false);
  const [actionError, setActionError] = useState<string | null>(null);

  const interfacesQuery = useQuery({
    queryKey: ["interfaces"],
    queryFn: api.getInterfaces,
  });

  const alertsQuery = useQuery({
    queryKey: ["overview-alerts"],
    queryFn: () => api.getAlerts({ limit: 200, attacks_only: false }),
    refetchInterval: 5000,
  });

  const sessionsQuery = useQuery({
    queryKey: ["sessions"],
    queryFn: () => api.getSessions(10),
    refetchInterval: 8000,
  });

  useEffect(() => {
    if (!selectedInterface && interfacesQuery.data?.length) {
      const wifi = interfacesQuery.data.find((i) => i.name.toLowerCase().includes("wi-fi"));
      setSelectedInterface((wifi ?? interfacesQuery.data[0]).name);
    }
  }, [interfacesQuery.data, selectedInterface, setSelectedInterface]);

  const startMutation = useMutation({
    mutationFn: () =>
      api.startCapture({
        interface: selectedInterface,
        batch_size: 32,
        log_benign: logBenign,
      }),
    onSuccess: () => {
      setActionError(null);
      queryClient.invalidateQueries({ queryKey: ["sessions"] });
    },
    onError: (err: Error) => setActionError(err.message),
  });

  const stopMutation = useMutation({
    mutationFn: api.stopCapture,
    onSuccess: () => {
      setActionError(null);
      queryClient.invalidateQueries({ queryKey: ["sessions"] });
      queryClient.invalidateQueries({ queryKey: ["overview-alerts"] });
    },
    onError: (err: Error) => setActionError(err.message),
  });

  const isRunning = Boolean(status?.running);

  const trafficOption: EChartsOption = useMemo(
    () => ({
      backgroundColor: "transparent",
      tooltip: { trigger: "axis" },
      legend: { data: ["Packets/s", "Flows/s"], textStyle: { color: "#94a3b8" } },
      grid: { left: 45, right: 20, top: 36, bottom: 28 },
      xAxis: {
        type: "category",
        data: trafficHistory.map((p) => p.time),
        axisLabel: { color: "#64748b", fontSize: 10 },
        axisLine: { lineStyle: { color: "#1e293b" } },
      },
      yAxis: {
        type: "value",
        splitLine: { lineStyle: { color: "#1e293b" } },
        axisLabel: { color: "#64748b", fontSize: 10 },
      },
      series: [
        {
          name: "Packets/s",
          type: "line",
          smooth: true,
          showSymbol: false,
          data: trafficHistory.map((p) => p.packetsPerSec),
          lineStyle: { color: "#06b6d4", width: 2 },
          areaStyle: { color: "rgba(6, 182, 212, 0.14)" },
        },
        {
          name: "Flows/s",
          type: "line",
          smooth: true,
          showSymbol: false,
          data: trafficHistory.map((p) => p.flowsPerSec),
          lineStyle: { color: "#10b981", width: 2 },
        },
      ],
    }),
    [trafficHistory]
  );

  const distOption: EChartsOption = useMemo(() => {
    const counts: Record<string, number> = {};
    for (const a of alertsQuery.data ?? []) {
      counts[a.predicted_label] = (counts[a.predicted_label] ?? 0) + 1;
    }
    const data = Object.entries(counts).map(([name, value]) => ({ name, value }));
    return {
      backgroundColor: "transparent",
      tooltip: { trigger: "item" },
      legend: { bottom: 0, textStyle: { color: "#94a3b8", fontSize: 11 } },
      series: [
        {
          type: "pie",
          radius: ["45%", "72%"],
          center: ["50%", "44%"],
          label: { show: false },
          data: data.length ? data : [{ name: "No Recorded Flows", value: 1 }],
        },
      ],
    };
  }, [alertsQuery.data]);

  return (
    <div className="space-y-5">
      {/* Capture Control Bar */}
      <Card>
        <CardContent className="flex flex-wrap items-center justify-between gap-4 p-4">
          <div className="flex flex-wrap items-center gap-3">
            <Network className="h-5 w-5 text-cyan-400" />
            <div>
              <p className="text-xs font-medium text-slate-400">Authorized Network Interface</p>
              {interfacesQuery.isLoading ? (
                <p className="text-sm text-slate-400">Loading interfaces...</p>
              ) : (
                <select
                  value={selectedInterface}
                  onChange={(e) => setSelectedInterface(e.target.value)}
                  disabled={isRunning}
                  className="mt-1 rounded-lg border border-slate-700 bg-slate-950 px-3 py-1.5 text-sm text-slate-100 focus:border-cyan-500 focus:outline-none disabled:opacity-60"
                >
                  {(interfacesQuery.data ?? []).map((iface) => (
                    <option key={iface.name} value={iface.name}>
                      {iface.name} {iface.ip ? `(${iface.ip})` : ""}
                    </option>
                  ))}
                </select>
              )}
            </div>
            <label className="ml-2 flex items-center gap-2 text-xs text-slate-300">
              <input
                type="checkbox"
                checked={logBenign}
                onChange={(e) => setLogBenign(e.target.checked)}
                disabled={isRunning}
                className="rounded border-slate-700 bg-slate-950"
              />
              Log BENIGN flows
            </label>
          </div>

          <div className="flex items-center gap-3">
            <Badge variant={isRunning ? "success" : "outline"}>
              {isRunning ? `Monitoring: ${status?.interface}` : "Idle"}
            </Badge>
            {!isRunning ? (
              <Button
                onClick={() => startMutation.mutate()}
                disabled={!selectedInterface || startMutation.isPending}
              >
                <Play className="h-4 w-4" />
                {startMutation.isPending ? "Starting..." : "Start Monitoring"}
              </Button>
            ) : (
              <Button
                variant="destructive"
                onClick={() => stopMutation.mutate()}
                disabled={stopMutation.isPending}
              >
                <Square className="h-4 w-4" />
                {stopMutation.isPending ? "Stopping..." : "Stop"}
              </Button>
            )}
          </div>
        </CardContent>
        {(actionError || status?.last_error) && (
          <div className="border-t border-rose-900/50 bg-rose-950/30 px-4 py-2 text-xs text-rose-300">
            Error: {actionError || status?.last_error}
          </div>
        )}
      </Card>

      {/* KPI Cards */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
        {[
          {
            label: "Captured Packets",
            value: (stats?.captured_packets ?? 0).toLocaleString(),
            sub: `${stats?.packets_per_sec ?? 0} pkt/s · ${stats?.dropped_packets ?? 0} dropped`,
            icon: Activity,
            accent: "text-cyan-400",
          },
          {
            label: "Completed Flows",
            value: (stats?.completed_flows ?? 0).toLocaleString(),
            sub: `${stats?.flows_per_sec ?? 0} flow/s · ${stats?.rejected_flows ?? 0} rejected`,
            icon: Cpu,
            accent: "text-sky-400",
          },
          {
            label: "Benign Predictions",
            value: (stats?.benign_predictions ?? 0).toLocaleString(),
            sub: `Batch latency: ${stats?.mean_batch_latency_ms ?? 0} ms`,
            icon: ShieldCheck,
            accent: "text-emerald-400",
          },
          {
            label: "Experimental Attack Alerts",
            value: (stats?.attack_predictions ?? 0).toLocaleString(),
            sub: "Model predictions are experimental",
            icon: AlertTriangle,
            accent: "text-rose-400",
          },
        ].map((kpi) => (
          <motion.div
            key={kpi.label}
            initial={{ opacity: 0, y: 6 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.2 }}
          >
            <Card>
              <CardHeader className="flex flex-row items-center justify-between pb-1">
                <CardDescription>{kpi.label}</CardDescription>
                <kpi.icon className={`h-4 w-4 ${kpi.accent}`} />
              </CardHeader>
              <CardContent>
                <div className="text-2xl font-bold tracking-tight">{kpi.value}</div>
                <p className="mt-1 text-xs text-slate-400">{kpi.sub}</p>
              </CardContent>
            </Card>
          </motion.div>
        ))}
      </div>

      {/* Charts */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-3">
        <Card className="lg:col-span-2">
          <CardHeader>
            <CardTitle>Real-Time Traffic Throughput</CardTitle>
            <CardDescription>Live packets/sec and completed flows/sec via WebSocket</CardDescription>
          </CardHeader>
          <CardContent>
            {trafficHistory.length === 0 ? (
              <div className="flex h-72 items-center justify-center text-sm text-slate-500">
                Waiting for live WebSocket telemetry...
              </div>
            ) : (
              <EChart option={trafficOption} />
            )}
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <CardTitle>Recorded Label Distribution</CardTitle>
            <CardDescription>Experimental predictions stored in SQLite</CardDescription>
          </CardHeader>
          <CardContent>
            {alertsQuery.isLoading ? (
              <div className="flex h-72 items-center justify-center text-sm text-slate-500">
                Loading distribution...
              </div>
            ) : (
              <EChart option={distOption} />
            )}
          </CardContent>
        </Card>
      </div>

      {/* Recent Capture Sessions */}
      <Card>
        <CardHeader className="flex flex-row items-center justify-between">
          <div>
            <CardTitle>Recent Capture Sessions</CardTitle>
            <CardDescription>Persisted in SQLite (`data/harpyai.db`)</CardDescription>
          </div>
          <Button
            variant="outline"
            size="sm"
            onClick={() => {
              const latest = alertsQuery.data?.[alertsQuery.data.length - 1];
              if (latest) {
                setSelectedAlert(latest);
                setActiveTab("explorer");
              } else {
                setActiveTab("alerts");
              }
            }}
          >
            Inspect Recent Flows
          </Button>
        </CardHeader>
        <CardContent>
          {sessionsQuery.isLoading ? (
            <p className="text-sm text-slate-400">Loading sessions...</p>
          ) : !sessionsQuery.data?.length ? (
            <p className="text-sm text-slate-500">
              No capture sessions recorded yet. Start monitoring above to create one.
            </p>
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="border-b border-slate-800 text-slate-400">
                  <tr>
                    <th className="py-2 pr-3">ID</th>
                    <th className="py-2 pr-3">Interface</th>
                    <th className="py-2 pr-3">Status</th>
                    <th className="py-2 pr-3">Packets</th>
                    <th className="py-2 pr-3">Flows (Valid/Rej)</th>
                    <th className="py-2 pr-3">Attacks</th>
                    <th className="py-2">Started (UTC)</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/60">
                  {sessionsQuery.data.map((s) => (
                    <tr key={s.id} className="hover:bg-slate-800/30">
                      <td className="py-2 pr-3 font-mono text-slate-300">#{s.id}</td>
                      <td className="py-2 pr-3">{s.interface}</td>
                      <td className="py-2 pr-3">
                        <Badge
                          variant={
                            s.status === "running"
                              ? "success"
                              : s.status === "error"
                              ? "danger"
                              : "outline"
                          }
                        >
                          {s.status}
                        </Badge>
                      </td>
                      <td className="py-2 pr-3">{s.captured_packets.toLocaleString()}</td>
                      <td className="py-2 pr-3">
                        {s.valid_flows} / {s.rejected_flows}
                      </td>
                      <td className="py-2 pr-3 text-rose-300">{s.attack_predictions}</td>
                      <td className="py-2 font-mono text-slate-400">{s.started_at_utc}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </CardContent>
      </Card>
    </div>
  );
}
