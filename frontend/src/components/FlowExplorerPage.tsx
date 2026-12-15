import { useMemo, useState } from "react";
import { useMutation } from "@tanstack/react-query";
import type { EChartsOption } from "echarts";

import { api } from "@/lib/api";
import { useLiveStore } from "@/store/useLiveStore";
import { EChart } from "@/components/charts/EChart";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";

export function FlowExplorerPage() {
  const { selectedAlert, liveAlerts } = useLiveStore();
  const activeFlow = selectedAlert ?? liveAlerts[0] ?? null;

  const [jsonInput, setJsonInput] = useState("");
  const manualPredict = useMutation({
    mutationFn: (flow: Record<string, number>) => api.predictFlow(flow),
  });

  const probsToPlot = manualPredict.data?.probabilities ?? activeFlow?.probabilities ?? null;

  const probOption: EChartsOption = useMemo(() => {
    if (!probsToPlot) return {};
    const entries = Object.entries(probsToPlot).sort((a, b) => a[1] - b[1]);
    return {
      backgroundColor: "transparent",
      tooltip: { trigger: "axis" },
      grid: { left: 100, right: 24, top: 16, bottom: 24 },
      xAxis: {
        type: "value",
        max: 1,
        axisLabel: { color: "#94a3b8", fontSize: 10 },
        splitLine: { lineStyle: { color: "#1e293b" } },
      },
      yAxis: {
        type: "category",
        data: entries.map(([k]) => k),
        axisLabel: { color: "#cbd5e1", fontSize: 11 },
      },
      series: [
        {
          type: "bar",
          data: entries.map(([, v]) => Number(v.toFixed(6))),
          itemStyle: { color: "#06b6d4", borderRadius: [0, 4, 4, 0] },
        },
      ],
    };
  }, [probsToPlot]);

  const handleManualSubmit = () => {
    try {
      const parsed = JSON.parse(jsonInput) as Record<string, number>;
      manualPredict.mutate(parsed);
    } catch {
      manualPredict.reset();
    }
  };

  return (
    <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
      <Card>
        <CardHeader>
          <div className="flex items-center justify-between">
            <CardTitle>Selected Flow Details</CardTitle>
            <Badge variant="warning">Experimental</Badge>
          </div>
          <CardDescription>
            Inspect 5-tuple metadata, confidence, and 9-class probability distribution
          </CardDescription>
        </CardHeader>
        <CardContent>
          {!activeFlow ? (
            <div className="py-12 text-center text-sm text-slate-500">
              No flow selected. Click a row in Security Alerts or start live capture.
            </div>
          ) : (
            <div className="space-y-4">
              <div className="grid grid-cols-2 gap-3 rounded-lg border border-slate-800 bg-slate-950/60 p-3 text-xs">
                <div>
                  <span className="text-slate-400">Source:</span>{" "}
                  <span className="font-mono">
                    {activeFlow.src_ip}:{activeFlow.src_port}
                  </span>
                </div>
                <div>
                  <span className="text-slate-400">Destination:</span>{" "}
                  <span className="font-mono">
                    {activeFlow.dst_ip}:{activeFlow.dst_port}
                  </span>
                </div>
                <div>
                  <span className="text-slate-400">Duration:</span>{" "}
                  <span className="font-mono">{activeFlow.flow_duration_us.toLocaleString()} µs</span>
                </div>
                <div>
                  <span className="text-slate-400">Inference Latency:</span>{" "}
                  <span className="font-mono">{activeFlow.processing_latency_ms} ms</span>
                </div>
                <div>
                  <span className="text-slate-400">Prediction:</span>{" "}
                  <Badge variant={activeFlow.is_attack ? "danger" : "success"}>
                    {activeFlow.predicted_label}
                  </Badge>
                </div>
                <div>
                  <span className="text-slate-400">Confidence:</span>{" "}
                  <span className="font-semibold">
                    {(activeFlow.confidence * 100).toFixed(3)}%
                  </span>
                </div>
              </div>

              <div>
                <p className="mb-2 text-xs font-medium text-slate-400">
                  9-Class Probability Breakdown
                </p>
                <EChart option={probOption} className="h-64 w-full" />
              </div>
            </div>
          )}
        </CardContent>
      </Card>

      <Card>
        <CardHeader>
          <CardTitle>Single-Flow JSON Predictor</CardTitle>
          <CardDescription>
            Test `POST /api/predict/flow` with a raw 69-feature flow JSON dictionary
          </CardDescription>
        </CardHeader>
        <CardContent className="space-y-3">
          <textarea
            rows={10}
            value={jsonInput}
            onChange={(e) => setJsonInput(e.target.value)}
            placeholder='{"Flow Duration": 100000, "Total Fwd Packets": 3, ...}'
            className="w-full rounded-lg border border-slate-700 bg-slate-950 p-3 font-mono text-xs text-slate-200 focus:border-cyan-500 focus:outline-none"
          />
          <Button
            onClick={handleManualSubmit}
            disabled={!jsonInput.trim() || manualPredict.isPending}
          >
            {manualPredict.isPending ? "Predicting..." : "Run Single-Flow Prediction"}
          </Button>

          {manualPredict.isError && (
            <p className="text-xs text-rose-400">
              Error: {(manualPredict.error as Error).message}
            </p>
          )}
          {manualPredict.data && (
            <div className="rounded-lg border border-slate-800 bg-slate-950/70 p-3 text-xs">
              <div className="flex items-center gap-2">
                <Badge variant={manualPredict.data.is_attack ? "danger" : "success"}>
                  {manualPredict.data.predicted_label}
                </Badge>
                <span>Confidence: {(manualPredict.data.confidence * 100).toFixed(2)}%</span>
                <span className="text-slate-400">({manualPredict.data.latency_ms} ms)</span>
              </div>
            </div>
          )}
        </CardContent>
      </Card>
    </div>
  );
}
