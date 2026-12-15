import { useMemo, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Upload } from "lucide-react";
import type { EChartsOption } from "echarts";

import { api } from "@/lib/api";
import { EChart } from "@/components/charts/EChart";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";

export function ModelCsvPage() {
  const queryClient = useQueryClient();
  const [selectedFile, setSelectedFile] = useState<File | null>(null);

  const modelQuery = useQuery({
    queryKey: ["model-info"],
    queryFn: api.getModel,
  });

  const switchMutation = useMutation({
    mutationFn: (m: "improved" | "baseline") => api.selectModel(m),
    onSuccess: () => queryClient.invalidateQueries({ queryKey: ["model-info"] }),
  });

  const csvMutation = useMutation({
    mutationFn: (file: File) => api.predictCsv(file),
  });

  const chartOption: EChartsOption = useMemo(() => {
    const counts = csvMutation.data?.label_counts ?? {};
    const labels = Object.keys(counts);
    return {
      backgroundColor: "transparent",
      tooltip: { trigger: "axis" },
      grid: { left: 45, right: 20, top: 20, bottom: 32 },
      xAxis: {
        type: "category",
        data: labels,
        axisLabel: { color: "#94a3b8", fontSize: 11 },
      },
      yAxis: {
        type: "value",
        axisLabel: { color: "#94a3b8", fontSize: 10 },
        splitLine: { lineStyle: { color: "#1e293b" } },
      },
      series: [
        {
          type: "bar",
          data: labels.map((l) => counts[l]),
          itemStyle: { color: "#06b6d4", borderRadius: [4, 4, 0, 0] },
        },
      ],
    };
  }, [csvMutation.data]);

  return (
    <div className="space-y-5">
      <Card>
        <CardHeader className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <CardTitle>Active ML Model Configuration</CardTitle>
            <CardDescription>{modelQuery.data?.experimental_notice}</CardDescription>
          </div>
          <div className="flex gap-2">
            <Button
              variant={modelQuery.data?.num_features === 76 ? "default" : "outline"}
              size="sm"
              onClick={() => switchMutation.mutate("improved")}
              disabled={switchMutation.isPending}
            >
              Improved (76 Features)
            </Button>
            <Button
              variant={modelQuery.data?.num_features === 69 ? "default" : "outline"}
              size="sm"
              onClick={() => switchMutation.mutate("baseline")}
              disabled={switchMutation.isPending}
            >
              Baseline (69 Features)
            </Button>
          </div>
        </CardHeader>
        <CardContent>
          {modelQuery.isLoading ? (
            <p className="text-sm text-slate-400">Loading model info...</p>
          ) : modelQuery.data ? (
            <div className="grid grid-cols-2 gap-4 text-sm sm:grid-cols-4">
              <div>
                <p className="text-xs text-slate-400">Model Name</p>
                <p className="font-mono text-xs text-slate-200">{modelQuery.data.model_name}</p>
              </div>
              <div>
                <p className="text-xs text-slate-400">Input Features</p>
                <p className="font-semibold">{modelQuery.data.num_features}</p>
              </div>
              <div>
                <p className="text-xs text-slate-400">Bot Threshold</p>
                <p className="font-semibold">{modelQuery.data.bot_threshold}</p>
              </div>
              <div>
                <p className="text-xs text-slate-400">Isolation Forest</p>
                <Badge variant="outline">
                  {modelQuery.data.anomaly_audit ? "Enabled" : "Disabled"}
                </Badge>
              </div>
            </div>
          ) : null}
          {switchMutation.isError && (
            <p className="mt-2 text-xs text-rose-400">
              {(switchMutation.error as Error).message}
            </p>
          )}
        </CardContent>
      </Card>

      <Card>
        <CardHeader>
          <CardTitle>Batch CSV Flow Prediction</CardTitle>
          <CardDescription>
            Upload a CICFlowMeter CSV (max 10 MB) to run validated batch inference
          </CardDescription>
        </CardHeader>
        <CardContent className="space-y-4">
          <div className="flex flex-wrap items-center gap-3">
            <input
              type="file"
              accept=".csv"
              onChange={(e) => setSelectedFile(e.target.files?.[0] ?? null)}
              className="text-xs text-slate-300 file:mr-3 file:rounded-lg file:border-0 file:bg-slate-800 file:px-3 file:py-2 file:text-xs file:font-medium file:text-slate-200 hover:file:bg-slate-700"
            />
            <Button
              onClick={() => selectedFile && csvMutation.mutate(selectedFile)}
              disabled={!selectedFile || csvMutation.isPending}
            >
              <Upload className="h-4 w-4" />
              {csvMutation.isPending ? "Running Inference..." : "Predict CSV"}
            </Button>
          </div>

          {csvMutation.isError && (
            <p className="text-xs text-rose-400">
              Error: {(csvMutation.error as Error).message}
            </p>
          )}

          {csvMutation.data && (
            <div className="space-y-4">
              <div className="grid grid-cols-2 gap-3 rounded-lg border border-slate-800 bg-slate-950/60 p-3 text-xs sm:grid-cols-4">
                <div>
                  <span className="text-slate-400">Total Rows:</span>{" "}
                  <span className="font-semibold">
                    {csvMutation.data.validation_stats.total_rows}
                  </span>
                </div>
                <div>
                  <span className="text-slate-400">Valid Rows:</span>{" "}
                  <span className="font-semibold text-emerald-400">
                    {csvMutation.data.validation_stats.valid_rows}
                  </span>
                </div>
                <div>
                  <span className="text-slate-400">Rejected Rows:</span>{" "}
                  <span className="font-semibold text-amber-400">
                    {csvMutation.data.validation_stats.rejected_rows}
                  </span>
                </div>
                <div>
                  <span className="text-slate-400">Elapsed:</span>{" "}
                  <span className="font-semibold">{csvMutation.data.elapsed_ms} ms</span>
                </div>
              </div>

              <EChart option={chartOption} className="h-60 w-full" />
            </div>
          )}
        </CardContent>
      </Card>
    </div>
  );
}
