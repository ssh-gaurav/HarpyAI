import { useMemo, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import {
  flexRender,
  getCoreRowModel,
  getFilteredRowModel,
  getPaginationRowModel,
  getSortedRowModel,
  useReactTable,
} from "@tanstack/react-table";
import type { ColumnDef, SortingState } from "@tanstack/react-table";
import { Search } from "lucide-react";

import { api } from "@/lib/api";
import { useLiveStore } from "@/store/useLiveStore";
import type { AlertRecord } from "@/types/api";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";

export function AlertsPage() {
  const { setSelectedAlert, setActiveTab } = useLiveStore();
  const [attacksOnly, setAttacksOnly] = useState(false);
  const [labelFilter, setLabelFilter] = useState("");
  const [globalFilter, setGlobalFilter] = useState("");
  const [sorting, setSorting] = useState<SortingState>([]);

  const alertsQuery = useQuery({
    queryKey: ["alerts", attacksOnly, labelFilter],
    queryFn: () =>
      api.getAlerts({
        limit: 500,
        attacks_only: attacksOnly,
        label: labelFilter || undefined,
      }),
    refetchInterval: 4000,
  });

  const columns = useMemo<ColumnDef<AlertRecord>[]>(
    () => [
      {
        accessorKey: "predicted_at_utc",
        header: "Time (UTC)",
        cell: (info) => (
          <span className="font-mono text-xs text-slate-400">
            {String(info.getValue()).replace("T", " ").slice(0, 19)}
          </span>
        ),
      },
      {
        id: "endpoints",
        header: "5-Tuple Flow",
        accessorFn: (row) => `${row.src_ip}:${row.src_port} -> ${row.dst_ip}:${row.dst_port}`,
        cell: (info) => <span className="font-mono text-xs">{String(info.getValue())}</span>,
      },
      {
        accessorKey: "protocol",
        header: "Proto",
        cell: (info) => (info.getValue() === 6 ? "TCP" : info.getValue() === 17 ? "UDP" : String(info.getValue())),
      },
      {
        accessorKey: "predicted_label",
        header: "Prediction (Exp.)",
        cell: (info) => {
          const isAtk = info.row.original.is_attack;
          return (
            <Badge variant={isAtk ? "danger" : "success"}>{String(info.getValue())}</Badge>
          );
        },
      },
      {
        accessorKey: "confidence",
        header: "Confidence",
        cell: (info) => `${(Number(info.getValue()) * 100).toFixed(2)}%`,
      },
      {
        accessorKey: "processing_latency_ms",
        header: "Latency",
        cell: (info) => `${info.getValue()} ms`,
      },
    ],
    []
  );

  const table = useReactTable({
    data: alertsQuery.data ?? [],
    columns,
    state: { globalFilter, sorting },
    onGlobalFilterChange: setGlobalFilter,
    onSortingChange: setSorting,
    getCoreRowModel: getCoreRowModel(),
    getFilteredRowModel: getFilteredRowModel(),
    getSortedRowModel: getSortedRowModel(),
    getPaginationRowModel: getPaginationRowModel(),
    initialState: { pagination: { pageSize: 15 } },
  });

  return (
    <Card>
      <CardHeader>
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <CardTitle>Security Alerts & Flow History</CardTitle>
            <CardDescription>
              Historical SQLite records · Click any row to inspect probabilities in Flow Explorer
            </CardDescription>
          </div>
          <Badge variant="warning">Experimental Predictions</Badge>
        </div>

        <div className="mt-3 flex flex-wrap items-center gap-3">
          <div className="relative w-full max-w-xs">
            <Search className="absolute left-2.5 top-2.5 h-4 w-4 text-slate-500" />
            <Input
              placeholder="Search IP, port, or label..."
              value={globalFilter}
              onChange={(e) => setGlobalFilter(e.target.value)}
              className="pl-8"
            />
          </div>

          <select
            value={labelFilter}
            onChange={(e) => setLabelFilter(e.target.value)}
            className="h-9 rounded-lg border border-slate-700 bg-slate-950 px-3 text-sm text-slate-200"
          >
            <option value="">All Categories</option>
            {["BENIGN", "Bot", "BruteForce", "DDoS", "DoS", "Heartbleed", "Infiltration", "PortScan", "WebAttack"].map(
              (lbl) => (
                <option key={lbl} value={lbl}>
                  {lbl}
                </option>
              )
            )}
          </select>

          <label className="flex items-center gap-2 text-xs text-slate-300">
            <input
              type="checkbox"
              checked={attacksOnly}
              onChange={(e) => setAttacksOnly(e.target.checked)}
            />
            Attacks only
          </label>
        </div>
      </CardHeader>

      <CardContent>
        {alertsQuery.isLoading ? (
          <div className="py-12 text-center text-sm text-slate-400">Loading alerts...</div>
        ) : alertsQuery.isError ? (
          <div className="py-8 text-center text-sm text-rose-400">
            Failed to load alerts: {(alertsQuery.error as Error).message}
          </div>
        ) : table.getRowModel().rows.length === 0 ? (
          <div className="py-12 text-center text-sm text-slate-500">
            No matching alerts or flows found.
          </div>
        ) : (
          <>
            <div className="overflow-x-auto">
              <table className="w-full text-left text-sm">
                <thead className="border-b border-slate-800 text-xs text-slate-400">
                  {table.getHeaderGroups().map((hg) => (
                    <tr key={hg.id}>
                      {hg.headers.map((h) => (
                        <th
                          key={h.id}
                          onClick={h.column.getToggleSortingHandler()}
                          className="cursor-pointer py-2.5 pr-4 select-none hover:text-slate-200"
                        >
                          {flexRender(h.column.columnDef.header, h.getContext())}
                        </th>
                      ))}
                    </tr>
                  ))}
                </thead>
                <tbody className="divide-y divide-slate-800/60">
                  {table.getRowModel().rows.map((row) => (
                    <tr
                      key={row.id}
                      onClick={() => {
                        setSelectedAlert(row.original);
                        setActiveTab("explorer");
                      }}
                      className="cursor-pointer transition-colors hover:bg-slate-800/50"
                    >
                      {row.getVisibleCells().map((cell) => (
                        <td key={cell.id} className="py-2.5 pr-4">
                          {flexRender(cell.column.columnDef.cell, cell.getContext())}
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            <div className="mt-4 flex items-center justify-between text-xs text-slate-400">
              <span>
                Page {table.getState().pagination.pageIndex + 1} of {table.getPageCount()} (
                {table.getFilteredRowModel().rows.length} rows)
              </span>
              <div className="flex gap-2">
                <Button
                  variant="outline"
                  size="sm"
                  onClick={() => table.previousPage()}
                  disabled={!table.getCanPreviousPage()}
                >
                  Previous
                </Button>
                <Button
                  variant="outline"
                  size="sm"
                  onClick={() => table.nextPage()}
                  disabled={!table.getCanNextPage()}
                >
                  Next
                </Button>
              </div>
            </div>
          </>
        )}
      </CardContent>
    </Card>
  );
}
