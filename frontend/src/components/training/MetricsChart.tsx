"use client";

import React from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { EpochRecord } from "@/lib/api";

interface MetricsChartProps {
  history: EpochRecord[];
  perClassIou?: Record<string, number>;
}

export function MetricsChart({ history, perClassIou }: MetricsChartProps) {
  const iouEntries = Object.entries(perClassIou || {}).map(([name, iou]) => ({
    name,
    iou: Math.round(iou * 1000) / 10,
  }));

  return (
    <div className="grid gap-3 lg:grid-cols-2">
      {/* Loss Curve */}
      <div className="rounded-sm border border-[#222225] bg-[#0a0a0a] p-4">
        <div className="mb-3 font-mono text-[10px] font-semibold uppercase tracking-wider text-zinc-400">
          Training &amp; Validation Loss
        </div>
        <div className="h-56 w-full">
          <ResponsiveContainer width="100%" height="100%">
            <LineChart data={history}>
              <CartesianGrid strokeDasharray="3 3" stroke="#1f1f23" />
              <XAxis dataKey="epoch" stroke="#71717a" fontSize={10} />
              <YAxis stroke="#71717a" fontSize={10} />
              <Tooltip
                contentStyle={{
                  backgroundColor: "#0a0a0a",
                  borderColor: "#323238",
                  fontSize: "11px",
                }}
              />
              <Legend wrapperStyle={{ fontSize: "10px" }} />
              <Line
                type="monotone"
                dataKey="train_loss"
                name="Train Loss"
                stroke="#d97706"
                strokeWidth={2}
                dot={false}
              />
              <Line
                type="monotone"
                dataKey="val_loss"
                name="Val Loss"
                stroke="#e4e4e7"
                strokeWidth={1.8}
                dot={false}
              />
            </LineChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* mIoU & Accuracy Curve */}
      <div className="rounded-sm border border-[#222225] bg-[#0a0a0a] p-4">
        <div className="mb-3 font-mono text-[10px] font-semibold uppercase tracking-wider text-zinc-400">
          Validation mIoU &amp; Overall Accuracy
        </div>
        <div className="h-56 w-full">
          <ResponsiveContainer width="100%" height="100%">
            <LineChart data={history}>
              <CartesianGrid strokeDasharray="3 3" stroke="#1f1f23" />
              <XAxis dataKey="epoch" stroke="#71717a" fontSize={10} />
              <YAxis domain={[0, 1]} stroke="#71717a" fontSize={10} />
              <Tooltip
                contentStyle={{
                  backgroundColor: "#0a0a0a",
                  borderColor: "#323238",
                  fontSize: "11px",
                }}
              />
              <Legend wrapperStyle={{ fontSize: "10px" }} />
              <Line
                type="monotone"
                dataKey="val_miou"
                name="Val mIoU"
                stroke="#22c55e"
                strokeWidth={2}
                dot={false}
              />
              <Line
                type="monotone"
                dataKey="val_acc"
                name="Overall Acc"
                stroke="#d97706"
                strokeWidth={1.8}
                dot={false}
              />
            </LineChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* Per-Class IoU */}
      {iouEntries.length > 0 && (
        <div className="rounded-sm border border-[#222225] bg-[#0a0a0a] p-4 lg:col-span-2">
          <div className="mb-3 font-mono text-[10px] font-semibold uppercase tracking-wider text-zinc-400">
            Per-Class IoU Breakdown (%)
          </div>
          <div className="h-56 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={iouEntries}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1f1f23" />
                <XAxis dataKey="name" stroke="#71717a" fontSize={10} />
                <YAxis domain={[0, 100]} stroke="#71717a" fontSize={10} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: "#0a0a0a",
                    borderColor: "#323238",
                    fontSize: "11px",
                  }}
                />
                <Bar dataKey="iou" name="IoU %" fill="#d97706" radius={[1, 1, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      )}
    </div>
  );
}
