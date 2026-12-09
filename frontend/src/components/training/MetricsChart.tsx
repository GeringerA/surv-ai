"use client";

import React from "react";
import { Bar, BarChart, CartesianGrid, Legend, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";

import { EpochRecord } from "@/lib/api";

const TIP_STYLE = { backgroundColor: "#0a0a0a", borderColor: "#323238", fontSize: "11px" };

export function MetricsChart({ history, perClassIou }: { history: EpochRecord[]; perClassIou?: Record<string, number> }) {
  const iouEntries = Object.entries(perClassIou || {}).map(([name, iou]) => ({ name, iou: Math.round(iou * 1000) / 10 }));

  const lineCards = [
    {
      title: "Training & Validation Loss",
      yDomain: undefined as [number, number] | undefined,
      lines: [
        { key: "train_loss", name: "Train Loss", color: "#d97706", width: 2 },
        { key: "val_loss", name: "Val Loss", color: "#e4e4e7", width: 1.8 },
      ],
    },
    {
      title: "Validation mIoU & Overall Accuracy",
      yDomain: [0, 1] as [number, number],
      lines: [
        { key: "val_miou", name: "Val mIoU", color: "#22c55e", width: 2 },
        { key: "val_acc", name: "Overall Acc", color: "#d97706", width: 1.8 },
      ],
    },
  ];

  return (
    <div className="grid gap-3 lg:grid-cols-2">
      {lineCards.map((card) => (
        <div key={card.title} className="rounded-sm border border-[#222225] bg-[#0a0a0a] p-4">
          <div className="mb-3 font-mono text-[10px] font-semibold uppercase tracking-wider text-zinc-400">{card.title}</div>
          <div className="h-56 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={history}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1f1f23" />
                <XAxis dataKey="epoch" stroke="#71717a" fontSize={10} />
                <YAxis domain={card.yDomain} stroke="#71717a" fontSize={10} />
                <Tooltip contentStyle={TIP_STYLE} />
                <Legend wrapperStyle={{ fontSize: "10px" }} />
                {card.lines.map((ln) => (
                  <Line key={ln.key} type="monotone" dataKey={ln.key} name={ln.name} stroke={ln.color} strokeWidth={ln.width} dot={false} />
                ))}
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>
      ))}

      {iouEntries.length > 0 && (
        <div className="rounded-sm border border-[#222225] bg-[#0a0a0a] p-4 lg:col-span-2">
          <div className="mb-3 font-mono text-[10px] font-semibold uppercase tracking-wider text-zinc-400">Per-Class IoU Breakdown (%)</div>
          <div className="h-56 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={iouEntries}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1f1f23" />
                <XAxis dataKey="name" stroke="#71717a" fontSize={10} />
                <YAxis domain={[0, 100]} stroke="#71717a" fontSize={10} />
                <Tooltip contentStyle={TIP_STYLE} />
                <Bar dataKey="iou" name="IoU %" fill="#d97706" radius={[1, 1, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      )}
    </div>
  );
}
