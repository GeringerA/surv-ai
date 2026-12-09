"use client";

import React from "react";
import { cn } from "@/lib/utils";

export function PanelSection({
  title,
  right,
  children,
  className,
}: {
  title: React.ReactNode;
  right?: React.ReactNode;
  children: React.ReactNode;
  className?: string;
}) {
  return (
    <div className={cn("rounded-sm border border-[#222225] bg-[#111113] p-2.5", className)}>
      <div className="mb-2 flex items-center justify-between font-mono text-[10px] font-semibold uppercase tracking-wider text-zinc-400">
        <span>{title}</span>
        {right}
      </div>
      {children}
    </div>
  );
}

export function SliderRow({
  label,
  valueLabel,
  value,
  min,
  max,
  step,
  onChange,
  title,
  accentClass = "accent-amber-600",
}: {
  label: string;
  valueLabel: React.ReactNode;
  value: number;
  min: number;
  max: number;
  step: number;
  onChange: (v: number) => void;
  title?: string;
  accentClass?: string;
}) {
  return (
    <div title={title}>
      <div className="mb-0.5 flex items-center justify-between font-mono text-[10px] text-zinc-400">
        <span>{label}</span>
        <span className="tabular-nums text-amber-400">{valueLabel}</span>
      </div>
      <input
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(e) => onChange(parseFloat(e.target.value))}
        className={cn("w-full", accentClass)}
      />
    </div>
  );
}

export function PillGroup<T extends string | number>({
  items,
  value,
  onChange,
  activeClass = "bg-amber-600 text-black font-semibold",
  className,
}: {
  items: { id: T; label: string; tip?: string }[];
  value: T;
  onChange: (v: T) => void;
  activeClass?: string;
  className?: string;
}) {
  return (
    <div className={cn("flex items-center gap-0.5 rounded-sm border border-[#222225] bg-black p-0.5", className)}>
      {items.map((item) => (
        <button
          key={String(item.id)}
          type="button"
          title={item.tip}
          onClick={() => onChange(item.id)}
          className={cn(
            "rounded-sm px-1.5 py-0.5 font-mono text-[10px] transition-colors",
            value === item.id ? activeClass : "text-zinc-400 hover:text-zinc-100"
          )}
        >
          {item.label}
        </button>
      ))}
    </div>
  );
}

export function StatRow({
  label,
  value,
  valueClass = "text-zinc-200",
}: {
  label: string;
  value: React.ReactNode;
  valueClass?: string;
}) {
  return (
    <div className="flex items-center justify-between font-mono text-[10px]">
      <span className="text-zinc-500">{label}</span>
      <span className={cn("tabular-nums", valueClass)}>{value}</span>
    </div>
  );
}

export function SmallBtn({
  active,
  tone = "default",
  className,
  children,
  ...rest
}: React.ButtonHTMLAttributes<HTMLButtonElement> & {
  active?: boolean;
  tone?: "default" | "amber" | "cyan" | "emerald" | "rose";
}) {
  const toneCls =
    active && tone === "cyan"
      ? "border-cyan-500/70 bg-cyan-500/20 text-cyan-200"
      : active && tone === "emerald"
      ? "border-emerald-500/70 bg-emerald-500/20 text-emerald-200"
      : active && tone === "rose"
      ? "border-rose-500/70 bg-rose-500/20 text-rose-200"
      : active
      ? "border-amber-500/70 bg-amber-600/20 text-amber-300"
      : "border-[#2a2a32] bg-[#141418] text-zinc-300 hover:border-zinc-500 hover:text-zinc-100";

  return (
    <button
      type="button"
      {...rest}
      className={cn(
        "inline-flex items-center justify-center gap-1 rounded-sm border px-2 py-0.5 font-mono text-[10px] font-medium transition-colors disabled:opacity-40",
        toneCls,
        className
      )}
    >
      {children}
    </button>
  );
}
