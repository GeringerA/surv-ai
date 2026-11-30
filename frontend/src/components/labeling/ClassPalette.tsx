"use client";

import React, { useMemo } from "react";
import { Eraser, Eye, EyeOff, Magnet, Paintbrush, RotateCcw, Route, SquareDashedBottom } from "lucide-react";

import { CLASS_DEFINITIONS } from "@/lib/classes";
import { formatLength } from "@/lib/units";
import { cn, formatNumber } from "@/lib/utils";
import { useLabelStore } from "@/stores/labelStore";
import { useViewerStore } from "@/stores/viewerStore";

export function ClassPalette() {
  const cloudData = useViewerStore((s) => s.cloudData);
  const labelRevision = useViewerStore((s) => s.labelRevision);
  const visibleClasses = useViewerStore((s) => s.visibleClasses);
  const toggleClassVisibility = useViewerStore((s) => s.toggleClassVisibility);
  const displayUnit = useViewerStore((s) => s.displayUnit);

  const activeClass = useLabelStore((s) => s.activeClass);
  const setActiveClass = useLabelStore((s) => s.setActiveClass);
  const brushRadius = useLabelStore((s) => s.brushRadius);
  const setBrushRadius = useLabelStore((s) => s.setBrushRadius);
  const brushMode = useLabelStore((s) => s.brushMode);
  const setBrushMode = useLabelStore((s) => s.setBrushMode);
  const snapToClass = useLabelStore((s) => s.snapToClass);
  const setSnapToClass = useLabelStore((s) => s.setSnapToClass);
  const orthoSnapEnabled = useLabelStore((s) => s.orthoSnapEnabled);
  const setOrthoSnapEnabled = useLabelStore((s) => s.setOrthoSnapEnabled);
  const autoTraceEnabled = useLabelStore((s) => s.autoTraceEnabled);
  const setAutoTraceEnabled = useLabelStore((s) => s.setAutoTraceEnabled);
  const clearAllLabels = useLabelStore((s) => s.clearAllLabels);
  const savingLabels = useLabelStore((s) => s.savingLabels);

  const counts = useMemo(() => {
    const out = new Int32Array(CLASS_DEFINITIONS.length);
    if (!cloudData) return out;
    const cls = cloudData.classification;
    for (let i = 0; i < cls.length; i++) {
      if (cls[i] < out.length) out[cls[i]]++;
    }
    return out;
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [cloudData, labelRevision]);

  return (
    <div className="flex h-full w-60 shrink-0 flex-col border-r border-[#222225] bg-[#0a0a0a] text-zinc-200">
      <div className="flex items-center justify-between border-b border-[#222225] px-3 py-2">
        <span className="font-mono text-[10px] font-semibold uppercase tracking-wider text-zinc-400">
          ASPRS Classes
        </span>
        <button
          onClick={() => void clearAllLabels()}
          disabled={!cloudData || savingLabels}
          title="Reset all point labels to Unclassified (0) to label raw scan from scratch (Ctrl+Z undoes)"
          className="flex items-center gap-1 rounded-sm border border-[#2e2e33] bg-[#141416] px-1.5 py-0.5 font-mono text-[10px] text-zinc-300 hover:border-amber-600/60 hover:text-amber-400 disabled:opacity-40"
        >
          <RotateCcw className="h-2.5 w-2.5" /> Raw
        </button>
      </div>

      <div className="flex-1 space-y-0.5 overflow-y-auto p-1.5">
        {CLASS_DEFINITIONS.map((c) => {
          const selected = activeClass === c.id;
          const visible = visibleClasses[c.id] !== false;
          return (
            <div
              key={c.id}
              onClick={() => setActiveClass(c.id)}
              className={cn(
                "flex cursor-pointer items-center justify-between rounded-sm border px-2 py-1 text-xs transition-colors",
                selected
                  ? "border-amber-600/60 bg-amber-600/15 text-zinc-100"
                  : "border-transparent text-zinc-300 hover:border-[#222225] hover:bg-[#141416]"
              )}
            >
              <div className="flex min-w-0 items-center gap-2">
                <span
                  className="h-2.5 w-2.5 shrink-0 rounded-[1px] ring-1 ring-white/20"
                  style={{ backgroundColor: c.hexColor }}
                />
                <span className="truncate text-[11px] font-medium">{c.name}</span>
              </div>
              <div className="flex items-center gap-1.5">
                <span className="font-mono text-[10px] tabular-nums text-zinc-500">
                  {formatNumber(counts[c.id] || 0)}
                </span>
                <span className="rounded-sm bg-[#141416] px-1 font-mono text-[9px] text-zinc-500">
                  {c.shortcut}
                </span>
                <button
                  type="button"
                  onClick={(e) => {
                    e.stopPropagation();
                    toggleClassVisibility(c.id);
                  }}
                  className="text-zinc-500 hover:text-zinc-200"
                  title={visible ? "Hide class" : "Show class"}
                >
                  {visible ? <Eye className="h-3 w-3" /> : <EyeOff className="h-3 w-3 text-zinc-700" />}
                </button>
              </div>
            </div>
          );
        })}
      </div>

      {/* Brush & Smart Snapping Controls */}
      <div className="space-y-3 border-t border-[#222225] p-3">
        <div>
          <div className="mb-1 flex items-center justify-between font-mono text-[10px] text-zinc-400">
            <span>3D BRUSH RADIUS</span>
            <span className="text-amber-400 tabular-nums">{formatLength(brushRadius, displayUnit, 1)}</span>
          </div>
          <input
            type="range"
            min={0.3}
            max={6.0}
            step={0.1}
            value={brushRadius}
            onChange={(e) => setBrushRadius(parseFloat(e.target.value))}
            className="w-full accent-amber-600"
          />
          <div className="mt-1.5 grid grid-cols-2 gap-1">
            <button
              onClick={() => setBrushMode("paint")}
              className={cn(
                "flex items-center justify-center gap-1 rounded-sm border py-1 font-mono text-[10px] font-medium",
                brushMode === "paint"
                  ? "border-amber-600/60 bg-amber-600/20 text-amber-400"
                  : "border-[#222225] bg-[#111113] text-zinc-400"
              )}
            >
              <Paintbrush className="h-3 w-3" /> Paint
            </button>
            <button
              onClick={() => setBrushMode("erase")}
              className={cn(
                "flex items-center justify-center gap-1 rounded-sm border py-1 font-mono text-[10px] font-medium",
                brushMode === "erase"
                  ? "border-rose-500/60 bg-rose-500/15 text-rose-300"
                  : "border-[#222225] bg-[#111113] text-zinc-400"
              )}
            >
              <Eraser className="h-3 w-3" /> Erase
            </button>
          </div>
        </div>

        <div className="space-y-1.5 border-t border-[#222225] pt-2.5">
          <div className="font-mono text-[10px] font-semibold uppercase tracking-wider text-zinc-500">
            Snapping
          </div>
          <label className="flex cursor-pointer items-center justify-between text-[11px] text-zinc-300">
            <span className="flex items-center gap-1.5">
              <Magnet className="h-3 w-3 text-amber-500" /> KD-Tree Class Snap
            </span>
            <input
              type="checkbox"
              checked={snapToClass}
              onChange={(e) => setSnapToClass(e.target.checked)}
              className="accent-amber-600"
            />
          </label>
          <label className="flex cursor-pointer items-center justify-between text-[11px] text-zinc-300">
            <span className="flex items-center gap-1.5">
              <SquareDashedBottom className="h-3 w-3 text-amber-500" /> 90° Building Corners
            </span>
            <input
              type="checkbox"
              checked={orthoSnapEnabled}
              onChange={(e) => setOrthoSnapEnabled(e.target.checked)}
              className="accent-amber-600"
            />
          </label>
          <label className="flex cursor-pointer items-center justify-between text-[11px] text-zinc-300">
            <span className="flex items-center gap-1.5">
              <Route className="h-3 w-3 text-emerald-400" /> Auto-Trace Path
            </span>
            <input
              type="checkbox"
              checked={autoTraceEnabled}
              onChange={(e) => setAutoTraceEnabled(e.target.checked)}
              className="accent-amber-600"
            />
          </label>
        </div>
      </div>
    </div>
  );
}
