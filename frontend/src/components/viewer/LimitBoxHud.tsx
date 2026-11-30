"use client";

import React from "react";
import { Box, Crop, Loader2, RotateCcw, Sparkles, X } from "lucide-react";

import { formatLength } from "@/lib/units";
import { formatNumber } from "@/lib/utils";
import { useViewerStore } from "@/stores/viewerStore";

export function LimitBoxHud() {
  const activeTool = useViewerStore((s) => s.activeTool);
  const limitBox = useViewerStore((s) => s.limitBox);
  const displayUnit = useViewerStore((s) => s.displayUnit);
  const meshLoading = useViewerStore((s) => s.meshLoading);
  const meshError = useViewerStore((s) => s.meshError);
  const setActiveTool = useViewerStore((s) => s.setActiveTool);
  const updateLimitBoxZ = useViewerStore((s) => s.updateLimitBoxZ);
  const clearLimitBox = useViewerStore((s) => s.clearLimitBox);
  const inspectLimitBox3D = useViewerStore((s) => s.inspectLimitBox3D);
  const generateSurfaceMesh = useViewerStore((s) => s.generateSurfaceMesh);

  if (activeTool === "limit_box") {
    return (
      <div className="pointer-events-auto absolute top-3 left-1/2 z-30 flex -translate-x-1/2 items-center gap-2.5 rounded-sm border border-amber-500/70 bg-[#0a0a0a]/95 px-3 py-1.5 font-mono text-[11px] text-amber-300 shadow-lg">
        <Crop className="h-3.5 w-3.5 text-amber-400" />
        <span>
          <span className="font-semibold text-amber-400">LIMIT BOX</span> • Drag rectangle to reveal point cloud inside region • Esc to cancel
        </span>
        <button
          onClick={() => setActiveTool("orbit")}
          className="ml-1 rounded-sm border border-[#323238] bg-[#141416] px-2 py-0.5 text-[10px] text-zinc-300 hover:bg-[#1f1f23]"
        >
          Cancel
        </button>
      </div>
    );
  }

  if (!limitBox?.enabled) return null;

  const w = limitBox.max[0] - limitBox.min[0];
  const h = limitBox.max[1] - limitBox.min[1];
  const minZ = limitBox.min[2];
  const maxZ = limitBox.max[2];

  return (
    <div className="pointer-events-auto absolute top-3 left-1/2 z-30 flex -translate-x-1/2 items-center gap-2 rounded-sm border border-cyan-500/50 bg-[#0a0a0a]/95 px-2.5 py-1.5 font-mono text-[10px] text-zinc-200 shadow-lg">
      <span className="rounded-sm border border-cyan-500/40 bg-cyan-500/15 px-1.5 py-0.5 font-semibold text-cyan-300">
        LIMIT BOX
      </span>
      <span className="tabular-nums text-zinc-300">
        {formatLength(w, displayUnit, 1)} × {formatLength(h, displayUnit, 1)}
      </span>
      <span className="text-zinc-600">|</span>
      <span className="tabular-nums text-amber-400">
        {formatNumber(limitBox.pointCount)} pts
      </span>
      <span className="text-zinc-600">|</span>

      {/* Compact Z Min / Z Max Slice Steppers */}
      <div className="flex items-center gap-1 tabular-nums">
        <span className="text-zinc-500">Z:</span>
        <button
          onClick={() => updateLimitBoxZ(minZ - 0.5, maxZ)}
          title="Lower bottom Z clip by 0.5m"
          className="rounded-sm border border-[#323238] bg-[#141416] px-1 text-zinc-300 hover:border-cyan-500/50"
        >
          -
        </button>
        <span className="min-w-[44px] text-center text-zinc-200">
          {formatLength(minZ, displayUnit, 1)}
        </span>
        <button
          onClick={() => updateLimitBoxZ(minZ + 0.5, maxZ)}
          title="Raise bottom Z clip by 0.5m"
          className="rounded-sm border border-[#323238] bg-[#141416] px-1 text-zinc-300 hover:border-cyan-500/50"
        >
          +
        </button>
        <span className="text-zinc-500">..</span>
        <button
          onClick={() => updateLimitBoxZ(minZ, maxZ - 0.5)}
          title="Lower top Z clip by 0.5m"
          className="rounded-sm border border-[#323238] bg-[#141416] px-1 text-zinc-300 hover:border-cyan-500/50"
        >
          -
        </button>
        <span className="min-w-[44px] text-center text-zinc-200">
          {formatLength(maxZ, displayUnit, 1)}
        </span>
        <button
          onClick={() => updateLimitBoxZ(minZ, maxZ + 0.5)}
          title="Raise top Z clip by 0.5m"
          className="rounded-sm border border-[#323238] bg-[#141416] px-1 text-zinc-300 hover:border-cyan-500/50"
        >
          +
        </button>
      </div>

      <span className="text-zinc-600">|</span>

      <button
        onClick={() => setActiveTool("limit_box")}
        title="Draw a new Limit Box region (X)"
        className="flex items-center gap-1 rounded-sm border border-[#323238] bg-[#141416] px-2 py-0.5 text-zinc-200 hover:border-amber-500/60 hover:text-amber-300"
      >
        <RotateCcw className="h-3 w-3" /> Redraw
      </button>
      <button
        onClick={inspectLimitBox3D}
        title="Switch to 3D Perspective framed on this Limit Box"
        className="flex items-center gap-1 rounded-sm border border-cyan-500/50 bg-cyan-500/15 px-2 py-0.5 font-semibold text-cyan-300 hover:bg-cyan-500/25"
      >
        <Box className="h-3 w-3" /> 3D View
      </button>
      <button
        onClick={() => void generateSurfaceMesh({ mode: "open3d_3d", useLimitBox: true })}
        disabled={meshLoading}
        title="Reconstruct a solid high-res 3D Open3D Poisson mesh inside this Limit Box"
        className="flex items-center gap-1 rounded-sm border border-emerald-500/60 bg-emerald-500/15 px-2 py-0.5 font-semibold text-emerald-300 hover:bg-emerald-500/25 disabled:opacity-40"
      >
        {meshLoading ? <Loader2 className="h-3 w-3 animate-spin" /> : <Sparkles className="h-3 w-3" />}
        <span>{meshLoading ? "Meshing..." : "3D Mesh"}</span>
      </button>
      <button
        onClick={clearLimitBox}
        title="Clear Limit Box (Shift+X)"
        className="flex items-center gap-0.5 rounded-sm border border-[#323238] bg-[#141416] px-1.5 py-0.5 text-zinc-400 hover:border-rose-500/50 hover:text-rose-300"
      >
        <X className="h-3 w-3" /> Clear
      </button>
      {meshError && (
        <span className="max-w-[200px] truncate text-rose-400" title={meshError}>
          {meshError}
        </span>
      )}
    </div>
  );
}
