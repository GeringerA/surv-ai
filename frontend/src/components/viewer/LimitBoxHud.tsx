"use client";

import React, { useState } from "react";
import { Box, Crop, Eye, FolderPlus, Layers, Loader2, Network, RotateCcw, Sparkles, Wand2, X } from "lucide-react";
import { useShallow } from "zustand/react/shallow";

import { PillGroup, SliderRow, SmallBtn } from "@/components/ui/Mini";
import type { InterpMethod } from "@/lib/api";
import { formatLength } from "@/lib/units";
import { formatNumber } from "@/lib/utils";
import { useViewerStore } from "@/stores/viewerStore";

const INTERP_METHODS: { id: InterpMethod; label: string; tip: string }[] = [
  { id: "superres", label: "Super-Res", tip: "CUDA / NumPy planar surfels + edge-aware gap infill (Best overall)" },
  { id: "mls", label: "MLS", tip: "Moving Least Squares quadratic local surface smoothing & upsampling" },
  { id: "barycentric", label: "TIN Bary", tip: "Delaunay TIN barycentric triangle subdivision with RGB/intensity blend" },
  { id: "idw", label: "IDW Grid", tip: "Inverse-distance weighted uniform micro-grid fill" },
];

const FACTORS: { id: 2 | 4 | 8; label: string }[] = [
  { id: 2, label: "2×" },
  { id: 4, label: "4×" },
  { id: 8, label: "8×" },
];

export function LimitBoxHud() {
  const s = useViewerStore(
    useShallow((st) => ({
      activeTool: st.activeTool,
      limitBox: st.limitBox,
      displayUnit: st.displayUnit,
      meshLoading: st.meshLoading,
      meshError: st.meshError,
      detailLoading: st.detailLoading,
      detailError: st.detailError,
      detailEnabled: st.detailEnabled,
      detailCloudMeta: st.detailCloudMeta,
      clusterLoading: st.clusterLoading,
      savingLimitBoxTile: st.savingLimitBoxTile,
      setActiveTool: st.setActiveTool,
      updateLimitBoxZ: st.updateLimitBoxZ,
      clearLimitBox: st.clearLimitBox,
      inspectLimitBox3D: st.inspectLimitBox3D,
      generateSurfaceMesh: st.generateSurfaceMesh,
      runPointCloudClustering: st.runPointCloudClustering,
      saveLimitBoxAsTile: st.saveLimitBoxAsTile,
      loadLimitBoxFullRes: st.loadLimitBoxFullRes,
      toggleDetailEnabled: st.toggleDetailEnabled,
      interpMethod: st.interpMethod,
      interpFactor: st.interpFactor,
      interpMaxGapM: st.interpMaxGapM,
      interpEdgePreserve: st.interpEdgePreserve,
      interpLoading: st.interpLoading,
      interpError: st.interpError,
      interpMeta: st.interpMeta,
      showSynthesizedPoints: st.showSynthesizedPoints,
      setInterpConfig: st.setInterpConfig,
      runLimitBoxInterpolate: st.runLimitBoxInterpolate,
      resetLimitBoxToRaw: st.resetLimitBoxToRaw,
      toggleShowSynthesizedPoints: st.toggleShowSynthesizedPoints,
      setColorMode: st.setColorMode,
    }))
  );

  const [tileSavedMsg, setTileSavedMsg] = useState<string | null>(null);
  const [interpPanelOpen, setInterpPanelOpen] = useState(false);

  if (s.activeTool === "limit_box" && !s.limitBox) {
    return (
      <div className="pointer-events-none absolute top-3 left-1/2 z-20 -translate-x-1/2 rounded-sm border border-cyan-500/40 bg-[#0b0b0e]/95 px-3 py-1.5 font-mono text-[11px] text-cyan-300 shadow-lg">
        Drag a rectangle on the XY view (or hold <span className="font-bold text-white">Shift</span> and drag) to isolate a Limit Box region
      </div>
    );
  }
  if (!s.limitBox) return null;

  const w = s.limitBox.max[0] - s.limitBox.min[0];
  const h = s.limitBox.max[1] - s.limitBox.min[1];
  const canHd = (s.detailCloudMeta?.returnedCount ?? s.limitBox.pointCount) > 0;

  return (
    <div className="pointer-events-auto absolute top-3 left-1/2 z-20 flex -translate-x-1/2 flex-col items-center gap-1.5">
      <div className="flex flex-wrap items-center gap-2 rounded-sm border border-cyan-500/45 bg-[#0a0a0d]/95 px-3 py-1.5 font-mono text-[11px] text-zinc-200 shadow-2xl">
        <div className="flex items-center gap-1.5 text-cyan-300">
          <Crop className="h-3.5 w-3.5" />
          <span className="text-[10px] font-bold tracking-wider">LIMIT BOX</span>
        </div>
        <span className="text-zinc-400">
          {formatLength(w, s.displayUnit, 1)} × {formatLength(h, s.displayUnit, 1)}
        </span>
        <span className="text-zinc-600">|</span>
        <span className="font-semibold text-amber-400 tabular-nums">{formatNumber(s.limitBox.pointCount)} pts</span>

        {s.detailLoading && (
          <span className="flex items-center gap-1 rounded-sm border border-emerald-500/40 bg-emerald-500/15 px-1.5 py-0.5 text-[10px] text-emerald-300">
            <Loader2 className="h-3 w-3 animate-spin" /> Loading Full Res…
          </span>
        )}

        {!s.detailLoading && s.interpMeta && (
          <button
            type="button"
            onClick={() => setInterpPanelOpen((v) => !v)}
            className="rounded-sm border border-fuchsia-500/50 bg-fuchsia-500/20 px-1.5 py-0.5 text-[10px] font-semibold text-fuchsia-200"
            title="Click to configure Hyper-Zoom Super-Resolution"
          >
            {String(s.interpMeta.method).toUpperCase()} {s.interpMeta.factor}× ·{" "}
            {(s.interpMeta.synthesizedCount / 1000).toFixed(0)}K synth
          </button>
        )}

        {!s.detailLoading && !s.interpMeta && canHd && (
          <SmallBtn
            tone={s.detailEnabled ? "emerald" : "default"}
            active={s.detailEnabled}
            onClick={() => (s.detailCloudMeta ? s.toggleDetailEnabled() : void s.loadLimitBoxFullRes())}
            title="Toggle 100% Full Native .LAZ Resolution inside Limit Box"
          >
            {s.detailEnabled && s.detailCloudMeta
              ? `HD ${(s.detailCloudMeta.returnedCount / 1000).toFixed(0)}K/${(s.detailCloudMeta.rawCount / 1000).toFixed(0)}K`
              : "Load HD"}
          </SmallBtn>
        )}

        <div className="flex items-center gap-1 text-[10px] text-zinc-400">
          <span>Z:</span>
          <SmallBtn onClick={() => s.updateLimitBoxZ(s.limitBox!.min[2] - 0.5, s.limitBox!.max[2])}>-</SmallBtn>
          <span className="tabular-nums text-zinc-200">{formatLength(s.limitBox.min[2], s.displayUnit, 1)}</span>
          <SmallBtn onClick={() => s.updateLimitBoxZ(s.limitBox!.min[2] + 0.5, s.limitBox!.max[2])}>+</SmallBtn>
          <span className="text-zinc-600">..</span>
          <SmallBtn onClick={() => s.updateLimitBoxZ(s.limitBox!.min[2], s.limitBox!.max[2] - 0.5)}>-</SmallBtn>
          <span className="tabular-nums text-zinc-200">{formatLength(s.limitBox.max[2], s.displayUnit, 1)}</span>
          <SmallBtn onClick={() => s.updateLimitBoxZ(s.limitBox!.min[2], s.limitBox!.max[2] + 0.5)}>+</SmallBtn>
        </div>

        <div className="flex items-center gap-1 border-l border-[#222225] pl-2">
          <SmallBtn onClick={() => s.setActiveTool("limit_box")} title="Redraw limit box">
            <Crop className="h-3 w-3" /> Redraw
          </SmallBtn>
          <SmallBtn tone="cyan" onClick={() => s.inspectLimitBox3D()} title="Frame & inspect Limit Box in full 3D">
            <Box className="h-3 w-3" /> 3D View
          </SmallBtn>
          <SmallBtn tone="emerald" onClick={() => void s.generateSurfaceMesh({ mode: "open3d_3d", useLimitBox: true })} disabled={s.meshLoading}>
            {s.meshLoading ? <Loader2 className="h-3 w-3 animate-spin" /> : <Network className="h-3 w-3" />} 3D Mesh
          </SmallBtn>
          <SmallBtn
            onClick={() => setInterpPanelOpen((v) => !v)}
            className={interpPanelOpen ? "border-fuchsia-400 bg-fuchsia-500/25 text-fuchsia-100" : "border-fuchsia-500/40 bg-fuchsia-500/10 text-fuchsia-300"}
            title="Hyper-Zoom Surface Interpolation & Super-Resolution"
          >
            <Sparkles className="h-3 w-3" /> Super-Res
          </SmallBtn>
          <SmallBtn
            onClick={() =>
              void s.runPointCloudClustering({
                algorithm: "dbscan",
                sensitivity: 0.5,
                zWeight: 1.5,
                colorWeight: 0.35,
                intensityWeight: 0.3,
                excludeGround: true,
                minClusterSize: 25,
                useLimitBox: true,
              })
            }
            disabled={s.clusterLoading}
            className="border-violet-500/40 bg-violet-500/10 text-violet-300"
          >
            {s.clusterLoading ? <Loader2 className="h-3 w-3 animate-spin" /> : <Layers className="h-3 w-3" />} Cluster
          </SmallBtn>
          <SmallBtn
            tone="amber"
            disabled={s.savingLimitBoxTile}
            onClick={async () => {
              const saved = await s.saveLimitBoxAsTile();
              if (saved) {
                setTileSavedMsg(`Saved "${saved.name}" (${formatNumber(saved.point_count)} pts)`);
                setTimeout(() => setTileSavedMsg(null), 4000);
              }
            }}
          >
            <FolderPlus className="h-3 w-3" /> Save Tile
          </SmallBtn>
          <SmallBtn onClick={s.clearLimitBox}>
            <X className="h-3 w-3" /> Clear
          </SmallBtn>
        </div>

        {(s.meshError || s.detailError || s.interpError || tileSavedMsg) && (
          <div className="flex w-full items-center gap-3 border-t border-[#1e1e24] pt-1 text-[10px]">
            {s.meshError && <span className="text-rose-400">{s.meshError}</span>}
            {s.detailError && <span className="text-rose-400">{s.detailError}</span>}
            {s.interpError && <span className="text-rose-400">{s.interpError}</span>}
            {tileSavedMsg && <span className="text-emerald-400">{tileSavedMsg}</span>}
          </div>
        )}
      </div>

      {interpPanelOpen && (
        <div className="flex w-full max-w-3xl flex-col gap-2 rounded-sm border border-fuchsia-500/45 bg-[#0a0a0d]/95 p-3 font-mono text-[11px] text-zinc-200 shadow-2xl">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <Wand2 className="h-3.5 w-3.5 text-fuchsia-300" />
              <span className="text-[10px] font-bold tracking-wider text-fuchsia-200">HYPER-ZOOM SUPER-RESOLUTION</span>
              <PillGroup
                items={INTERP_METHODS}
                value={s.interpMethod}
                onChange={(m) => s.setInterpConfig({ method: m })}
                activeClass="bg-fuchsia-500/25 text-fuchsia-200 border border-fuchsia-500/50"
              />
            </div>
            <div className="flex items-center gap-1.5">
              <span className="text-[10px] text-zinc-400">DENSITY</span>
              <PillGroup
                items={FACTORS}
                value={s.interpFactor}
                onChange={(f) => s.setInterpConfig({ factor: f })}
                activeClass="bg-fuchsia-500/25 text-fuchsia-200 border border-fuchsia-500/50"
              />
            </div>
          </div>

          <div className="grid grid-cols-2 gap-4">
            <SliderRow
              label="MAX GAP BRIDGE"
              valueLabel={`${Math.round(s.interpMaxGapM * 100)} cm`}
              value={s.interpMaxGapM}
              min={0.05}
              max={0.6}
              step={0.01}
              accentClass="accent-fuchsia-400"
              onChange={(v) => s.setInterpConfig({ maxGapM: v })}
            />
            <SliderRow
              label="CRACK / EDGE PRESERVE"
              valueLabel={`${Math.round(s.interpEdgePreserve * 100)}%`}
              value={s.interpEdgePreserve}
              min={0}
              max={1}
              step={0.05}
              accentClass="accent-fuchsia-400"
              onChange={(v) => s.setInterpConfig({ edgePreserve: v })}
            />
          </div>

          <div className="flex flex-wrap items-center justify-between gap-2 border-t border-[#1e1e24] pt-2">
            <div className="text-[10px] text-zinc-400 tabular-nums">
              {s.interpMeta ? (
                <span>
                  <span className="font-semibold text-fuchsia-300">{s.interpMeta.engine.toUpperCase()}</span> ·{" "}
                  {formatNumber(s.interpMeta.originalCount)} raw +{" "}
                  <span className="text-emerald-300">{formatNumber(s.interpMeta.synthesizedCount)} synth</span> ·{" "}
                  {s.interpMeta.spacingBeforeMm.toFixed(1)}mm →{" "}
                  <span className="font-semibold text-white">{s.interpMeta.spacingAfterMm.toFixed(1)}mm</span> (
                  {s.interpMeta.durationSec.toFixed(2)}s)
                </span>
              ) : (
                "Synthesize micro-surface points inside the Limit Box while keeping raw points identifiable via Confidence QA."
              )}
            </div>
            <div className="flex items-center gap-1.5">
              {s.interpMeta && (
                <>
                  <SmallBtn onClick={s.toggleShowSynthesizedPoints} tone={s.showSynthesizedPoints ? "default" : "amber"} active={!s.showSynthesizedPoints}>
                    <Eye className="h-3 w-3" /> {s.showSynthesizedPoints ? "Showing Synth" : "Raw Only (A/B)"}
                  </SmallBtn>
                  <SmallBtn tone="cyan" onClick={() => s.setColorMode("confidence")}>
                    QA Conf
                  </SmallBtn>
                  <SmallBtn onClick={() => void s.resetLimitBoxToRaw()} disabled={s.interpLoading}>
                    <RotateCcw className="h-3 w-3" /> Reset Raw
                  </SmallBtn>
                </>
              )}
              <SmallBtn
                onClick={() => void s.runLimitBoxInterpolate()}
                disabled={s.interpLoading}
                className="border-fuchsia-400/70 bg-fuchsia-600/30 font-semibold text-fuchsia-100 hover:bg-fuchsia-600/45"
              >
                {s.interpLoading ? <Loader2 className="h-3 w-3 animate-spin" /> : <Sparkles className="h-3 w-3" />} Run Super-Res
              </SmallBtn>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
