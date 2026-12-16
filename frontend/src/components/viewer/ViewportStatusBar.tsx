"use client";

import React from "react";
import { useShallow } from "zustand/react/shallow";

import { PillGroup } from "@/components/ui/Mini";
import { formatCoord, formatLength, UNIT_META } from "@/lib/units";
import { cn, formatNumber } from "@/lib/utils";
import { useDemoCadStore } from "@/stores/demoCadStore";
import { ColorMode, useViewerStore } from "@/stores/viewerStore";

const COLOR_MODES: { id: ColorMode; label: string }[] = [
  { id: "rgb", label: "RGB" },
  { id: "relief", label: "Relief" },
  { id: "classification", label: "Class" },
  { id: "elevation", label: "Elev" },
  { id: "intensity", label: "Int" },
  { id: "confidence", label: "Conf" },
  { id: "consensus", label: "QA" },
  { id: "clusters", label: "Clust" },
];

export function ViewportStatusBar() {
  const s = useViewerStore(
    useShallow((st) => ({
      activePointCloud: st.activePointCloud,
      cloudData: st.cloudData,
      colorMode: st.colorMode,
      setColorMode: st.setColorMode,
      pointSize: st.pointSize,
      setPointSize: st.setPointSize,
      clipZRange: st.clipZRange,
      setClipZRange: st.setClipZRange,
      cursorWorldPos: st.cursorWorldPos,
      fps: st.fps,
      displayUnit: st.displayUnit,
      orthoMode: st.orthoMode,
      toggleOrthoMode: st.toggleOrthoMode,
      osnapEnabled: st.osnapEnabled,
      toggleOsnapEnabled: st.toggleOsnapEnabled,
      cameraProjection: st.cameraProjection,
      toggleCameraProjection: st.toggleCameraProjection,
      navMode: st.navMode,
      toggleNavMode: st.toggleNavMode,
      coordMode: st.coordMode,
      toggleCoordMode: st.toggleCoordMode,
      hyperZoomSplat: st.hyperZoomSplat,
      toggleHyperZoomSplat: st.toggleHyperZoomSplat,
      crispPointMode: st.crispPointMode,
      toggleCrispPointMode: st.toggleCrispPointMode,
      cameraFov: st.cameraFov,
      setCameraFov: st.setCameraFov,
      streamHdAtPivot: st.streamHdAtPivot,
      detailLoading: st.detailLoading,
      crackContrast: st.crackContrast,
      setCrackContrast: st.setCrackContrast,
    }))
  );

  const d = useDemoCadStore(
    useShallow((st) => ({
      cadXrayMode: st.cadXrayMode,
      setCadXrayMode: st.setCadXrayMode,
      coordinateFrame: st.coordinateFrame,
      demoMode: st.demoMode,
    }))
  );

  const zMinBound = s.cloudData ? Math.floor(s.cloudData.minZ - 1) : -10;
  const zMaxBound = s.cloudData ? Math.ceil(s.cloudData.maxZ + 1) : 20;
  const offset = s.activePointCloud?.offset || [0, 0, 0];
  const uShort = UNIT_META[s.displayUnit].short;
  const rawCount = s.activePointCloud?.raw_point_count ?? 0;
  const pcCount = s.activePointCloud?.point_count ?? 0;

  const toggles = [
    { label: "ORTHO [F8]", active: s.orthoMode, onClick: s.toggleOrthoMode, cls: "border-amber-600 bg-amber-600 text-black", tip: "Toggle Ortho Mode (F8): constrain horizontal segments to 90° N/S or E/W" },
    { label: "OSNAP [F3]", active: s.osnapEnabled, onClick: s.toggleOsnapEnabled, cls: "border-amber-600/70 bg-amber-600/20 text-amber-400", tip: "Toggle Object Snap (F3): snap to CAD Endpoints & Midpoints" },
    { label: s.cameraProjection === "orthographic" ? "PARALLEL" : "PERSP", active: s.cameraProjection === "orthographic", onClick: s.toggleCameraProjection, cls: "border-amber-600/70 bg-amber-600/20 text-amber-400", tip: "Toggle Parallel (Orthographic) vs Perspective projection" },
    {
      label: "X-RAY",
      active: d.cadXrayMode,
      onClick: () => d.setCadXrayMode(!d.cadXrayMode),
      cls: "border-emerald-500/70 bg-emerald-500/20 text-emerald-300",
      tip: "CAD X-Ray Breaklines: draw vector polylines crisp on top of dense point clouds",
    },
    {
      label: s.navMode === "walk" ? "IVION WALK" : "CYCLONE",
      active: s.navMode === "walk",
      onClick: s.toggleNavMode,
      cls: "border-cyan-500/70 bg-cyan-500/20 text-cyan-300",
      tip:
        s.navMode === "orbit"
          ? "One-Handed 3D Pivot Orbit — LMB: Rotate around pivot | Dbl-Click: Set pivot to cursor | RMB: Translate pivot | Wheel: Zoom to cursor | WASD+Q/Z: Fly"
          : "IVION First-Person — LMB: Look around 360° | RMB/MMB: Grab-Pan | Wheel: Walk toward cursor | WASD+Q/Z: Walk (Shift fast, Alt slow)",
    },
  ];

  return (
    <div className="no-scrollbar flex h-8 shrink-0 items-center justify-between gap-3 overflow-x-auto border-t border-[#222225] bg-[#0a0a0a] px-3 text-xs text-zinc-400">
      <div className="flex shrink-0 items-center gap-3 font-mono text-[11px] tabular-nums">
        <span
          className="text-zinc-200"
          title={rawCount > pcCount ? `Viewport decimated from ${formatNumber(rawCount)} raw points in source file` : undefined}
        >
          {s.activePointCloud ? (rawCount > pcCount ? `${formatNumber(pcCount)} / ${formatNumber(rawCount)} pts` : `${formatNumber(pcCount)} pts`) : "0 pts"}
        </span>
        <span className="text-emerald-400">{s.fps} FPS</span>
        <span className="hidden rounded-sm border border-[#222225] bg-[#111113] px-1.5 py-0.5 text-[10px] text-cyan-300 xl:inline-block" title="Coordinate reference frame (ADR-002)">
          Local SLAM ({uShort}) {d.demoMode ? "· Demo" : ""}
        </span>
        <button
          type="button"
          onClick={s.toggleCoordMode}
          title="Click to toggle Project Coordinates (N / E / EL) vs Local XYZ"
          className="hidden rounded-sm border border-[#222225] bg-[#111113] px-2 py-0.5 text-[10px] text-zinc-300 hover:border-amber-600/50 md:inline-block"
        >
          {s.cursorWorldPos
            ? s.coordMode === "project"
              ? `N ${formatCoord(s.cursorWorldPos[1] + offset[1], s.displayUnit, 2)}  E ${formatCoord(s.cursorWorldPos[0] + offset[0], s.displayUnit, 2)}  EL ${formatCoord(s.cursorWorldPos[2] + offset[2], s.displayUnit, 2)} ${uShort}`
              : `X ${formatCoord(s.cursorWorldPos[0], s.displayUnit, 2)}  Y ${formatCoord(s.cursorWorldPos[1], s.displayUnit, 2)}  Z ${formatCoord(s.cursorWorldPos[2], s.displayUnit, 2)} ${uShort}`
            : s.coordMode === "project"
            ? "N / E / EL (hover)"
            : "Local X / Y / Z"}
        </button>

        <div className="hidden items-center gap-1 sm:flex">
          {toggles.map((t) => (
            <button
              key={t.label}
              type="button"
              onClick={t.onClick}
              title={t.tip}
              className={cn(
                "rounded-sm border px-1.5 py-0.5 text-[10px] font-semibold transition-colors",
                t.active ? t.cls : "border-[#222225] bg-[#111113] text-zinc-400 hover:text-zinc-200"
              )}
            >
              {t.label}
            </button>
          ))}
          {rawCount > pcCount && (
            <button
              type="button"
              onClick={() => s.streamHdAtPivot(5.0)}
              disabled={s.detailLoading}
              title="Stream 100% raw native .LAZ density in a 10m × 10m Limit Box around your current 3D focus point"
              className={cn(
                "rounded-sm border border-emerald-600/60 bg-emerald-600/15 px-1.5 py-0.5 text-[10px] font-semibold text-emerald-300 transition-colors hover:bg-emerald-600/25",
                s.detailLoading && "animate-pulse bg-emerald-500/20"
              )}
            >
              {s.detailLoading ? "HD..." : "HD Here"}
            </button>
          )}
          {s.cameraProjection === "perspective" && s.cameraFov < 49.5 && (
            <button
              type="button"
              onClick={() => s.setCameraFov(50)}
              title="Optical telephoto zoom (Ctrl+Wheel). Click to reset to 1.0× (50° FOV)"
              className="rounded-sm border border-cyan-500/60 bg-cyan-500/15 px-1.5 py-0.5 text-[10px] font-semibold text-cyan-300 hover:bg-cyan-500/25"
            >
              {(50 / Math.max(3, s.cameraFov)).toFixed(1)}× ({s.cameraFov.toFixed(0)}°)
            </button>
          )}
        </div>
      </div>

      <div className="flex shrink-0 items-center gap-4">
        <PillGroup items={COLOR_MODES} value={s.colorMode} onChange={s.setColorMode} />

        <div className="hidden items-center gap-2 font-mono text-[10px] lg:flex">
          <span className="text-zinc-500">SIZE</span>
          <input type="range" min={0.5} max={8.0} step={0.1} value={s.pointSize} onChange={(e) => s.setPointSize(parseFloat(e.target.value))} className="w-16 accent-amber-600" />
          <button
            type="button"
            onClick={s.toggleCrispPointMode}
            title="CloudCompare Crisp Pixel Mode: keep points sharp 1–3px dots at any macro zoom distance (click to toggle)"
            className={cn(
              "rounded-sm border px-1.5 py-0.5 text-[10px] font-semibold transition-colors",
              s.crispPointMode && !s.hyperZoomSplat ? "border-cyan-500/70 bg-cyan-500/20 text-cyan-300" : "border-[#222225] bg-[#111113] text-zinc-400 hover:text-zinc-200"
            )}
          >
            CRISP
          </button>
          <button
            type="button"
            onClick={s.toggleHyperZoomSplat}
            title="Hyper-Zoom Splat Fill: adaptively expand point splats at close range to close pinholes"
            className={cn(
              "rounded-sm border px-1.5 py-0.5 text-[10px] font-semibold transition-colors",
              s.hyperZoomSplat ? "border-amber-500 bg-amber-500/20 text-amber-300" : "border-[#222225] bg-[#111113] text-zinc-400 hover:text-zinc-200"
            )}
          >
            SPLAT
          </button>
          <span className="text-zinc-500" title="Crack Micro-Contrast: boost luminance & intensity relief for hairline cracks">
            CRACK
          </span>
          <input
            type="range"
            min={0.0}
            max={1.0}
            step={0.05}
            value={s.crackContrast}
            onChange={(e) => s.setCrackContrast(parseFloat(e.target.value))}
            title="Crack Micro-Contrast: boost luminance & intensity relief for hairline cracks"
            className="w-14 accent-amber-600"
          />
        </div>

        <div className="hidden items-center gap-2 font-mono text-[10px] tabular-nums xl:flex">
          <span className="text-zinc-500">Z ≤ {formatLength(s.clipZRange[1], s.displayUnit, 1)}</span>
          <input
            type="range"
            min={zMinBound}
            max={zMaxBound}
            step={0.5}
            value={s.clipZRange[1]}
            onChange={(e) => s.setClipZRange([s.clipZRange[0], parseFloat(e.target.value)])}
            className="w-20 accent-amber-600"
          />
        </div>
      </div>
    </div>
  );
}
