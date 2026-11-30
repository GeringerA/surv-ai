"use client";

import React from "react";
import { formatCoord, formatLength, UNIT_META } from "@/lib/units";
import { cn, formatNumber } from "@/lib/utils";
import { ColorMode, useViewerStore } from "@/stores/viewerStore";

const COLOR_MODES: { id: ColorMode; label: string }[] = [
  { id: "rgb", label: "RGB" },
  { id: "classification", label: "Class" },
  { id: "elevation", label: "Elev" },
  { id: "intensity", label: "Int" },
  { id: "confidence", label: "Conf" },
  { id: "consensus", label: "QA" },
];

export function ViewportStatusBar() {
  const activePointCloud = useViewerStore((s) => s.activePointCloud);
  const cloudData = useViewerStore((s) => s.cloudData);
  const colorMode = useViewerStore((s) => s.colorMode);
  const setColorMode = useViewerStore((s) => s.setColorMode);
  const pointSize = useViewerStore((s) => s.pointSize);
  const setPointSize = useViewerStore((s) => s.setPointSize);
  const clipZRange = useViewerStore((s) => s.clipZRange);
  const setClipZRange = useViewerStore((s) => s.setClipZRange);
  const cursorWorldPos = useViewerStore((s) => s.cursorWorldPos);
  const fps = useViewerStore((s) => s.fps);
  const displayUnit = useViewerStore((s) => s.displayUnit);
  const orthoMode = useViewerStore((s) => s.orthoMode);
  const toggleOrthoMode = useViewerStore((s) => s.toggleOrthoMode);
  const osnapEnabled = useViewerStore((s) => s.osnapEnabled);
  const toggleOsnapEnabled = useViewerStore((s) => s.toggleOsnapEnabled);
  const cameraProjection = useViewerStore((s) => s.cameraProjection);
  const toggleCameraProjection = useViewerStore((s) => s.toggleCameraProjection);
  const coordMode = useViewerStore((s) => s.coordMode);
  const toggleCoordMode = useViewerStore((s) => s.toggleCoordMode);

  const zMinBound = cloudData ? Math.floor(cloudData.minZ - 1) : -10;
  const zMaxBound = cloudData ? Math.ceil(cloudData.maxZ + 1) : 20;
  const offset = activePointCloud?.offset || [0, 0, 0];
  const uShort = UNIT_META[displayUnit].short;

  return (
    <div className="flex h-8 shrink-0 items-center justify-between border-t border-[#222225] bg-[#0a0a0a] px-3 text-xs text-zinc-400">
      <div className="flex items-center gap-3 font-mono text-[11px] tabular-nums">
        <span
          className="text-zinc-200"
          title={
            activePointCloud?.raw_point_count &&
            activePointCloud.raw_point_count > activePointCloud.point_count
              ? `Viewport decimated from ${formatNumber(activePointCloud.raw_point_count)} raw points in source file`
              : undefined
          }
        >
          {activePointCloud
            ? activePointCloud.raw_point_count &&
              activePointCloud.raw_point_count > activePointCloud.point_count
              ? `${formatNumber(activePointCloud.point_count)} / ${formatNumber(activePointCloud.raw_point_count)} pts`
              : `${formatNumber(activePointCloud.point_count)} pts`
            : "0 pts"}
        </span>
        <span className="text-emerald-400">{fps} FPS</span>
        <button
          type="button"
          onClick={toggleCoordMode}
          title="Click to toggle Project Coordinates (N / E / EL) vs Local XYZ"
          className="hidden rounded-sm border border-[#222225] bg-[#111113] px-2 py-0.5 text-[10px] text-zinc-300 hover:border-amber-600/50 md:inline-block"
        >
          {cursorWorldPos
            ? coordMode === "project"
              ? `N ${formatCoord(cursorWorldPos[1] + offset[1], displayUnit, 2)}  E ${formatCoord(
                  cursorWorldPos[0] + offset[0],
                  displayUnit,
                  2
                )}  EL ${formatCoord(cursorWorldPos[2] + offset[2], displayUnit, 2)} ${uShort}`
              : `X ${formatCoord(cursorWorldPos[0], displayUnit, 2)}  Y ${formatCoord(
                  cursorWorldPos[1],
                  displayUnit,
                  2
                )}  Z ${formatCoord(cursorWorldPos[2], displayUnit, 2)} ${uShort}`
            : coordMode === "project"
            ? "N / E / EL (hover)"
            : "Local X / Y / Z"}
        </button>

        {/* Civil 3D / Carlson Drafting Toggles */}
        <div className="hidden items-center gap-1 sm:flex">
          <button
            type="button"
            onClick={toggleOrthoMode}
            title="Toggle Ortho Mode (F8): constrain horizontal segments to 90° N/S or E/W"
            className={cn(
              "rounded-sm border px-1.5 py-0.5 text-[10px] font-semibold transition-colors",
              orthoMode
                ? "border-amber-600 bg-amber-600 text-black"
                : "border-[#222225] bg-[#111113] text-zinc-400 hover:text-zinc-200"
            )}
          >
            ORTHO [F8]
          </button>
          <button
            type="button"
            onClick={toggleOsnapEnabled}
            title="Toggle Object Snap (F3): snap to CAD Endpoints & Midpoints"
            className={cn(
              "rounded-sm border px-1.5 py-0.5 text-[10px] font-semibold transition-colors",
              osnapEnabled
                ? "border-amber-600/70 bg-amber-600/20 text-amber-400"
                : "border-[#222225] bg-[#111113] text-zinc-500 hover:text-zinc-200"
            )}
          >
            OSNAP [F3]
          </button>
          <button
            type="button"
            onClick={toggleCameraProjection}
            title="Toggle Parallel (Orthographic) vs Perspective projection"
            className={cn(
              "rounded-sm border px-1.5 py-0.5 text-[10px] font-semibold transition-colors",
              cameraProjection === "orthographic"
                ? "border-amber-600/70 bg-amber-600/20 text-amber-400"
                : "border-[#222225] bg-[#111113] text-zinc-400 hover:text-zinc-200"
            )}
          >
            {cameraProjection === "orthographic" ? "PARALLEL" : "PERSP"}
          </button>
        </div>
      </div>

      <div className="flex items-center gap-4">
        <div className="flex items-center gap-0.5 rounded-sm border border-[#222225] bg-black p-0.5">
          {COLOR_MODES.map((m) => (
            <button
              key={m.id}
              onClick={() => setColorMode(m.id)}
              className={`rounded-sm px-2 py-0.5 font-mono text-[10px] font-medium transition-colors ${
                colorMode === m.id
                  ? "bg-amber-600/20 text-amber-400"
                  : "text-zinc-500 hover:text-zinc-200"
              }`}
            >
              {m.label}
            </button>
          ))}
        </div>

        <div className="hidden items-center gap-2 font-mono text-[10px] lg:flex">
          <span className="text-zinc-500">SIZE</span>
          <input
            type="range"
            min={1.0}
            max={8.0}
            step={0.2}
            value={pointSize}
            onChange={(e) => setPointSize(parseFloat(e.target.value))}
            className="w-16 accent-amber-600"
          />
        </div>

        <div className="hidden items-center gap-2 font-mono text-[10px] tabular-nums xl:flex">
          <span className="text-zinc-500">Z ≤ {formatLength(clipZRange[1], displayUnit, 1)}</span>
          <input
            type="range"
            min={zMinBound}
            max={zMaxBound}
            step={0.5}
            value={clipZRange[1]}
            onChange={(e) => setClipZRange([clipZRange[0], parseFloat(e.target.value)])}
            className="w-20 accent-amber-600"
          />
        </div>
      </div>
    </div>
  );
}
