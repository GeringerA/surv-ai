"use client";

import React from "react";
import { CLASS_BY_ID } from "@/lib/classes";
import { fitGradeStyle, formatCoord, formatError, formatLength, UNIT_META } from "@/lib/units";
import { formatNumber } from "@/lib/utils";
import { useLabelStore } from "@/stores/labelStore";
import { useViewerStore } from "@/stores/viewerStore";

export function InspectHud() {
  const hoveredGeomId = useViewerStore((s) => s.hoveredGeometryId);
  const hoveredPoint = useViewerStore((s) => s.hoveredPointInfo);
  const displayUnit = useViewerStore((s) => s.displayUnit);
  const selectedGeomId = useLabelStore((s) => s.selectedGeometryId);
  const geometries = useLabelStore((s) => s.geometries);

  const activeGeom =
    geometries.find((g) => g.id === hoveredGeomId) ||
    geometries.find((g) => g.id === selectedGeomId) ||
    null;

  if (activeGeom) {
    const cls = CLASS_BY_ID[activeGeom.class_id];
    const attrs = activeGeom.attributes || {};
    const ftype = activeGeom.geometry.feature_type || "";
    const cadLayer =
      ftype === "edge_of_pavement"
        ? "V-ROAD-EOP"
        : ftype === "curb_flowline" || ftype === "curb_bottom"
        ? "V-ROAD-CURB-FL"
        : ftype === "back_of_curb"
        ? "V-ROAD-CURB-BC"
        : ftype === "building_roofline"
        ? "V-BLDG-ROOF"
        : cls?.cadLayer;
    const fit = attrs.fit;
    const grade = fitGradeStyle(fit?.quality_grade);
    const statEntries: [string, string][] = [];

    if (typeof attrs.span_length_m === "number") statEntries.push(["Span", formatLength(attrs.span_length_m, displayUnit, 2)]);
    if (typeof attrs.sag_m === "number") statEntries.push(["Sag", formatError(attrs.sag_m, displayUnit)]);
    if (typeof attrs.min_clearance_m === "number") statEntries.push(["Clearance", formatLength(attrs.min_clearance_m, displayUnit, 2)]);
    if (typeof attrs.length_m === "number") statEntries.push(["Length", formatLength(attrs.length_m, displayUnit, 2)]);
    if (typeof attrs.height_m === "number") statEntries.push(["Height", formatLength(attrs.height_m, displayUnit, 2)]);
    if (typeof attrs.eave_height_m === "number") statEntries.push(["Eave H", formatLength(attrs.eave_height_m, displayUnit, 2)]);
    if (typeof attrs.overhang_max_m === "number" && attrs.overhang_max_m > 0.05) {
      statEntries.push(["Overhang", formatLength(attrs.overhang_max_m, displayUnit, 2)]);
    }
    if (typeof attrs.base_z_m === "number") statEntries.push(["Base El", formatLength(attrs.base_z_m, displayUnit, 2)]);
    if (typeof attrs.roof_z_m === "number") statEntries.push(["Roof El", formatLength(attrs.roof_z_m, displayUnit, 2)]);
    if (typeof attrs.lean_deg === "number") statEntries.push(["Lean", `${attrs.lean_deg}°`]);
    if (typeof attrs.point_count === "number") statEntries.push(["Cluster Pts", formatNumber(attrs.point_count)]);
    if (activeGeom.geometry.vertices) {
      statEntries.push(["Vertices", String(activeGeom.geometry.vertices.length)]);
    }

    return (
      <div className="pointer-events-none absolute top-2.5 left-2.5 z-20 w-64 rounded-sm border border-[#222225] bg-[#0a0a0a] p-2.5 text-xs">
        <div className="flex items-center justify-between gap-2">
          <div className="flex min-w-0 items-center gap-2">
            <span
              className="h-2.5 w-2.5 shrink-0 rounded-[1px]"
              style={{ backgroundColor: cls?.hexColor || "#d97706" }}
            />
            <span className="truncate font-semibold text-zinc-100">{activeGeom.label}</span>
          </div>
          <span className="rounded-sm border border-[#222225] bg-[#111113] px-1.5 py-0.5 font-mono text-[9px] uppercase text-amber-400">
            {activeGeom.source}
          </span>
        </div>

        <div className="mt-1 flex items-center justify-between font-mono text-[10px] text-zinc-400">
          <span>
            {cls?.name} • {cadLayer}
          </span>
          <span
            className={
              activeGeom.review_status === "approved"
                ? "text-emerald-400"
                : activeGeom.review_status === "corrected"
                ? "text-amber-400"
                : "text-zinc-500"
            }
          >
            {activeGeom.review_status}
          </span>
        </div>

        {fit && (
          <div className="mt-2 rounded-sm border border-[#222225] bg-[#111113] p-1.5 font-mono text-[10px] tabular-nums">
            <div className="mb-1 flex items-center justify-between">
              <span className="text-[9px] uppercase tracking-wider text-zinc-500">
                Fit Accuracy
              </span>
              <span className={`rounded-sm border px-1 py-0.5 text-[9px] font-semibold ${grade.badgeClass}`}>
                {grade.label}
              </span>
            </div>
            <div className="grid grid-cols-2 gap-x-2 gap-y-0.5">
              <div className="flex justify-between">
                <span className="text-zinc-500">RMSE 3D</span>
                <span className={grade.textClass}>±{formatError(fit.rmse_3d_m, displayUnit)}</span>
              </div>
              <div className="flex justify-between">
                <span className="text-zinc-500">Inliers</span>
                <span className="text-zinc-200">{(fit.inlier_ratio * 100).toFixed(0)}%</span>
              </div>
              <div className="flex justify-between">
                <span className="text-zinc-500">XY / Z</span>
                <span className="text-zinc-300">
                  {formatCoord(fit.rmse_xy_m, displayUnit, 3)} / {formatCoord(fit.rmse_z_m, displayUnit, 3)}
                </span>
              </div>
              <div className="flex justify-between">
                <span className="text-zinc-500">Max Err</span>
                <span className="text-zinc-200">{formatError(fit.max_err_m, displayUnit)}</span>
              </div>
              <div className="flex justify-between">
                <span className="text-zinc-500">P95</span>
                <span className="text-zinc-300">{formatError(fit.p95_err_m, displayUnit)}</span>
              </div>
              {typeof fit.r_squared === "number" ? (
                <div className="flex justify-between">
                  <span className="text-zinc-500">R²</span>
                  <span className="text-zinc-200">{fit.r_squared.toFixed(4)}</span>
                </div>
              ) : (
                <div className="flex justify-between">
                  <span className="text-zinc-500">Support</span>
                  <span className="text-zinc-300">{formatNumber(fit.support_points)}</span>
                </div>
              )}
            </div>
          </div>
        )}

        {statEntries.length > 0 && (
          <div className="mt-2 grid grid-cols-2 gap-1 border-t border-[#222225] pt-2 font-mono text-[10px] tabular-nums">
            {statEntries.map(([k, v]) => (
              <div key={k} className="flex justify-between rounded-sm bg-[#111113] px-1.5 py-0.5">
                <span className="text-zinc-500">{k}</span>
                <span className="text-zinc-200">{v}</span>
              </div>
            ))}
          </div>
        )}

        <div className="mt-1.5 font-mono text-[9px] text-zinc-600">
          Click select • Drag vertex • F focus
        </div>
      </div>
    );
  }

  if (hoveredPoint) {
    const cls = CLASS_BY_ID[hoveredPoint.classId];
    const uShort = UNIT_META[displayUnit].short;
    return (
      <div className="pointer-events-none absolute top-2.5 left-2.5 z-20 w-56 rounded-sm border border-[#222225] bg-[#0a0a0a] p-2 text-xs">
        <div className="flex items-center gap-2">
          <span
            className="h-2.5 w-2.5 rounded-[1px]"
            style={{ backgroundColor: cls?.hexColor || "#64748b" }}
          />
          <span className="text-[11px] font-semibold text-zinc-100">
            {cls?.name || `Class ${hoveredPoint.classId}`}
          </span>
        </div>
        <div className="mt-1 grid grid-cols-2 gap-1 font-mono text-[10px] tabular-nums text-zinc-400">
          <span>Z: {formatCoord(hoveredPoint.pos[2], displayUnit, 2)} {uShort}</span>
          <span>Int: {(hoveredPoint.intensity * 100).toFixed(0)}%</span>
          <span>X: {formatCoord(hoveredPoint.pos[0], displayUnit, 1)} {uShort}</span>
          <span>Conf: {(hoveredPoint.confidence * 100).toFixed(0)}%</span>
        </div>
      </div>
    );
  }

  return null;
}
