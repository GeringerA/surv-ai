"use client";

import React from "react";
import { useShallow } from "zustand/react/shallow";

import { findClassDef } from "@/lib/classes";
import { fitGradeStyle, formatCoord, formatError, formatLength, UNIT_META } from "@/lib/units";
import { formatNumber } from "@/lib/utils";
import { useLabelStore } from "@/stores/labelStore";
import { useViewerStore } from "@/stores/viewerStore";

const CAD_LAYER_MAP: Record<string, string> = {
  edge_of_pavement: "V-ROAD-EOP",
  curb_flowline: "V-ROAD-CURB-FL",
  curb_bottom: "V-ROAD-CURB-FL",
  back_of_curb: "V-ROAD-CURB-BC",
  building_roofline: "V-BLDG-ROOF",
};

export function InspectHud() {
  const { hoveredGeomId, hoveredPoint, displayUnit } = useViewerStore(
    useShallow((s) => ({ hoveredGeomId: s.hoveredGeometryId, hoveredPoint: s.hoveredPointInfo, displayUnit: s.displayUnit }))
  );
  const { selectedGeomId, geometries, classes } = useLabelStore(
    useShallow((s) => ({ selectedGeomId: s.selectedGeometryId, geometries: s.geometries, classes: s.classes }))
  );

  const activeGeom = geometries.find((g) => g.id === hoveredGeomId) || geometries.find((g) => g.id === selectedGeomId) || null;

  if (activeGeom) {
    const cls = findClassDef(classes, activeGeom.class_id);
    const attrs = activeGeom.attributes || {};
    const cadLayer = CAD_LAYER_MAP[activeGeom.geometry.feature_type || ""] || cls?.cadLayer;
    const fit = attrs.fit;
    const grade = fitGradeStyle(fit?.quality_grade);
    const fmtLen = (k: string, lbl: string) => (typeof attrs[k] === "number" ? ([lbl, formatLength(attrs[k] as number, displayUnit, 2)] as [string, string]) : null);
    const statEntries = [
      fmtLen("span_length_m", "Span"),
      typeof attrs.sag_m === "number" ? (["Sag", formatError(attrs.sag_m, displayUnit)] as [string, string]) : null,
      fmtLen("min_clearance_m", "Clearance"),
      fmtLen("length_m", "Length"),
      fmtLen("height_m", "Height"),
      fmtLen("eave_height_m", "Eave H"),
      typeof attrs.overhang_max_m === "number" && attrs.overhang_max_m > 0.05 ? (["Overhang", formatLength(attrs.overhang_max_m, displayUnit, 2)] as [string, string]) : null,
      fmtLen("base_z_m", "Base El"),
      fmtLen("roof_z_m", "Roof El"),
      typeof attrs.lean_deg === "number" ? (["Lean", `${attrs.lean_deg}°`] as [string, string]) : null,
      typeof attrs.point_count === "number" ? (["Cluster Pts", formatNumber(attrs.point_count)] as [string, string]) : null,
      activeGeom.geometry.vertices ? (["Vertices", String(activeGeom.geometry.vertices.length)] as [string, string]) : null,
    ].filter((x): x is [string, string] => x !== null);

    const statusCls = activeGeom.review_status === "approved" ? "text-emerald-400" : activeGeom.review_status === "corrected" ? "text-amber-400" : "text-zinc-500";
    const fitCells: [string, string, string?][] = fit
      ? [
          ["RMSE 3D", `±${formatError(fit.rmse_3d_m, displayUnit)}`, grade.textClass],
          ["Inliers", `${(fit.inlier_ratio * 100).toFixed(0)}%`],
          ["XY / Z", `${formatCoord(fit.rmse_xy_m, displayUnit, 3)} / ${formatCoord(fit.rmse_z_m, displayUnit, 3)}`],
          ["Max Err", formatError(fit.max_err_m, displayUnit)],
          ["P95", formatError(fit.p95_err_m, displayUnit)],
          typeof fit.r_squared === "number" ? ["R²", fit.r_squared.toFixed(4)] : ["Support", formatNumber(fit.support_points)],
        ]
      : [];

    return (
      <div className="pointer-events-none absolute top-2.5 left-2.5 z-20 w-64 rounded-sm border border-[#222225] bg-[#0a0a0a] p-2.5 text-xs">
        <div className="flex items-center justify-between gap-2">
          <div className="flex min-w-0 items-center gap-2">
            <span className="h-2.5 w-2.5 shrink-0 rounded-[1px]" style={{ backgroundColor: cls?.hexColor || "#d97706" }} />
            <span className="truncate font-semibold text-zinc-100">{activeGeom.label}</span>
          </div>
          <span className="rounded-sm border border-[#222225] bg-[#111113] px-1.5 py-0.5 font-mono text-[9px] uppercase text-amber-400">{activeGeom.source}</span>
        </div>
        <div className="mt-1 flex items-center justify-between font-mono text-[10px] text-zinc-400">
          <span>{cls?.name} • {cadLayer}</span>
          <span className={statusCls}>{activeGeom.review_status}</span>
        </div>

        {fit && grade && (
          <div className="mt-2 rounded-sm border border-[#222225] bg-[#111113] p-1.5 font-mono text-[10px] tabular-nums">
            <div className="mb-1 flex items-center justify-between">
              <span className="text-[9px] uppercase tracking-wider text-zinc-500">Fit Accuracy</span>
              <span className={`rounded-sm border px-1 py-0.5 text-[9px] font-semibold ${grade.badgeClass}`}>{grade.label}</span>
            </div>
            <div className="grid grid-cols-2 gap-x-2 gap-y-0.5">
              {fitCells.map(([k, v, clsName]) => (
                <div key={k} className="flex justify-between">
                  <span className="text-zinc-500">{k}</span>
                  <span className={clsName || "text-zinc-200"}>{v}</span>
                </div>
              ))}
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
        <div className="mt-1.5 font-mono text-[9px] text-zinc-600">Click select • Drag vertex • F focus</div>
      </div>
    );
  }

  if (!hoveredPoint) return null;
  const cls = findClassDef(classes, hoveredPoint.classId);
  const uShort = UNIT_META[displayUnit].short;
  return (
    <div className="pointer-events-none absolute top-2.5 left-2.5 z-20 w-56 rounded-sm border border-[#222225] bg-[#0a0a0a] p-2 text-xs">
      <div className="flex items-center gap-2">
        <span className="h-2.5 w-2.5 rounded-[1px]" style={{ backgroundColor: cls?.hexColor || "#64748b" }} />
        <span className="text-[11px] font-semibold text-zinc-100">{cls?.name || `Class ${hoveredPoint.classId}`}</span>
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
