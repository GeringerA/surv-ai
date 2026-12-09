"use client";

import React, { useMemo, useRef, useState } from "react";
import { X } from "lucide-react";
import { useShallow } from "zustand/react/shallow";

import { samplePolylineAtFraction } from "@/components/canvas/GeometryOverlay";
import { GeometricAnnotationDTO } from "@/lib/api";
import { findClassDef } from "@/lib/classes";
import { Vec3 } from "@/lib/spatial";
import { fitGradeStyle, formatCoord, formatDetailLength, formatError, formatLength, UNIT_META } from "@/lib/units";
import { useDemoCadStore } from "@/stores/demoCadStore";
import { useLabelStore } from "@/stores/labelStore";
import { useViewerStore } from "@/stores/viewerStore";

interface BreaklineNode {
  tag: "EOP" | "FL" | "TOC" | "BOC";
  color: string;
  geomId: string;
  vertexIdx: number;
  origVertex: Vec3;
  s: number;
  z: number;
}

const NODE_META: Record<string, { tag: BreaklineNode["tag"]; color: string }> = {
  edge_of_pavement: { tag: "EOP", color: "#f59e0b" },
  curb_flowline: { tag: "FL", color: "#38bdf8" },
  top_of_curb: { tag: "TOC", color: "#10b981" },
  back_of_curb: { tag: "BOC", color: "#d946ef" },
};

function intersectSegmentWithStationPlane(
  verts: Vec3[],
  origin: Vec3,
  tx: number,
  ty: number,
  nx: number,
  ny: number
): { s: number; z: number; vertexIdx: number; origVertex: Vec3 } | null {
  if (verts.length === 0) return null;
  let bestNearestIdx = 0;
  let bestAlongAbs = Infinity;
  let crossing: { s: number; z: number } | null = null;

  for (let i = 0; i < verts.length; i++) {
    const v = verts[i];
    const along = (v[0] - origin[0]) * tx + (v[1] - origin[1]) * ty;
    if (Math.abs(along) < bestAlongAbs) {
      bestAlongAbs = Math.abs(along);
      bestNearestIdx = i;
    }
    if (i < verts.length - 1) {
      const n = verts[i + 1];
      const alongA = (v[0] - origin[0]) * tx + (v[1] - origin[1]) * ty;
      const alongB = (n[0] - origin[0]) * tx + (n[1] - origin[1]) * ty;
      if ((alongA <= 0 && alongB >= 0) || (alongA >= 0 && alongB <= 0)) {
        const denom = alongB - alongA;
        const u = Math.abs(denom) > 1e-5 ? -alongA / denom : 0;
        const ix = v[0] + (n[0] - v[0]) * u;
        const iy = v[1] + (n[1] - v[1]) * u;
        const iz = v[2] + (n[2] - v[2]) * u;
        const s = (ix - origin[0]) * nx + (iy - origin[1]) * ny;
        crossing = { s, z: iz };
      }
    }
  }

  if (crossing && Math.abs(crossing.s) <= 2.2) {
    return {
      s: crossing.s,
      z: crossing.z,
      vertexIdx: bestNearestIdx,
      origVertex: [...verts[bestNearestIdx]] as Vec3,
    };
  }
  if (bestAlongAbs <= 1.2) {
    const bv = verts[bestNearestIdx];
    const s = (bv[0] - origin[0]) * nx + (bv[1] - origin[1]) * ny;
    if (Math.abs(s) <= 2.2) {
      return { s, z: bv[2], vertexIdx: bestNearestIdx, origVertex: [...bv] as Vec3 };
    }
  }
  return null;
}

export function ProfileSliceDrawer() {
  const { profileSlice, closeProfileSlice, setProfileSliceMode, setProfileSliceWidth, cloudData, displayUnit } =
    useViewerStore(
      useShallow((s) => ({
        profileSlice: s.profileSlice,
        closeProfileSlice: s.closeProfileSlice,
        setProfileSliceMode: s.setProfileSliceMode,
        setProfileSliceWidth: s.setProfileSliceWidth,
        cloudData: s.cloudData,
        displayUnit: s.displayUnit,
      }))
    );
  const { geometries, classes, moveGeometryVertexLocal, commitGeometryEdit } = useLabelStore(
    useShallow((s) => ({
      geometries: s.geometries,
      classes: s.classes,
      moveGeometryVertexLocal: s.moveGeometryVertexLocal,
      commitGeometryEdit: s.commitGeometryEdit,
    }))
  );
  const { stationFraction, setStationFraction } = useDemoCadStore(
    useShallow((s) => ({ stationFraction: s.stationFraction, setStationFraction: s.setStationFraction }))
  );

  const svgRef = useRef<SVGSVGElement | null>(null);
  const [draggingTag, setDraggingTag] = useState<string | null>(null);
  const dragRef = useRef<{
    node: BreaklineNode;
    prevSnapshot: GeometricAnnotationDTO;
    nx: number;
    ny: number;
    startClientX: number;
    startClientY: number;
    pxPerMeterX: number;
    pxPerMeterY: number;
  } | null>(null);

  const sliceData = useMemo(() => {
    if (!profileSlice?.open || !cloudData) return null;

    const targetGeom = geometries.find((g) => g.id === profileSlice.geomId) || null;
    const { positions: pos, rgb, classification: cls, pointCount } = cloudData;

    if (profileSlice.mode === "cross") {
      const targetVerts = targetGeom?.geometry.vertices;
      let stationPos: Vec3 = [
        (profileSlice.start[0] + profileSlice.end[0]) * 0.5,
        (profileSlice.start[1] + profileSlice.end[1]) * 0.5,
        (profileSlice.start[2] + profileSlice.end[2]) * 0.5,
      ];
      let tx = profileSlice.end[0] - profileSlice.start[0];
      let ty = profileSlice.end[1] - profileSlice.start[1];
      const len = Math.hypot(tx, ty) || 1;
      tx /= len;
      ty /= len;

      if (targetVerts && targetVerts.length >= 2) {
        const samp = samplePolylineAtFraction(targetVerts, stationFraction);
        if (samp) {
          stationPos = samp.pos;
          tx = samp.tangent[0];
          ty = samp.tangent[1];
        }
      }

      let nx = -ty;
      let ny = tx;
      const halfAlong = Math.max(0.25, profileSlice.widthM * 0.5);
      const rawPts: { s: number; z: number; color: string }[] = [];

      for (let i = 0; i < pointCount; i++) {
        const dx = pos[i * 3] - stationPos[0];
        const dy = pos[i * 3 + 1] - stationPos[1];
        const along = dx * tx + dy * ty;
        if (Math.abs(along) > halfAlong) continue;
        const s = dx * nx + dy * ny;
        if (Math.abs(s) > 1.55) continue;
        const z = pos[i * 3 + 2];
        const r = rgb[i * 3] ?? 180;
        const g = rgb[i * 3 + 1] ?? 180;
        const b = rgb[i * 3 + 2] ?? 180;
        const cHex = `rgb(${Math.min(255, Math.round(r * 1.15 + 28))},${Math.min(255, Math.round(g * 1.15 + 28))},${Math.min(255, Math.round(b * 1.15 + 28))})`;
        rawPts.push({ s, z, color: cHex });
      }

      // Orient transverse axis: -Road (lower Z) on left, +Sidewalk (higher Z) on right
      const negZ = rawPts.filter((p) => p.s < -0.25).map((p) => p.z);
      const posZ = rawPts.filter((p) => p.s > 0.25).map((p) => p.z);
      if (negZ.length >= 4 && posZ.length >= 4) {
        const medNeg = [...negZ].sort((a, b) => a - b)[negZ.length >> 1];
        const medPos = [...posZ].sort((a, b) => a - b)[posZ.length >> 1];
        if (medNeg > medPos) {
          nx = -nx;
          ny = -ny;
          for (const p of rawPts) p.s = -p.s;
        }
      }

      const nodes: BreaklineNode[] = [];
      for (const geom of geometries) {
        const ftype = String(geom.geometry?.feature_type || "");
        const meta = NODE_META[ftype];
        if (!meta || !geom.geometry.vertices?.length) continue;
        const hit = intersectSegmentWithStationPlane(geom.geometry.vertices, stationPos, tx, ty, nx, ny);
        if (!hit) continue;
        // Keep only the nearest instance per tag
        const prevIdx = nodes.findIndex((x) => x.tag === meta.tag);
        const cand: BreaklineNode = {
          tag: meta.tag,
          color: meta.color,
          geomId: geom.id,
          vertexIdx: hit.vertexIdx,
          origVertex: hit.origVertex,
          s: hit.s,
          z: hit.z,
        };
        if (prevIdx === -1) nodes.push(cand);
        else if (Math.abs(cand.s) < Math.abs(nodes[prevIdx].s)) nodes[prevIdx] = cand;
      }

      const zs = [...rawPts.map((p) => p.z), ...nodes.map((n) => n.z)];
      const zCenter = zs.length > 0 ? (Math.min(...zs) + Math.max(...zs)) * 0.5 : stationPos[2];
      const zSpan = zs.length > 0 ? Math.max(0.7, (Math.max(...zs) - Math.min(...zs)) * 1.45) : 0.9;
      const flNode = nodes.find((n) => n.tag === "FL");
      const tocNode = nodes.find((n) => n.tag === "TOC");
      const bocNode = nodes.find((n) => n.tag === "BOC");
      const revealCm = flNode && tocNode ? (tocNode.z - flNode.z) * 100 : null;
      const headCm = tocNode && bocNode ? Math.hypot(bocNode.s - tocNode.s, bocNode.z - tocNode.z) * 100 : null;

      return {
        kind: "cross" as const,
        pts: rawPts.slice(0, 2600),
        nodes,
        nx,
        ny,
        minS: -1.5,
        maxS: 1.5,
        minZ: zCenter - zSpan * 0.5,
        maxZ: zCenter + zSpan * 0.5,
        revealCm,
        headCm,
        targetFit: targetGeom?.attributes?.fit || null,
      };
    }

    // Longitudinal profile along feature
    const [p0, p1]: [Vec3, Vec3] = [profileSlice.start, profileSlice.end];
    const [ux, uy] = [p1[0] - p0[0], p1[1] - p0[1]];
    const segLen = Math.max(0.5, Math.hypot(ux, uy));
    const [dx, dy, halfW] = [ux / segLen, uy / segLen, profileSlice.widthM * 0.5];
    const pts: { s: number; z: number; color: string }[] = [];
    let minZ = Infinity, maxZ = -Infinity;

    for (let i = 0; i < pointCount; i += pointCount > 120000 ? 2 : 1) {
      const [vx, vy, z] = [pos[i * 3] - p0[0], pos[i * 3 + 1] - p0[1], pos[i * 3 + 2]];
      const s = vx * dx + vy * dy;
      if (s < -0.5 || s > segLen + 0.5 || Math.abs(-vx * dy + vy * dx) > halfW) continue;
      if (z < minZ) minZ = z;
      if (z > maxZ) maxZ = z;
      pts.push({ s, z, color: findClassDef(classes, cls[i])?.hexColor || "#64748b" });
      if (pts.length >= 2400) break;
    }

    const cadCurve: { s: number; z: number }[] = [];
    const pushPt = (x: number, y: number, z: number) => {
      if (z < minZ) minZ = z;
      if (z > maxZ) maxZ = z;
      cadCurve.push({ s: (x - p0[0]) * dx + (y - p0[1]) * dy, z });
    };
    if (targetGeom?.geometry.vertices) {
      for (const v of targetGeom.geometry.vertices) pushPt(v[0], v[1], v[2]);
    } else if (targetGeom?.geometry.center && targetGeom.geometry.size) {
      const [cx, cy, cz] = targetGeom.geometry.center;
      const hz = targetGeom.geometry.size[2] * 0.5;
      pushPt(cx, cy, cz - hz);
      pushPt(cx, cy, cz + hz);
    }
    if (!Number.isFinite(minZ)) { minZ = 0; maxZ = 10; }
    const zPad = Math.max(0.5, (maxZ - minZ) * 0.12);
    return {
      kind: "longitudinal" as const,
      segLen,
      minZ: minZ - zPad,
      maxZ: maxZ + zPad,
      pts,
      cadCurve,
      targetFit: targetGeom?.attributes?.fit || null,
    };
  }, [profileSlice, cloudData, geometries, classes, stationFraction]);

  if (!profileSlice?.open || !sliceData) return null;

  if (sliceData.kind === "cross") {
    // True 1:1 H:V metric SVG (3.0 m wide -> keep pixel ratio equal on X & Y)
    const W = 740;
    const padL = 56, padR = 20, padT = 16, padB = 26;
    const plotW = W - padL - padR; // 664 px for 3.0 m => 221.33 px / m
    const pxPerM = plotW / (sliceData.maxS - sliceData.minS);
    const desiredPlotH = Math.max(115, Math.min(185, (sliceData.maxZ - sliceData.minZ) * pxPerM));
    const H = Math.round(desiredPlotH + padT + padB);
    const zMid = 0.5 * (sliceData.minZ + sliceData.maxZ);
    const halfZM = (H - padT - padB) / (2 * pxPerM);
    const viewMinZ = zMid - halfZM;
    const viewMaxZ = zMid + halfZM;

    const toX = (s: number) => padL + (s - sliceData.minS) * pxPerM;
    const toY = (z: number) => padT + (viewMaxZ - z) * pxPerM;

    const onSvgPointerMove = (e: React.PointerEvent<SVGSVGElement>) => {
      const d = dragRef.current;
      if (!d || !svgRef.current) return;
      const rect = svgRef.current.getBoundingClientRect();
      const scaleX = W / Math.max(1, rect.width);
      const scaleY = H / Math.max(1, rect.height);
      const dsM = ((e.clientX - d.startClientX) * scaleX) / d.pxPerMeterX;
      const dzM = -((e.clientY - d.startClientY) * scaleY) / d.pxPerMeterY;
      const nextPt: Vec3 = [
        Number((d.node.origVertex[0] + d.nx * dsM).toFixed(3)),
        Number((d.node.origVertex[1] + d.ny * dsM).toFixed(3)),
        Number((d.node.origVertex[2] + dzM).toFixed(3)),
      ];
      moveGeometryVertexLocal(d.node.geomId, d.node.vertexIdx, nextPt);
    };

    const onSvgPointerUp = () => {
      const d = dragRef.current;
      if (!d) return;
      dragRef.current = null;
      setDraggingTag(null);
      void commitGeometryEdit(d.node.geomId, d.prevSnapshot);
    };

    return (
      <div className="pointer-events-auto absolute right-2.5 bottom-2.5 left-2.5 z-30 rounded-sm border border-[#2e2e33] bg-[#090b0f]/95 p-2.5 shadow-2xl backdrop-blur-md">
        <div className="mb-2 flex flex-wrap items-center justify-between gap-2 text-xs">
          <div className="flex flex-wrap items-center gap-2 font-mono">
            <span className="text-[11px] font-semibold uppercase tracking-wide text-cyan-300">
              1:1 Transverse Curb Cut
            </span>
            <span className="text-[11px] text-zinc-200">{profileSlice.label}</span>
            <span className="rounded-sm border border-[#222630] bg-[#101319] px-2 py-0.5 text-[10px] text-emerald-400 tabular-nums">
              {sliceData.pts.length} pts
            </span>
            {sliceData.revealCm !== null && (
              <span className="rounded-sm border border-emerald-500/40 bg-emerald-500/10 px-2 py-0.5 text-[10px] font-semibold text-emerald-300 tabular-nums">
                REVEAL {formatDetailLength(sliceData.revealCm / 100, displayUnit)}
              </span>
            )}
            {sliceData.headCm !== null && (
              <span className="rounded-sm border border-fuchsia-500/40 bg-fuchsia-500/10 px-2 py-0.5 text-[10px] font-semibold text-fuchsia-300 tabular-nums">
                BOC HEAD {formatDetailLength(sliceData.headCm / 100, displayUnit)}
              </span>
            )}
          </div>
          <div className="flex flex-wrap items-center gap-3">
            <label className="flex items-center gap-1.5 font-mono text-[10px] text-zinc-300">
              Station {(stationFraction * 100).toFixed(0)}%
              <input
                type="range"
                min={0.05}
                max={0.95}
                step={0.01}
                value={stationFraction}
                onChange={(e) => setStationFraction(parseFloat(e.target.value))}
                className="w-24 accent-cyan-400"
              />
            </label>
            <div className="flex rounded-sm border border-[#222225] bg-black p-0.5 font-mono text-[10px]">
              {([["longitudinal", "Along Feature"], ["cross", "1:1 Cross-Section"]] as const).map(([m, lbl]) => (
                <button key={m} onClick={() => setProfileSliceMode(m)} className={`rounded-sm px-2 py-0.5 ${profileSlice.mode === m ? "bg-amber-600/20 text-amber-400" : "text-zinc-400"}`}>
                  {lbl}
                </button>
              ))}
            </div>
            <label className="flex items-center gap-1.5 font-mono text-[10px] text-zinc-400">
              Band {formatLength(profileSlice.widthM, displayUnit, 1)}
              <input type="range" min={0.4} max={3.0} step={0.2} value={profileSlice.widthM} onChange={(e) => setProfileSliceWidth(parseFloat(e.target.value))} className="w-16 accent-amber-600" />
            </label>
            <button onClick={closeProfileSlice} className="rounded-sm p-1 text-zinc-400 hover:bg-[#141416] hover:text-zinc-100" title="Close profile [Esc]">
              <X className="h-3.5 w-3.5" />
            </button>
          </div>
        </div>

        <svg
          ref={svgRef}
          viewBox={`0 0 ${W} ${H}`}
          onPointerMove={onSvgPointerMove}
          onPointerUp={onSvgPointerUp}
          onPointerLeave={onSvgPointerUp}
          className="h-44 w-full select-none rounded-sm border border-[#1f2430] bg-[#06080c]"
        >
          {[-1.2, -0.8, -0.4, 0, 0.4, 0.8, 1.2].map((sTick) => (
            <g key={`sx-${sTick}`}>
              <line x1={toX(sTick)} y1={padT} x2={toX(sTick)} y2={H - padB} stroke={sTick === 0 ? "#1f2937" : "#111622"} strokeWidth={1} />
              <text x={toX(sTick)} y={H - 8} textAnchor="middle" fill="#64748b" fontSize="9" fontFamily="monospace">
                {formatCoord(sTick, displayUnit, 1)}{UNIT_META[displayUnit].short}
              </text>
            </g>
          ))}
          {[-0.2, 0, 0.2, 0.4].map((dz) => {
            const z = Math.round((zMid + dz) * 5) / 5;
            if (z < viewMinZ || z > viewMaxZ) return null;
            const y = toY(z);
            return (
              <g key={`zy-${dz}`}>
                <line x1={padL} y1={y} x2={W - padR} y2={y} stroke="#111622" strokeDasharray="3,3" />
                <text x={6} y={y + 3} fill="#64748b" fontSize="9" fontFamily="monospace">{formatCoord(z, displayUnit, 2)}{UNIT_META[displayUnit].short}</text>
              </g>
            );
          })}
          {sliceData.pts.map((p, idx) => (
            <circle key={idx} cx={toX(p.s)} cy={toY(p.z)} r={1.8} fill={p.color} opacity={0.85} />
          ))}
          {sliceData.nodes.map((node, i) => {
            const cx = toX(node.s);
            const cy = toY(node.z);
            const labelY = cy + (node.tag === "FL" ? 18 : -16 - (i % 2) * 8);
            const isDragging = draggingTag === node.tag;
            return (
              <g
                key={node.tag}
                className="cursor-grab active:cursor-grabbing"
                onPointerDown={(e) => {
                  e.stopPropagation();
                  const gObj = geometries.find((item) => item.id === node.geomId);
                  if (!gObj) return;
                  setDraggingTag(node.tag);
                  dragRef.current = {
                    node,
                    prevSnapshot: structuredClone(gObj),
                    nx: sliceData.nx,
                    ny: sliceData.ny,
                    startClientX: e.clientX,
                    startClientY: e.clientY,
                    pxPerMeterX: pxPerM,
                    pxPerMeterY: pxPerM,
                  };
                }}
              >
                <line x1={cx} y1={cy} x2={cx + 16} y2={labelY} stroke={node.color} strokeWidth={1.1} opacity={0.85} />
                <circle cx={cx} cy={cy} r={isDragging ? 7 : 5.5} fill="#06080c" stroke={node.color} strokeWidth={2.4} />
                <circle cx={cx} cy={cy} r={2} fill={node.color} />
                <rect x={cx + 12} y={labelY - 10} width={34} height={15} rx={2} fill="#090c12" stroke={node.color} strokeWidth={1} />
                <text x={cx + 29} y={labelY + 1} textAnchor="middle" fill={node.color} fontSize="9" fontWeight="700" fontFamily="monospace">
                  {node.tag}
                </text>
              </g>
            );
          })}
          <text x={padL + 6} y={padT + 10} fill="#94a3b8" fontSize="9" fontFamily="monospace">
            Drag EOP / FL / TOC / BOC nodes to update 3D breaklines · [-Road | +Sidewalk] · 1:1 Scale
          </text>
        </svg>
      </div>
    );
  }

  const [W, H, padL, padR, padT, padB] = [720, 148, 52, 16, 10, 22];
  const [plotW, plotH] = [W - padL - padR, H - padT - padB];
  const toX = (s: number) => padL + ((s + 0.5) / (sliceData.segLen + 1.0)) * plotW;
  const toY = (z: number) => padT + (1 - (z - sliceData.minZ) / Math.max(0.1, sliceData.maxZ - sliceData.minZ)) * plotH;
  const mkPath = (dz = 0) => sliceData.cadCurve.map((p) => `${toX(p.s).toFixed(1)},${toY(p.z + dz).toFixed(1)}`).join(" ");
  const rmseZ = sliceData.targetFit?.rmse_z_m ?? 0;
  const fitGrade = sliceData.targetFit ? fitGradeStyle(sliceData.targetFit.quality_grade) : null;

  return (
    <div className="pointer-events-auto absolute right-2.5 bottom-2.5 left-2.5 z-30 rounded-sm border border-[#2e2e33] bg-[#0a0a0a] p-2.5">
      <div className="mb-2 flex flex-wrap items-center justify-between gap-2 text-xs">
        <div className="flex items-center gap-2.5 font-mono">
          <span className="text-[11px] font-semibold uppercase text-amber-400">2D Elevation Profile</span>
          <span className="text-[11px] text-zinc-200">{profileSlice.label}</span>
          <span className="rounded-sm border border-[#222225] bg-[#111113] px-2 py-0.5 text-[10px] text-emerald-400 tabular-nums">
            {sliceData.pts.length} pts
          </span>
          {sliceData.targetFit && fitGrade && (
            <span className={`rounded-sm border px-2 py-0.5 text-[10px] tabular-nums ${fitGrade.badgeClass}`}>
              RMSE Z ±{formatError(sliceData.targetFit.rmse_z_m, displayUnit)} • Max {formatError(sliceData.targetFit.max_err_m, displayUnit)}
            </span>
          )}
        </div>
        <div className="flex items-center gap-3">
          <div className="flex rounded-sm border border-[#222225] bg-black p-0.5 font-mono text-[10px]">
            {([["longitudinal", "Along Feature"], ["cross", "1:1 Cross-Section"]] as const).map(([m, lbl]) => (
              <button key={m} onClick={() => setProfileSliceMode(m)} className={`rounded-sm px-2 py-0.5 ${profileSlice.mode === m ? "bg-amber-600/20 text-amber-400" : "text-zinc-400"}`}>
                {lbl}
              </button>
            ))}
          </div>
          <label className="flex items-center gap-1.5 font-mono text-[10px] text-zinc-400">
            Width {formatLength(profileSlice.widthM, displayUnit, 1)}
            <input type="range" min={0.4} max={4.0} step={0.2} value={profileSlice.widthM} onChange={(e) => setProfileSliceWidth(parseFloat(e.target.value))} className="w-16 accent-amber-600" />
          </label>
          <button onClick={closeProfileSlice} className="rounded-sm p-1 text-zinc-400 hover:bg-[#141416] hover:text-zinc-100">
            <X className="h-3.5 w-3.5" />
          </button>
        </div>
      </div>

      <svg viewBox={`0 0 ${W} ${H}`} className="h-36 w-full rounded-sm border border-[#222225] bg-black">
        {[0, 0.5, 1].map((f) => {
          const z = sliceData.minZ + f * (sliceData.maxZ - sliceData.minZ);
          const y = toY(z);
          return (
            <g key={f}>
              <line x1={padL} y1={y} x2={W - padR} y2={y} stroke="#1f1f23" strokeDasharray="3,3" />
              <text x={4} y={y + 3} fill="#71717a" fontSize="9" fontFamily="monospace">{formatLength(z, displayUnit, 1)}</text>
            </g>
          );
        })}
        {sliceData.pts.map((p, idx) => (
          <circle key={idx} cx={toX(p.s)} cy={toY(p.z)} r={1.8} fill={p.color} opacity={0.85} />
        ))}
        {rmseZ > 0.002 && sliceData.cadCurve.length >= 2 && (
          <>
            <polyline points={mkPath(rmseZ)} fill="none" stroke="#fbbf24" strokeOpacity={0.45} strokeWidth={1} strokeDasharray="3,3" />
            <polyline points={mkPath(-rmseZ)} fill="none" stroke="#fbbf24" strokeOpacity={0.45} strokeWidth={1} strokeDasharray="3,3" />
          </>
        )}
        {sliceData.cadCurve.length >= 2 && <polyline points={mkPath()} fill="none" stroke="#f59e0b" strokeWidth={2.2} />}
        {sliceData.cadCurve.map((p, idx) => (
          <circle key={`cad-${idx}`} cx={toX(p.s)} cy={toY(p.z)} r={3.5} fill="#ffffff" stroke="#d97706" strokeWidth={1.5} />
        ))}
        <text x={padL} y={H - 5} fill="#71717a" fontSize="9" fontFamily="monospace">{formatCoord(0, displayUnit, 1)}</text>
        <text x={W - padR - 46} y={H - 5} fill="#71717a" fontSize="9" fontFamily="monospace">{formatLength(sliceData.segLen, displayUnit, 1)}</text>
      </svg>
    </div>
  );
}
