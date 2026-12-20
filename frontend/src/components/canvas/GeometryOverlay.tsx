"use client";

import React, { useEffect, useRef } from "react";
import * as THREE from "three";
import { useThree } from "@react-three/fiber";
import { Html, Line } from "@react-three/drei";
import { useShallow } from "zustand/react/shallow";

import { GeometricAnnotationDTO } from "@/lib/api";
import { findClassDef } from "@/lib/classes";
import { applyOrthoConstraint, findCadOsnap } from "@/lib/osnap";
import { Vec3 } from "@/lib/spatial";
import { fitGradeStyle, formatError, formatLength, SurveyUnit } from "@/lib/units";
import { useDemoCadStore } from "@/stores/demoCadStore";
import { useLabelStore } from "@/stores/labelStore";
import { useViewerStore } from "@/stores/viewerStore";

const FEATURE_COLORS: Record<string, string> = {
  top_of_curb: "#10b981",
  back_of_curb: "#d946ef",
  curb_flowline: "#38bdf8",
  edge_of_pavement: "#f59e0b",
  road_centerline: "#facc15",
  paint_white_line: "#f8fafc",
  paint_yellow_line: "#facc15",
  lane_marking: "#f8fafc",
  crosswalk: "#f8fafc",
  stop_bar: "#fb7185",
  turn_arrow: "#a3e635",
  parking_line: "#cbd5e1",
  sidewalk_edge: "#a78bfa",
  sidewalk_back: "#c4b5fd",
  asphalt_surface: "#64748b",
  sidewalk_surface: "#d6cfc3",
  curb_gutter_surface: "#94a3b8",
  turf_surface: "#65a30d",
  landscape_surface: "#a88d6d",
  ada_ramp: "#fbbf24",
  driveway: "#fb923c",
  contour_major: "#ef4444",
  contour_minor: "#94a3b8",
  tree_canopy: "#4ade80",
  tree_trunk: "#4ade80",
  building_footprint: "#e2e8f0",
  building_roofline: "#38bdf8",
  streetlight: "#fbbf24",
  lamppost: "#fbbf24",
  traffic_signal: "#fb923c",
  traffic_sign: "#22d3ee",
  utility_pole: "#ec4899",
  fire_hydrant: "#ef4444",
  bollard: "#fb923c",
  manhole: "#06b6d4",
  storm_inlet: "#38bdf8",
  utility_cabinet: "#cbd5e1",
  overhead_wire: "#f43f5e",
  wire: "#f43f5e",
};

const STUDIO_FILL_OPACITY: Record<string, number> = {
  asphalt_surface: 0.18,
  sidewalk_surface: 0.24,
  curb_gutter_surface: 0.22,
  turf_surface: 0.22,
  landscape_surface: 0.18,
  ada_ramp: 0.42,
  crosswalk: 0.62,
  stop_bar: 0.66,
  turn_arrow: 0.68,
  tree_canopy: 0.14,
};

function FilledPolyMesh({
  verts,
  color,
  opacity,
  renderOrder = 1,
}: {
  verts: Vec3[];
  color: string;
  opacity: number;
  renderOrder?: number;
}) {
  const { geom, meanZ } = React.useMemo(() => {
    if (verts.length < 3) return { geom: null, meanZ: 0 };
    const shape = new THREE.Shape();
    shape.moveTo(verts[0][0], verts[0][1]);
    let zSum = verts[0][2] || 0;
    for (let i = 1; i < verts.length; i++) {
      shape.lineTo(verts[i][0], verts[i][1]);
      zSum += verts[i][2] || 0;
    }
    shape.closePath();
    return { geom: new THREE.ShapeGeometry(shape), meanZ: zSum / verts.length };
  }, [verts]);
  useEffect(() => () => { geom?.dispose(); }, [geom]);
  if (!geom) return null;
  return (
    <mesh geometry={geom} position={[0, 0, meanZ]} renderOrder={renderOrder}>
      <meshBasicMaterial color={color} transparent opacity={opacity} depthWrite={false} side={THREE.DoubleSide} />
    </mesh>
  );
}

const LIGHT_OR_SIGNAL_TYPES = new Set(["streetlight", "lamppost", "traffic_signal"]);
const VERTICAL_ASSET_TYPES = new Set(["streetlight", "lamppost", "traffic_signal", "traffic_sign", "utility_pole", "fire_hydrant", "bollard"]);

export function samplePolylineAtFraction(verts: Vec3[], fraction: number): { pos: Vec3; tangent: [number, number] } | null {
  if (verts.length < 2) return null;
  const f = Math.max(0, Math.min(1, fraction));
  const segLens: number[] = [];
  let total = 0;
  for (let i = 0; i < verts.length - 1; i++) {
    const l = Math.hypot(verts[i + 1][0] - verts[i][0], verts[i + 1][1] - verts[i][1]);
    segLens.push(l);
    total += l;
  }
  if (total < 1e-4) {
    return { pos: [...verts[0]], tangent: [1, 0] };
  }
  const target = f * total;
  let acc = 0;
  for (let i = 0; i < segLens.length; i++) {
    const l = segLens[i];
    if (acc + l >= target || i === segLens.length - 1) {
      const a = verts[i], b = verts[i + 1];
      const u = l > 1e-5 ? Math.max(0, Math.min(1, (target - acc) / l)) : 0;
      return {
        pos: [a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u, a[2] + (b[2] - a[2]) * u],
        tangent: l > 1e-5 ? [(b[0] - a[0]) / l, (b[1] - a[1]) / l] : [1, 0],
      };
    }
    acc += l;
  }
  return { pos: [...verts[verts.length - 1]], tangent: [1, 0] };
}

function getFeatureCallout(g: GeometricAnnotationDTO, unit: SurveyUnit): { pos: Vec3; text: string; fitText?: string; fitClass?: string } | null {
  const a = g.attributes || {};
  const metric =
    typeof a.span_length_m === "number"
      ? `${formatLength(a.span_length_m, unit, 2)} • clr ${typeof a.min_clearance_m === "number" ? formatLength(a.min_clearance_m, unit, 2) : "?"}`
      : typeof a.length_m === "number"
      ? formatLength(a.length_m, unit, 2)
      : typeof a.eave_height_m === "number"
      ? `H ${formatLength(a.eave_height_m, unit, 2)}`
      : typeof a.height_m === "number"
      ? `H ${formatLength(a.height_m, unit, 2)}`
      : "";
  const fit = a.fit;
  const fitText = fit && fit.support_points > 0 ? `±${formatError(fit.rmse_3d_m, unit)}` : undefined;
  const fitClass = fit ? fitGradeStyle(fit.quality_grade).textClass : undefined;
  const text = metric ? `${g.label} (${metric})` : g.label;

  if (g.annotation_type === "obb" && g.geometry.center && g.geometry.size) {
    const [cx, cy, cz] = g.geometry.center;
    return { pos: [cx, cy, cz + g.geometry.size[2] * 0.5 + 0.55], text, fitText, fitClass };
  }
  const verts = g.geometry.vertices || [];
  if (verts.length === 0) return null;
  const mid = verts[Math.floor(verts.length / 2)];
  return { pos: [mid[0], mid[1], mid[2] + 0.65], text, fitText, fitClass };
}

function CalloutBadge({ pos, callout }: { pos: Vec3; callout: NonNullable<ReturnType<typeof getFeatureCallout>> }) {
  return (
    <Html position={pos} center>
      <div className="pointer-events-none whitespace-nowrap rounded-sm border border-[#323238] bg-[#0a0a0a] px-1.5 py-0.5 font-mono text-[10px] text-zinc-200">
        <span>{callout.text}</span>
        {callout.fitText && <span className={`ml-1.5 font-semibold ${callout.fitClass || "text-zinc-400"}`}>{callout.fitText}</span>}
      </div>
    </Html>
  );
}

export function GeometryOverlay({ setOrbitEnabled }: { setOrbitEnabled: (enabled: boolean) => void }) {
  const { camera, gl } = useThree();

  const {
    geometries, selectedId, selectedVertexIdx, selectGeometry, setSelectedVertexIndex, insertGeometryVertex,
    draftVertices, activeClass, classes, extendTargets, extendPreview, setExtendTargetFromClick,
  } = useLabelStore(
    useShallow((s) => ({
      geometries: s.geometries, selectedId: s.selectedGeometryId, selectedVertexIdx: s.selectedVertexIndex,
      selectGeometry: s.selectGeometry, setSelectedVertexIndex: s.setSelectedVertexIndex,
      insertGeometryVertex: s.insertGeometryVertex, draftVertices: s.draftVertices, activeClass: s.activeClass, classes: s.classes,
      extendTargets: s.extendTargets, extendPreview: s.extendPreview, setExtendTargetFromClick: s.setExtendTargetFromClick,
    }))
  );
  const { activeTool, showAiGhost, showFeatureLabels, showBoundingBoxes, visibleClasses, hoveredId, setHoveredGeometryId, cadCategoryFilter, isolateSelectedCad, profileSlice, displayUnit, flattenToGround, cloudMinZ } = useViewerStore(
    useShallow((s) => ({
      activeTool: s.activeTool, showAiGhost: s.showAiGhost, showFeatureLabels: s.showFeatureLabels,
      showBoundingBoxes: s.showBoundingBoxes, visibleClasses: s.visibleClasses, hoveredId: s.hoveredGeometryId,
      setHoveredGeometryId: s.setHoveredGeometryId, cadCategoryFilter: s.cadCategoryFilter,
      isolateSelectedCad: s.isolateSelectedCad, profileSlice: s.profileSlice, displayUnit: s.displayUnit,
      flattenToGround: s.flattenToGround, cloudMinZ: s.cloudData?.minZ ?? 0,
    }))
  );

  const { cadXrayMode, cadLineScale, stationFraction } = useDemoCadStore(
    useShallow((s) => ({ cadXrayMode: s.cadXrayMode, cadLineScale: s.cadLineScale, stationFraction: s.stationFraction }))
  );

  const isExtendMode = activeTool === "line_extend" || activeTool === "multiline_extend";
  const flatZ = cloudMinZ + 0.08;
  const toRenderPt = (v: Vec3): Vec3 => (flattenToGround ? [v[0], v[1], flatZ] : v);
  const dragStateRef = useRef<{
    kind: "vertex" | "obb"; geomId: string; classId: number; vertexIdx?: number;
    planeZ: number; startClientY: number; startPt: Vec3; prevGeom: GeometricAnnotationDTO;
  } | null>(null);

  useEffect(() => {
    const rc = new THREE.Raycaster(), ndc = new THREE.Vector2(), hitVec = new THREE.Vector3();
    const onMove = (e: PointerEvent) => {
      const drag = dragStateRef.current;
      if (!drag) return;
      const vState = useViewerStore.getState(), lState = useLabelStore.getState();
      if (e.shiftKey && drag.kind === "vertex" && drag.vertexIdx !== undefined) {
        const dz = (drag.startClientY - e.clientY) * 0.004;
        const zPt: Vec3 = [
          drag.startPt[0],
          drag.startPt[1],
          Math.round(Math.max(-20, Math.min(80, drag.startPt[2] + dz)) * 1000) / 1000,
        ];
        lState.moveGeometryVertexLocal(drag.geomId, drag.vertexIdx, zPt);
        return;
      }
      const rect = gl.domElement.getBoundingClientRect();
      ndc.set(((e.clientX - rect.left) / rect.width) * 2 - 1, -((e.clientY - rect.top) / rect.height) * 2 + 1);
      rc.setFromCamera(ndc, camera);
      if (!rc.ray.intersectPlane(new THREE.Plane(new THREE.Vector3(0, 0, 1), -drag.planeZ), hitVec)) return;

      let nextPt: Vec3 = [Math.round(hitVec.x * 1000) / 1000, Math.round(hitVec.y * 1000) / 1000, Math.round(drag.planeZ * 1000) / 1000];
      const osnap = vState.osnapEnabled ? findCadOsnap([rc.ray.origin.x, rc.ray.origin.y, rc.ray.origin.z], [rc.ray.direction.x, rc.ray.direction.y, rc.ray.direction.z], lState.geometries, 0.75, drag.geomId) : null;
      if (osnap) nextPt = osnap.point;
      else if (lState.snapToClass && vState.cloudDisplayMode !== "hidden" && vState.spatialIndex && vState.cloudData) {
        const sn = vState.spatialIndex.nearestPoint(nextPt[0], nextPt[1], nextPt[2], 0.95, vState.cloudData.classification, drag.classId > 0 ? drag.classId : null);
        if (sn) nextPt = [Math.round(sn.point[0] * 1000) / 1000, Math.round(sn.point[1] * 1000) / 1000, Math.round(sn.point[2] * 1000) / 1000];
      }
      if (vState.orthoMode && drag.kind === "vertex" && drag.vertexIdx !== undefined) {
        const verts = lState.geometries.find((item) => item.id === drag.geomId)?.geometry.vertices;
        if (verts && verts.length >= 2) nextPt = applyOrthoConstraint(verts[drag.vertexIdx > 0 ? drag.vertexIdx - 1 : 1], nextPt);
      }
      if (drag.kind === "vertex" && drag.vertexIdx !== undefined) lState.moveGeometryVertexLocal(drag.geomId, drag.vertexIdx, nextPt);
      else if (drag.kind === "obb") lState.moveGeometryObbLocal(drag.geomId, { center: nextPt });
    };
    const onUp = () => {
      const drag = dragStateRef.current;
      if (!drag) return;
      dragStateRef.current = null;
      setOrbitEnabled(true);
      const cur = useLabelStore.getState().geometries.find((item) => item.id === drag.geomId);
      if (cur && JSON.stringify(cur.geometry) !== JSON.stringify(drag.prevGeom.geometry)) {
        void useLabelStore.getState().commitGeometryEdit(drag.geomId, drag.prevGeom);
      }
    };
    const onEsc = (e: KeyboardEvent) => {
      const drag = dragStateRef.current;
      if (e.key !== "Escape" || !drag) return;
      e.preventDefault(); e.stopImmediatePropagation(); e.stopPropagation();
      dragStateRef.current = null; setOrbitEnabled(true);
      const ls = useLabelStore.getState();
      ls.restoreGeometryLocal(drag.prevGeom);
      ls.showHistoryToast("Cancelled edit");
    };
    window.addEventListener("pointermove", onMove);
    window.addEventListener("pointerup", onUp);
    window.addEventListener("keydown", onEsc, true);
    return () => { window.removeEventListener("pointermove", onMove); window.removeEventListener("pointerup", onUp); window.removeEventListener("keydown", onEsc, true); };
  }, [camera, gl, setOrbitEnabled]);

  const draftColor = findClassDef(classes, activeClass)?.hexColor || "#22d3ee";
  const visibleGeometries = geometries.filter(
    (g) => !(isolateSelectedCad && selectedId && g.id !== selectedId) && (showBoundingBoxes || g.annotation_type !== "obb") && visibleClasses[g.class_id] !== false && (cadCategoryFilter === "all" || g.class_id === cadCategoryFilter)
  );

  let sliceLinePts: [Vec3, Vec3] | null = null;
  let stationMarkerPt: Vec3 | null = null;
  if (profileSlice?.open) {
    const targetPoly = geometries.find((g) => g.id === profileSlice.geomId)?.geometry.vertices;
    if (profileSlice.mode === "longitudinal") {
      sliceLinePts = [profileSlice.start, profileSlice.end];
    } else if (targetPoly && targetPoly.length >= 2) {
      const sample = samplePolylineAtFraction(targetPoly, stationFraction);
      if (sample) {
        const px = -sample.tangent[1], py = sample.tangent[0];
        const m = sample.pos;
        stationMarkerPt = m;
        sliceLinePts = [[m[0] - px * 1.8, m[1] - py * 1.8, m[2]], [m[0] + px * 1.8, m[1] + py * 1.8, m[2]]];
      }
    } else {
      const [a, b] = [profileSlice.start, profileSlice.end];
      const mx = (a[0] + b[0]) * 0.5, my = (a[1] + b[1]) * 0.5, mz = (a[2] + b[2]) * 0.5;
      const dx = b[0] - a[0], dy = b[1] - a[1], len = Math.hypot(dx, dy) || 1, px = -dy / len, py = dx / len;
      stationMarkerPt = [mx, my, mz];
      sliceLinePts = [[mx - px * 1.8, my - py * 1.8, mz], [mx + px * 1.8, my + py * 1.8, mz]];
    }
  }

  return (
    <group>
      {visibleGeometries.map((g) => {
        const isSel = selectedId === g.id, isHov = hoveredId === g.id, ftype = g.geometry.feature_type || "", isRoof = ftype === "building_roofline";
        const baseColor = FEATURE_COLORS[ftype] || findClassDef(classes, g.class_id)?.hexColor || "#d97706";
        const color = isSel ? "#ffffff" : isHov ? "#fcd34d" : g.review_status === "approved" ? "#34d399" : g.review_status === "corrected" ? "#f59e0b" : baseColor;
        const ghost = showAiGhost && g.review_status === "corrected" ? g.original_geometry : null;
        const callout = (isSel || isHov) && showFeatureLabels ? getFeatureCallout(g, displayUnit) : null;

        if (g.annotation_type === "polyline" || g.annotation_type === "polygon") {
          const verts = g.geometry.vertices || [], isPoly = g.annotation_type === "polygon";
          if (verts.length < (isPoly ? 3 : 2)) return null;
          const linePts = (isPoly ? [...verts, verts[0]] : verts).map(toRenderPt);
          const gv = ghost?.vertices || [];
          const ghostPts = gv.length >= 2 ? (isPoly ? [...gv, gv[0]] : gv).map(toRenderPt) : null;
          const mids = !isExtendMode && isSel
            ? Array.from({ length: isPoly ? verts.length : verts.length - 1 }, (_, i) => {
                const a = verts[i], b = verts[(i + 1) % verts.length];
                const mPos: Vec3 = [(a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5, (a[2] + b[2]) * 0.5];
                return { insertAt: i + 1, pos: mPos, renderPos: toRenderPt(mPos) };
              })
            : [];

          const fillOp = STUDIO_FILL_OPACITY[ftype];
          return (
            <group key={g.id}>
              {isPoly && fillOp !== undefined && (
                <FilledPolyMesh
                  verts={linePts.slice(0, -1)}
                  color={baseColor}
                  opacity={fillOp}
                  renderOrder={cadXrayMode ? 11 : 1}
                />
              )}
              {ghostPts && <Line points={ghostPts} color="#fb7185" lineWidth={1.6} dashed dashSize={0.45} gapSize={0.3} />}
              <Line
                points={linePts} color={isSel ? "#ffffff" : color}
                lineWidth={(isSel ? 3.8 : isHov ? 3.2 : isRoof ? 1.8 : 2.5) * cadLineScale}
                dashed={isRoof || ftype === "contour_minor"} dashSize={0.5} gapSize={0.28}
                depthTest={!cadXrayMode} renderOrder={cadXrayMode ? 12 : 1}
                onPointerOver={(e) => { e.stopPropagation(); setHoveredGeometryId(g.id); }} onPointerOut={() => setHoveredGeometryId(null)}
                onClick={(e) => {
                  e.stopPropagation();
                  if (isExtendMode && !isPoly) {
                    const pFirst = verts[0], pLast = verts[verts.length - 1];
                    const dStart = Math.hypot(e.point.x - pFirst[0], e.point.y - pFirst[1], e.point.z - pFirst[2]);
                    const dEnd = Math.hypot(e.point.x - pLast[0], e.point.y - pLast[1], e.point.z - pLast[2]);
                    setExtendTargetFromClick(g.id, dStart < dEnd ? "start" : "end", activeTool === "multiline_extend", e.shiftKey);
                    return;
                  }
                  selectGeometry(g.id);
                }}
              />
              {verts.map((v, idx) => {
                const activeV = isSel && selectedVertexIdx === idx;
                return (
                  <mesh
                    key={idx} position={toRenderPt(v)} renderOrder={cadXrayMode ? 13 : 2}
                    onPointerOver={(e) => { e.stopPropagation(); setHoveredGeometryId(g.id); }} onPointerOut={() => setHoveredGeometryId(null)}
                    onPointerDown={(e) => {
                      e.stopPropagation();
                      if (isExtendMode && !isPoly) {
                        const chosenEnd = idx === 0 ? "start" : idx === verts.length - 1 ? "end" : idx < verts.length * 0.5 ? "start" : "end";
                        setExtendTargetFromClick(g.id, chosenEnd, activeTool === "multiline_extend", e.shiftKey);
                        return;
                      }
                      if (!isSel) { selectGeometry(g.id); setSelectedVertexIndex(idx); return; }
                      setSelectedVertexIndex(idx); setOrbitEnabled(false);
                      dragStateRef.current = { kind: "vertex", geomId: g.id, classId: g.class_id, vertexIdx: idx, planeZ: v[2], startClientY: e.clientY, startPt: [...v] as Vec3, prevGeom: structuredClone(g) };
                    }}
                  >
                    <sphereGeometry args={[(isSel ? (activeV ? 0.22 : 0.14) : 0.08) * cadLineScale, 14, 14]} />
                    <meshBasicMaterial color={activeV ? "#f59e0b" : isSel ? "#ffffff" : baseColor} depthTest={!cadXrayMode} />
                  </mesh>
                );
              })}
              {mids.map((m, idx) => (
                <mesh key={`mid-${idx}`} position={m.renderPos} onPointerDown={(e) => { e.stopPropagation(); void insertGeometryVertex(g.id, m.insertAt, m.pos); }}>
                  <sphereGeometry args={[0.15, 10, 10]} /><meshBasicMaterial color="#d97706" transparent opacity={0.7} />
                </mesh>
              ))}
              {VERTICAL_ASSET_TYPES.has(ftype) && linePts[0] && (
                <mesh position={[linePts[0][0], linePts[0][1], linePts[0][2] + 0.03]} renderOrder={cadXrayMode ? 12 : 2}>
                  <ringGeometry args={[0.22, 0.38, 18]} />
                  <meshBasicMaterial color={color} side={THREE.DoubleSide} depthTest={!cadXrayMode} />
                </mesh>
              )}
              {LIGHT_OR_SIGNAL_TYPES.has(ftype) && linePts[linePts.length - 1] && (
                <mesh position={linePts[linePts.length - 1]} renderOrder={cadXrayMode ? 13 : 3}>
                  <sphereGeometry args={[ftype === "traffic_signal" ? 0.28 : 0.22, 14, 14]} />
                  <meshBasicMaterial color={color} depthTest={!cadXrayMode} />
                </mesh>
              )}
              {ftype === "traffic_sign" && linePts[linePts.length - 1] && (
                <mesh position={linePts[linePts.length - 1]} rotation={[0, Number((g.attributes as Record<string, unknown>)?.panel_yaw || 0), 0]} renderOrder={cadXrayMode ? 13 : 3}>
                  <boxGeometry args={[0.50, 0.08, 0.50]} />
                  <meshBasicMaterial color={color} depthTest={!cadXrayMode} />
                </mesh>
              )}
              {callout && <CalloutBadge pos={toRenderPt(callout.pos)} callout={callout} />}
            </group>
          );
        }

        if (g.annotation_type === "obb") {
          const c = g.geometry.center || [0, 0, 0], s = g.geometry.size || [1, 1, 1], yaw = g.geometry.yaw || 0;
          const renderCenter: Vec3 = flattenToGround ? [c[0], c[1], flatZ] : c;
          const renderSize: Vec3 = flattenToGround ? [s[0], s[1], 0.06] : s;
          return (
            <group key={g.id}>
              {ghost?.center && ghost?.size && (
                <mesh position={flattenToGround ? [ghost.center[0], ghost.center[1], flatZ] : ghost.center} rotation={[0, 0, ghost.yaw || 0]}>
                  <boxGeometry args={flattenToGround ? [ghost.size[0], ghost.size[1], 0.06] : ghost.size} />
                  <meshBasicMaterial color="#fb7185" wireframe transparent opacity={0.5} />
                </mesh>
              )}
              <group
                position={renderCenter} rotation={[0, 0, yaw]}
                onPointerOver={(e) => { e.stopPropagation(); setHoveredGeometryId(g.id); }} onPointerOut={() => setHoveredGeometryId(null)}
                onClick={(e) => { e.stopPropagation(); selectGeometry(g.id); }}
              >
                <mesh><boxGeometry args={renderSize} /><meshBasicMaterial color={color} transparent opacity={isSel ? 0.28 : isHov ? 0.22 : 0.14} depthWrite={false} /></mesh>
                <mesh><boxGeometry args={renderSize} /><meshBasicMaterial color={color} wireframe /></mesh>
                {g.class_id === 7 && <mesh position={[0, 0, -renderSize[2] * 0.5 + 0.04]}><ringGeometry args={[0.25, 0.38, 20]} /><meshBasicMaterial color={color} side={THREE.DoubleSide} /></mesh>}
                {isSel && (
                  <mesh onPointerDown={(e) => { e.stopPropagation(); setOrbitEnabled(false); dragStateRef.current = { kind: "obb", geomId: g.id, classId: g.class_id, planeZ: c[2], startClientY: e.clientY, startPt: [...c] as Vec3, prevGeom: structuredClone(g) }; }}>
                    <sphereGeometry args={[0.32, 14, 14]} /><meshBasicMaterial color="#f59e0b" />
                  </mesh>
                )}
              </group>
              {callout && <CalloutBadge pos={toRenderPt(callout.pos)} callout={callout} />}
            </group>
          );
        }
        return null;
      })}

      {sliceLinePts && <Line points={sliceLinePts} color="#22d3ee" lineWidth={3} dashed dashSize={0.2} gapSize={0.14} depthTest={false} renderOrder={20} />}
      {stationMarkerPt && (
        <mesh position={stationMarkerPt} renderOrder={21}>
          <sphereGeometry args={[0.14, 14, 14]} />
          <meshBasicMaterial color="#22d3ee" depthTest={false} />
        </mesh>
      )}

      {draftVertices.length > 0 && (
        <group>
          {draftVertices.map((v, i) => <mesh key={i} position={v}><sphereGeometry args={[0.22, 10, 10]} /><meshBasicMaterial color={draftColor} /></mesh>)}
          {draftVertices.length >= 2 && (
            <Line points={activeTool === "polygon" && draftVertices.length >= 3 ? [...draftVertices, draftVertices[0]] : draftVertices} color={draftColor} lineWidth={2.5} dashed dashSize={0.5} gapSize={0.3} />
          )}
        </group>
      )}

      {isExtendMode && extendTargets.length > 0 && (
        <group>
          {extendTargets.map((t) => {
            const p0 = toRenderPt(t.anchor);
            const pTip = toRenderPt([
              t.anchor[0] + t.tangent2D[0] * 1.15,
              t.anchor[1] + t.tangent2D[1] * 1.15,
              t.anchor[2] + t.slopeZ * 1.15,
            ]);
            return (
              <group key={`ext-target-${t.geomId}`}>
                <mesh position={[p0[0], p0[1], p0[2] + 0.04]} renderOrder={22}>
                  <ringGeometry args={[0.26, 0.44, 24]} />
                  <meshBasicMaterial color="#10b981" side={THREE.DoubleSide} depthTest={false} />
                </mesh>
                <mesh position={p0} renderOrder={23}>
                  <sphereGeometry args={[0.16, 12, 12]} />
                  <meshBasicMaterial color="#34d399" depthTest={false} />
                </mesh>
                <Line points={[p0, pTip]} color="#34d399" lineWidth={3} depthTest={false} renderOrder={22} />
              </group>
            );
          })}

          {extendPreview?.stationTicks.map(([a, b], idx) => (
            <Line
              key={`ext-tick-${idx}`}
              points={[toRenderPt(a), toRenderPt(b)]}
              color="#22d3ee"
              lineWidth={1.6}
              dashed
              dashSize={0.24}
              gapSize={0.14}
              transparent
              opacity={0.75}
              depthTest={false}
              renderOrder={20}
            />
          ))}

          {extendPreview?.tracks.map((tr) => {
            if (tr.added.length === 0) return null;
            const pts = [tr.anchor, ...tr.added].map(toRenderPt);
            const lastPt = pts[pts.length - 1];
            return (
              <group key={`ext-track-${tr.geomId}`}>
                <Line
                  points={pts}
                  color={tr.colorHint}
                  lineWidth={3.2}
                  dashed
                  dashSize={0.44}
                  gapSize={0.22}
                  depthTest={false}
                  renderOrder={21}
                />
                {tr.added.map((stPt, sIdx) => (
                  <mesh key={sIdx} position={toRenderPt(stPt)} renderOrder={22}>
                    <sphereGeometry args={[0.09, 8, 8]} />
                    <meshBasicMaterial color={tr.colorHint} depthTest={false} />
                  </mesh>
                ))}
                {tr.stopReason === "bridged" && (
                  <group position={lastPt}>
                    <mesh renderOrder={23}>
                      <sphereGeometry args={[0.22, 14, 14]} />
                      <meshBasicMaterial color="#10b981" depthTest={false} />
                    </mesh>
                    <Html position={[0, 0, 0.55]} center>
                      <div className="pointer-events-none whitespace-nowrap rounded-sm border border-emerald-500/80 bg-[#0a0a0a] px-1.5 py-0.5 font-mono text-[9px] font-bold text-emerald-300 shadow">
                        BRIDGE
                      </div>
                    </Html>
                  </group>
                )}
              </group>
            );
          })}

          {(() => {
            const masterTrack =
              extendPreview?.tracks.find((tr) => tr.geomId === extendPreview.masterGeomId && tr.added.length > 0) ||
              extendPreview?.tracks.find((tr) => tr.added.length > 0);
            if (!masterTrack || !extendPreview) return null;
            const tip = toRenderPt(masterTrack.added[masterTrack.added.length - 1]);
            const activeCount = extendPreview.tracks.filter((tr) => tr.added.length > 0).length;
            return (
              <Html position={[tip[0], tip[1], tip[2] + 0.72]} center>
                <div className="pointer-events-none whitespace-nowrap rounded-sm border border-emerald-500/75 bg-[#0a0a0a]/95 px-2 py-0.5 font-mono text-[10px] font-semibold tabular-nums text-emerald-300 shadow-lg">
                  +{formatLength(extendPreview.totalAddedLengthM, displayUnit, 1)} • {activeCount} line{activeCount > 1 ? "s" : ""} • Enter / Click
                </div>
              </Html>
            );
          })()}
        </group>
      )}
    </group>
  );
}
