"use client";

import React, { useEffect, useRef } from "react";
import * as THREE from "three";
import { useThree } from "@react-three/fiber";
import { Html, Line } from "@react-three/drei";

import { GeometricAnnotationDTO } from "@/lib/api";
import { CLASS_BY_ID } from "@/lib/classes";
import { applyOrthoConstraint, findCadOsnap } from "@/lib/osnap";
import { Vec3 } from "@/lib/spatial";
import { fitGradeStyle, formatError, formatLength, SurveyUnit } from "@/lib/units";
import { useLabelStore } from "@/stores/labelStore";
import { useViewerStore } from "@/stores/viewerStore";

interface GeometryOverlayProps {
  setOrbitEnabled: (enabled: boolean) => void;
}

function getFeatureCallout(
  g: GeometricAnnotationDTO,
  unit: SurveyUnit
): { pos: Vec3; text: string; fitText?: string; fitClass?: string } | null {
  const attrs = g.attributes || {};
  let metric = "";
  if (typeof attrs.span_length_m === "number") {
    metric = `${formatLength(attrs.span_length_m, unit, 2)} • clr ${
      typeof attrs.min_clearance_m === "number" ? formatLength(attrs.min_clearance_m, unit, 2) : "?"
    }`;
  } else if (typeof attrs.length_m === "number") {
    metric = formatLength(attrs.length_m, unit, 2);
  } else if (typeof attrs.eave_height_m === "number") {
    metric = `H ${formatLength(attrs.eave_height_m, unit, 2)}`;
  } else if (typeof attrs.height_m === "number") {
    metric = `H ${formatLength(attrs.height_m, unit, 2)}`;
  }

  const fit = attrs.fit;
  const fitText =
    fit && fit.support_points > 0 ? `±${formatError(fit.rmse_3d_m, unit)}` : undefined;
  const fitClass = fit ? fitGradeStyle(fit.quality_grade).textClass : undefined;
  const text = metric ? `${g.label} (${metric})` : g.label;

  if (g.annotation_type === "obb" && g.geometry.center && g.geometry.size) {
    const c = g.geometry.center;
    const s = g.geometry.size;
    return {
      pos: [c[0], c[1], c[2] + s[2] * 0.5 + 0.55],
      text,
      fitText,
      fitClass,
    };
  }
  const verts = g.geometry.vertices || [];
  if (verts.length > 0) {
    const mid = verts[Math.floor(verts.length / 2)];
    return {
      pos: [mid[0], mid[1], mid[2] + 0.65],
      text,
      fitText,
      fitClass,
    };
  }
  return null;
}

export function GeometryOverlay({ setOrbitEnabled }: GeometryOverlayProps) {
  const { camera, gl } = useThree();

  const geometries = useLabelStore((s) => s.geometries);
  const selectedId = useLabelStore((s) => s.selectedGeometryId);
  const selectedVertexIdx = useLabelStore((s) => s.selectedVertexIndex);
  const selectGeometry = useLabelStore((s) => s.selectGeometry);
  const setSelectedVertexIndex = useLabelStore((s) => s.setSelectedVertexIndex);
  const insertGeometryVertex = useLabelStore((s) => s.insertGeometryVertex);
  const draftVertices = useLabelStore((s) => s.draftVertices);
  const activeClass = useLabelStore((s) => s.activeClass);

  const activeTool = useViewerStore((s) => s.activeTool);
  const showAiGhost = useViewerStore((s) => s.showAiGhost);
  const showFeatureLabels = useViewerStore((s) => s.showFeatureLabels);
  const hoveredId = useViewerStore((s) => s.hoveredGeometryId);
  const setHoveredGeometryId = useViewerStore((s) => s.setHoveredGeometryId);
  const cadCategoryFilter = useViewerStore((s) => s.cadCategoryFilter);
  const isolateSelectedCad = useViewerStore((s) => s.isolateSelectedCad);
  const profileSlice = useViewerStore((s) => s.profileSlice);
  const displayUnit = useViewerStore((s) => s.displayUnit);
  const flattenToGround = useViewerStore((s) => s.flattenToGround);
  const cloudMinZ = useViewerStore((s) => s.cloudData?.minZ ?? 0);
  const flatZ = cloudMinZ + 0.08;
  const toRenderPt = (v: Vec3): Vec3 => (flattenToGround ? [v[0], v[1], flatZ] : v);

  const dragStateRef = useRef<{
    kind: "vertex" | "obb";
    geomId: string;
    classId: number;
    vertexIdx?: number;
    planeZ: number;
  } | null>(null);

  useEffect(() => {
    const raycaster = new THREE.Raycaster();
    const ndc = new THREE.Vector2();
    const hitVec = new THREE.Vector3();

    const onMove = (e: PointerEvent) => {
      const drag = dragStateRef.current;
      if (!drag) return;
      const rect = gl.domElement.getBoundingClientRect();
      ndc.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
      ndc.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
      raycaster.setFromCamera(ndc, camera);

      const plane = new THREE.Plane(new THREE.Vector3(0, 0, 1), -drag.planeZ);
      const ok = raycaster.ray.intersectPlane(plane, hitVec);
      if (!ok) return;

      let nextPt: Vec3 = [
        Math.round(hitVec.x * 1000) / 1000,
        Math.round(hitVec.y * 1000) / 1000,
        Math.round(drag.planeZ * 1000) / 1000,
      ];

      const vState = useViewerStore.getState();
      const lState = useLabelStore.getState();

      const o: Vec3 = [raycaster.ray.origin.x, raycaster.ray.origin.y, raycaster.ray.origin.z];
      const d: Vec3 = [raycaster.ray.direction.x, raycaster.ray.direction.y, raycaster.ray.direction.z];
      const osnap = vState.osnapEnabled
        ? findCadOsnap(o, d, lState.geometries, 0.75, drag.geomId)
        : null;

      if (osnap) {
        nextPt = osnap.point;
      } else if (lState.snapToClass && vState.cloudDisplayMode !== "hidden" && vState.spatialIndex && vState.cloudData) {
        const snapped = vState.spatialIndex.nearestPoint(
          nextPt[0],
          nextPt[1],
          nextPt[2],
          0.95,
          vState.cloudData.classification,
          drag.classId > 0 ? drag.classId : null
        );
        if (snapped) {
          nextPt = [
            Math.round(snapped.point[0] * 1000) / 1000,
            Math.round(snapped.point[1] * 1000) / 1000,
            Math.round(snapped.point[2] * 1000) / 1000,
          ];
        }
      }

      if (vState.orthoMode && drag.kind === "vertex" && drag.vertexIdx !== undefined) {
        const targetGeom = lState.geometries.find((item) => item.id === drag.geomId);
        const verts = targetGeom?.geometry.vertices;
        if (verts && verts.length >= 2) {
          const anchorIdx = drag.vertexIdx > 0 ? drag.vertexIdx - 1 : 1;
          nextPt = applyOrthoConstraint(verts[anchorIdx], nextPt);
        }
      }

      if (drag.kind === "vertex" && drag.vertexIdx !== undefined) {
        lState.moveGeometryVertexLocal(drag.geomId, drag.vertexIdx, nextPt);
      } else if (drag.kind === "obb") {
        lState.moveGeometryObbLocal(drag.geomId, { center: nextPt });
      }
    };

    const onUp = () => {
      const drag = dragStateRef.current;
      if (!drag) return;
      dragStateRef.current = null;
      setOrbitEnabled(true);
      void useLabelStore.getState().commitGeometryEdit(drag.geomId);
    };

    window.addEventListener("pointermove", onMove);
    window.addEventListener("pointerup", onUp);
    return () => {
      window.removeEventListener("pointermove", onMove);
      window.removeEventListener("pointerup", onUp);
    };
  }, [camera, gl, setOrbitEnabled]);

  const draftColor = CLASS_BY_ID[activeClass]?.hexColor || "#22d3ee";

  const visibleGeometries = geometries.filter((g) => {
    if (isolateSelectedCad && selectedId && g.id !== selectedId) return false;
    if (cadCategoryFilter !== "all" && g.class_id !== cadCategoryFilter) return false;
    return true;
  });

  // Compute 3D profile slice corridor endpoints if open
  let sliceLinePts: [Vec3, Vec3] | null = null;
  if (profileSlice?.open) {
    const [a, b] = [profileSlice.start, profileSlice.end];
    if (profileSlice.mode === "longitudinal") {
      sliceLinePts = [a, b];
    } else {
      const mx = (a[0] + b[0]) * 0.5;
      const my = (a[1] + b[1]) * 0.5;
      const mz = (a[2] + b[2]) * 0.5;
      const dx = b[0] - a[0];
      const dy = b[1] - a[1];
      const len = Math.hypot(dx, dy) || 1;
      const px = -dy / len;
      const py = dx / len;
      sliceLinePts = [
        [mx - px * 6, my - py * 6, mz],
        [mx + px * 6, my + py * 6, mz],
      ];
    }
  }

  return (
    <group>
      {visibleGeometries.map((g) => {
        const isSelected = selectedId === g.id;
        const isHovered = hoveredId === g.id;
        const ftype = g.geometry.feature_type || "";
        const isRoofline = ftype === "building_roofline";
        const baseColor =
          ftype === "edge_of_pavement"
            ? "#38bdf8"
            : ftype === "curb_flowline"
            ? "#f59e0b"
            : ftype === "back_of_curb"
            ? "#facc15"
            : isRoofline
            ? "#38bdf8"
            : CLASS_BY_ID[g.class_id]?.hexColor || "#d97706";
        const color = isSelected
          ? "#ffffff"
          : isHovered
          ? "#fcd34d"
          : g.review_status === "approved"
          ? "#34d399"
          : g.review_status === "corrected"
          ? "#f59e0b"
          : baseColor;

        const ghost =
          showAiGhost && g.review_status === "corrected" && g.original_geometry
            ? g.original_geometry
            : null;
        const callout = showFeatureLabels || isSelected || isHovered ? getFeatureCallout(g, displayUnit) : null;

        if (g.annotation_type === "polyline" || g.annotation_type === "polygon") {
          const verts = g.geometry.vertices || [];
          if (verts.length < (g.annotation_type === "polygon" ? 3 : 2)) return null;
          const rawLinePts = g.annotation_type === "polygon" ? [...verts, verts[0]] : verts;
          const linePts = rawLinePts.map(toRenderPt);
          const ghostVerts = ghost?.vertices || [];
          const rawGhostPts =
            ghostVerts.length >= 2
              ? g.annotation_type === "polygon"
                ? [...ghostVerts, ghostVerts[0]]
                : ghostVerts
              : null;
          const ghostPts = rawGhostPts ? rawGhostPts.map(toRenderPt) : null;

          const midpoints: { insertAt: number; pos: Vec3; renderPos: Vec3 }[] = [];
          if (isSelected) {
            const segCount = g.annotation_type === "polygon" ? verts.length : verts.length - 1;
            for (let i = 0; i < segCount; i++) {
              const a = verts[i];
              const b = verts[(i + 1) % verts.length];
              const mPos: Vec3 = [(a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5, (a[2] + b[2]) * 0.5];
              midpoints.push({
                insertAt: i + 1,
                pos: mPos,
                renderPos: toRenderPt(mPos),
              });
            }
          }

          return (
            <group key={g.id}>
              {ghostPts && (
                <Line points={ghostPts} color="#fb7185" lineWidth={1.6} dashed dashSize={0.45} gapSize={0.3} />
              )}

              <Line
                points={linePts}
                color={color}
                lineWidth={isSelected ? 4.2 : isHovered ? 3.5 : isRoofline ? 2.0 : 2.6}
                dashed={isRoofline}
                dashSize={0.5}
                gapSize={0.28}
                onPointerOver={(e) => {
                  e.stopPropagation();
                  setHoveredGeometryId(g.id);
                }}
                onPointerOut={() => setHoveredGeometryId(null)}
                onClick={(e) => {
                  e.stopPropagation();
                  selectGeometry(g.id);
                }}
              />

              {verts.map((v, idx) => {
                const isActiveVert = isSelected && selectedVertexIdx === idx;
                return (
                  <mesh
                    key={idx}
                    position={toRenderPt(v)}
                    onPointerOver={(e) => {
                      e.stopPropagation();
                      setHoveredGeometryId(g.id);
                    }}
                    onPointerOut={() => setHoveredGeometryId(null)}
                    onPointerDown={(e) => {
                      e.stopPropagation();
                      if (!isSelected) {
                        selectGeometry(g.id);
                        setSelectedVertexIndex(idx);
                        return;
                      }
                      setSelectedVertexIndex(idx);
                      setOrbitEnabled(false);
                      dragStateRef.current = {
                        kind: "vertex",
                        geomId: g.id,
                        classId: g.class_id,
                        vertexIdx: idx,
                        planeZ: v[2],
                      };
                    }}
                  >
                    <sphereGeometry args={[isSelected ? (isActiveVert ? 0.34 : 0.24) : 0.12, 14, 14]} />
                    <meshBasicMaterial
                      color={isActiveVert ? "#f59e0b" : isSelected ? "#ffffff" : baseColor}
                    />
                  </mesh>
                );
              })}

              {midpoints.map((m, idx) => (
                <mesh
                  key={`mid-${idx}`}
                  position={m.renderPos}
                  onPointerDown={(e) => {
                    e.stopPropagation();
                    void insertGeometryVertex(g.id, m.insertAt, m.pos);
                  }}
                >
                  <sphereGeometry args={[0.15, 10, 10]} />
                  <meshBasicMaterial color="#d97706" transparent opacity={0.7} />
                </mesh>
              ))}

              {callout && (
                <Html position={toRenderPt(callout.pos)} center>
                  <div className="pointer-events-none rounded-sm border border-[#323238] bg-[#0a0a0a] px-1.5 py-0.5 font-mono text-[10px] text-zinc-200 whitespace-nowrap">
                    <span>{callout.text}</span>
                    {callout.fitText && (
                      <span className={`ml-1.5 font-semibold ${callout.fitClass || "text-zinc-400"}`}>
                        {callout.fitText}
                      </span>
                    )}
                  </div>
                </Html>
              )}
            </group>
          );
        }

        if (g.annotation_type === "obb") {
          const center = g.geometry.center || [0, 0, 0];
          const size = g.geometry.size || [1, 1, 1];
          const yaw = g.geometry.yaw || 0;
          const renderCenter: Vec3 = flattenToGround ? [center[0], center[1], flatZ] : center;
          const renderSize: Vec3 = flattenToGround ? [size[0], size[1], 0.06] : size;
          const ghostCenter: Vec3 | null = ghost?.center
            ? flattenToGround
              ? [ghost.center[0], ghost.center[1], flatZ]
              : ghost.center
            : null;
          const ghostSize: Vec3 | null = ghost?.size
            ? flattenToGround
              ? [ghost.size[0], ghost.size[1], 0.06]
              : ghost.size
            : null;
          return (
            <group key={g.id}>
              {ghostCenter && ghostSize && (
                <mesh position={ghostCenter} rotation={[0, 0, ghost?.yaw || 0]}>
                  <boxGeometry args={ghostSize} />
                  <meshBasicMaterial color="#fb7185" wireframe transparent opacity={0.5} />
                </mesh>
              )}

              <group
                position={renderCenter}
                rotation={[0, 0, yaw]}
                onPointerOver={(e) => {
                  e.stopPropagation();
                  setHoveredGeometryId(g.id);
                }}
                onPointerOut={() => setHoveredGeometryId(null)}
                onClick={(e) => {
                  e.stopPropagation();
                  selectGeometry(g.id);
                }}
              >
                <mesh>
                  <boxGeometry args={renderSize} />
                  <meshBasicMaterial
                    color={color}
                    transparent
                    opacity={isSelected ? 0.28 : isHovered ? 0.22 : 0.14}
                    depthWrite={false}
                  />
                </mesh>
                <mesh>
                  <boxGeometry args={renderSize} />
                  <meshBasicMaterial color={color} wireframe />
                </mesh>

                {g.class_id === 7 && (
                  <mesh position={[0, 0, -renderSize[2] * 0.5 + 0.04]}>
                    <ringGeometry args={[0.25, 0.38, 20]} />
                    <meshBasicMaterial color={color} side={THREE.DoubleSide} />
                  </mesh>
                )}

                {isSelected && (
                  <mesh
                    onPointerDown={(e) => {
                      e.stopPropagation();
                      setOrbitEnabled(false);
                      dragStateRef.current = {
                        kind: "obb",
                        geomId: g.id,
                        classId: g.class_id,
                        planeZ: center[2],
                      };
                    }}
                  >
                    <sphereGeometry args={[0.32, 14, 14]} />
                    <meshBasicMaterial color="#f59e0b" />
                  </mesh>
                )}
              </group>

              {callout && (
                <Html position={toRenderPt(callout.pos)} center>
                  <div className="pointer-events-none rounded-sm border border-[#323238] bg-[#0a0a0a] px-1.5 py-0.5 font-mono text-[10px] text-zinc-200 whitespace-nowrap">
                    <span>{callout.text}</span>
                    {callout.fitText && (
                      <span className={`ml-1.5 font-semibold ${callout.fitClass || "text-zinc-400"}`}>
                        {callout.fitText}
                      </span>
                    )}
                  </div>
                </Html>
              )}
            </group>
          );
        }
        return null;
      })}

      {/* 3D Profile Slice Indicator */}
      {sliceLinePts && (
        <Line points={sliceLinePts} color="#f59e0b" lineWidth={3} dashed dashSize={0.5} gapSize={0.3} />
      )}

      {/* Draft polyline / polygon vertices */}
      {draftVertices.length > 0 && (
        <group>
          {draftVertices.map((v, i) => (
            <mesh key={i} position={v}>
              <sphereGeometry args={[0.22, 10, 10]} />
              <meshBasicMaterial color={draftColor} />
            </mesh>
          ))}
          {draftVertices.length >= 2 && (
            <Line
              points={
                activeTool === "polygon" && draftVertices.length >= 3
                  ? [...draftVertices, draftVertices[0]]
                  : draftVertices
              }
              color={draftColor}
              lineWidth={2.5}
              dashed
              dashSize={0.5}
              gapSize={0.3}
            />
          )}
        </group>
      )}
    </group>
  );
}
