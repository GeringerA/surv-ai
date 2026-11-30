"use client";

import React, { useEffect, useMemo, useRef, useState } from "react";
import * as THREE from "three";
import { useFrame, useThree } from "@react-three/fiber";
import { Html, Line } from "@react-three/drei";

import {
  POINT_CLOUD_FRAGMENT_SHADER,
  POINT_CLOUD_VERTEX_SHADER,
} from "@/components/canvas/PointCloudShaders";
import { CLASS_BY_ID, CLASS_DEFINITIONS } from "@/lib/classes";
import { registerLassoSelector } from "@/lib/lassoBridge";
import { applyOrthoConstraint, findCadOsnap, OsnapHit } from "@/lib/osnap";
import { Vec3 } from "@/lib/spatial";
import { formatBearing, formatLength } from "@/lib/units";
import { useLabelStore } from "@/stores/labelStore";
import { ColorMode, useViewerStore } from "@/stores/viewerStore";

const COLOR_MODE_MAP: Record<ColorMode, number> = {
  rgb: 0,
  elevation: 1,
  intensity: 2,
  classification: 3,
  confidence: 4,
  consensus: 5,
};

interface PointCloudMeshProps {
  setOrbitEnabled: (enabled: boolean) => void;
}

export function PointCloudMesh({ setOrbitEnabled }: PointCloudMeshProps) {
  const { camera, size, gl } = useThree();

  const cloudData = useViewerStore((s) => s.cloudData);
  const spatialIndex = useViewerStore((s) => s.spatialIndex);
  const labelRevision = useViewerStore((s) => s.labelRevision);
  const colorMode = useViewerStore((s) => s.colorMode);
  const pointSize = useViewerStore((s) => s.pointSize);
  const clipZRange = useViewerStore((s) => s.clipZRange);
  const visibleClasses = useViewerStore((s) => s.visibleClasses);
  const cloudDisplayMode = useViewerStore((s) => s.cloudDisplayMode);
  const limitBox = useViewerStore((s) => s.limitBox);
  const flattenToGround = useViewerStore((s) => s.flattenToGround);
  const activeTool = useViewerStore((s) => s.activeTool);
  const measurePoints = useViewerStore((s) => s.measurePoints);
  const displayUnit = useViewerStore((s) => s.displayUnit);
  const orthoMode = useViewerStore((s) => s.orthoMode);

  const activeClass = useLabelStore((s) => s.activeClass);
  const brushRadius = useLabelStore((s) => s.brushRadius);
  const brushMode = useLabelStore((s) => s.brushMode);
  const snapToClass = useLabelStore((s) => s.snapToClass);
  const orthoSnapEnabled = useLabelStore((s) => s.orthoSnapEnabled);
  const autoTraceEnabled = useLabelStore((s) => s.autoTraceEnabled);
  const draftVertices = useLabelStore((s) => s.draftVertices);

  const [hoverPoint, setHoverPoint] = useState<Vec3 | null>(null);
  const [activeOsnap, setActiveOsnap] = useState<OsnapHit | null>(null);
  const rightClickRef = useRef<{ x: number; y: number } | null>(null);
  const lastHoverMoveRef = useRef<number>(0);
  const paintingRef = useRef(false);
  const paintStrokeRef = useRef<{
    indices: number[];
    prev: number[];
    next: number[];
    seen: Set<number>;
  } | null>(null);

  const materialRef = useRef<THREE.ShaderMaterial | null>(null);
  const shaderArgs = useMemo(() => {
    const palette = CLASS_DEFINITIONS.map(
      (c) => new THREE.Vector3(c.rgbFloat[0], c.rgbFloat[1], c.rgbFloat[2])
    );
    const visible = CLASS_DEFINITIONS.map(() => 1.0);
    return {
      vertexShader: POINT_CLOUD_VERTEX_SHADER,
      fragmentShader: POINT_CLOUD_FRAGMENT_SHADER,
      uniforms: {
        uPointSize: { value: 3.2 },
        uPixelRatio: { value: typeof window !== "undefined" ? Math.min(window.devicePixelRatio, 1.5) : 1.0 },
        uClipMinZ: { value: -50.0 },
        uClipMaxZ: { value: 100.0 },
        uMinZ: { value: 0.0 },
        uMaxZ: { value: 12.0 },
        uColorMode: { value: 3 },
        uClassVisible: { value: visible },
        uClassPalette: { value: palette },
        uScanActive: { value: 0 },
        uScanX: { value: 0.0 },
        uCloudDim: { value: 1.0 },
        uLimitBoxActive: { value: 0 },
        uLimitBoxMin: { value: new THREE.Vector3(-1e6, -1e6, -1e6) },
        uLimitBoxMax: { value: new THREE.Vector3(1e6, 1e6, 1e6) },
        uFlattenActive: { value: 0 },
        uFlattenZ: { value: 0.0 },
      },
    };
  }, []);

  // Build BufferGeometry whenever cloudData swaps
  const geometry = useMemo(() => {
    if (!cloudData) return null;
    const geom = new THREE.BufferGeometry();
    geom.setAttribute("position", new THREE.BufferAttribute(cloudData.positions, 3));
    geom.setAttribute("aRgb", new THREE.BufferAttribute(cloudData.rgb, 3, true));
    geom.setAttribute("aIntensity", new THREE.BufferAttribute(cloudData.intensity, 1));

    const clsFloat = new Float32Array(cloudData.pointCount);
    for (let i = 0; i < cloudData.pointCount; i++) clsFloat[i] = cloudData.classification[i];
    geom.setAttribute("aClass", new THREE.BufferAttribute(clsFloat, 1));

    geom.setAttribute("aConfidence", new THREE.BufferAttribute(cloudData.confidence, 1));

    const disFloat = new Float32Array(cloudData.pointCount);
    for (let i = 0; i < cloudData.pointCount; i++) disFloat[i] = cloudData.disagreement[i];
    geom.setAttribute("aDisagree", new THREE.BufferAttribute(disFloat, 1));

    geom.computeBoundingSphere();
    return geom;
  }, [cloudData]);

  // Sync label edits into GPU attribute buffer without recreating geometry
  useEffect(() => {
    if (!geometry || !cloudData) return;
    const attr = geometry.getAttribute("aClass") as THREE.BufferAttribute;
    if (!attr) return;
    const arr = attr.array as Float32Array;
    const cls = cloudData.classification;
    for (let i = 0; i < cls.length; i++) arr[i] = cls[i];
    attr.needsUpdate = true;

    const confAttr = geometry.getAttribute("aConfidence") as THREE.BufferAttribute;
    if (confAttr) {
      (confAttr.array as Float32Array).set(cloudData.confidence);
      confAttr.needsUpdate = true;
    }
    const disAttr = geometry.getAttribute("aDisagree") as THREE.BufferAttribute;
    if (disAttr) {
      const dArr = disAttr.array as Float32Array;
      for (let i = 0; i < cloudData.disagreement.length; i++) {
        dArr[i] = cloudData.disagreement[i];
      }
      disAttr.needsUpdate = true;
    }
  }, [geometry, cloudData, labelRevision]);

  // Sync shader uniforms
  useEffect(() => {
    const mat = materialRef.current;
    if (!mat) return;
    mat.uniforms.uColorMode.value = COLOR_MODE_MAP[colorMode];
    mat.uniforms.uPointSize.value = pointSize;
    mat.uniforms.uClipMinZ.value = clipZRange[0];
    mat.uniforms.uClipMaxZ.value = clipZRange[1];
    mat.uniforms.uCloudDim.value =
      cloudDisplayMode === "dimmed" && !limitBox?.enabled ? 0.28 : 1.0;
    if (limitBox?.enabled) {
      mat.uniforms.uLimitBoxActive.value = 1;
      (mat.uniforms.uLimitBoxMin.value as THREE.Vector3).set(
        limitBox.min[0],
        limitBox.min[1],
        limitBox.min[2]
      );
      (mat.uniforms.uLimitBoxMax.value as THREE.Vector3).set(
        limitBox.max[0],
        limitBox.max[1],
        limitBox.max[2]
      );
    } else {
      mat.uniforms.uLimitBoxActive.value = 0;
    }
    if (cloudData) {
      mat.uniforms.uMinZ.value = cloudData.minZ;
      mat.uniforms.uMaxZ.value = cloudData.maxZ;
      mat.uniforms.uFlattenZ.value = cloudData.minZ;
    }
    mat.uniforms.uFlattenActive.value = flattenToGround ? 1 : 0;
    const visArr = mat.uniforms.uClassVisible.value as number[];
    for (let i = 0; i < 11; i++) {
      visArr[i] = visibleClasses[i] === false ? 0.0 : 1.0;
    }
  }, [colorMode, pointSize, clipZRange, cloudData, visibleClasses, cloudDisplayMode, limitBox, flattenToGround]);

  // Transient 60fps inference scan plane sync
  useFrame(() => {
    const mat = materialRef.current;
    if (!mat) return;
    const inf = useViewerStore.getState().inference;
    mat.uniforms.uScanActive.value = inf.running ? 1 : 0;
    if (inf.scanX !== null) {
      mat.uniforms.uScanX.value = inf.scanX;
    }
  });

  // Register 2D Screen-Space Lasso projector
  useEffect(() => {
    if (!cloudData) {
      registerLassoSelector(null);
      return;
    }
    registerLassoSelector((polyPts) => {
      if (polyPts.length < 3) return [];
      const pos = cloudData.positions;
      const cls = cloudData.classification;
      const vis = useViewerStore.getState().visibleClasses;
      const clip = useViewerStore.getState().clipZRange;
      const selected: number[] = [];

      // Bounding box pre-filter in screen space
      let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
      for (const [px, py] of polyPts) {
        if (px < minX) minX = px;
        if (px > maxX) maxX = px;
        if (py < minY) minY = py;
        if (py > maxY) maxY = py;
      }

      const v = new THREE.Vector3();
      const w = size.width;
      const h = size.height;

      for (let i = 0; i < cloudData.pointCount; i++) {
        if (vis[cls[i]] === false) continue;
        const pz = pos[i * 3 + 2];
        if (pz < clip[0] || pz > clip[1]) continue;

        v.set(pos[i * 3], pos[i * 3 + 1], pz);
        v.project(camera);
        if (v.z < -1 || v.z > 1) continue;

        const sx = (v.x * 0.5 + 0.5) * w;
        const sy = (-v.y * 0.5 + 0.5) * h;
        if (sx < minX || sx > maxX || sy < minY || sy > maxY) continue;

        // Ray-casting point-in-polygon
        let inside = false;
        for (let a = 0, b = polyPts.length - 1; a < polyPts.length; b = a++) {
          const [xi, yi] = polyPts[a];
          const [xj, yj] = polyPts[b];
          const intersect =
            yi > sy !== yj > sy &&
            sx < ((xj - xi) * (sy - yi)) / (yj - yi + 1e-9) + xi;
          if (intersect) inside = !inside;
        }
        if (inside) selected.push(i);
      }
      return selected;
    });

    return () => registerLassoSelector(null);
  }, [cloudData, camera, size]);

  // Raycast using SpatialIndex + CAD OSNAP + Drafting ORTHO
  const pickAtClientXY = (
    clientX: number,
    clientY: number
  ): { point: Vec3; index: number; osnap: OsnapHit | null } | null => {
    const vState = useViewerStore.getState();
    const lState = useLabelStore.getState();
    const sIdx = vState.spatialIndex;
    const cData = vState.cloudData;
    if (!sIdx || !cData) return null;
    const tool = vState.activeTool;

    const rect = gl.domElement.getBoundingClientRect();
    const ndcX = ((clientX - rect.left) / rect.width) * 2 - 1;
    const ndcY = -((clientY - rect.top) / rect.height) * 2 + 1;
    const raycaster = new THREE.Raycaster();
    raycaster.setFromCamera(new THREE.Vector2(ndcX, ndcY), camera);

    const o: Vec3 = [raycaster.ray.origin.x, raycaster.ray.origin.y, raycaster.ray.origin.z];
    const d: Vec3 = [raycaster.ray.direction.x, raycaster.ray.direction.y, raycaster.ray.direction.z];

    let pt: Vec3 | null = null;
    let idx = -1;
    let osnap: OsnapHit | null = null;

    // 1. Civil 3D OSNAP (F3) against existing CAD vertices & midpoints
    if (
      vState.osnapEnabled &&
      (tool === "polyline" || tool === "polygon" || tool === "measure" || tool === "cad_edit")
    ) {
      osnap = findCadOsnap(o, d, lState.geometries, 0.75);
      if (osnap) {
        pt = osnap.point;
      }
    }

    // 2. Raycast point cloud if OSNAP did not lock
    if (!pt && vState.cloudDisplayMode !== "hidden") {
      const hit = sIdx.raycastPoint(
        o,
        d,
        Math.max(240, sIdx.diagonal * 3),
        0.85,
        vState.visibleClasses,
        cData.classification,
        vState.clipZRange
      );
      if (hit) {
        pt = hit.point;
        idx = hit.index;
        if ((tool === "polyline" || tool === "polygon") && lState.snapToClass) {
          const snapped = sIdx.nearestPoint(
            pt[0],
            pt[1],
            pt[2],
            2.0,
            cData.classification,
            lState.activeClass > 0 ? lState.activeClass : null
          );
          if (snapped) {
            pt = snapped.point;
            idx = snapped.index;
          }
        }
      }
    }

    // 3. Fallback horizontal drafting plane (enables drawing even when cloud is OFF or over empty sky)
    if (!pt && (tool === "polyline" || tool === "polygon" || tool === "measure")) {
      const draft = lState.draftVertices;
      const mPts = vState.measurePoints;
      const planeZ =
        tool === "measure" && mPts.length >= 1
          ? mPts[mPts.length - 1][2]
          : draft.length >= 1
          ? draft[draft.length - 1][2]
          : 0.0;
      const hitVec = new THREE.Vector3();
      const plane = new THREE.Plane(new THREE.Vector3(0, 0, 1), -planeZ);
      if (raycaster.ray.intersectPlane(plane, hitVec)) {
        pt = [
          Math.round(hitVec.x * 1000) / 1000,
          Math.round(hitVec.y * 1000) / 1000,
          Math.round(planeZ * 1000) / 1000,
        ];
      }
    }

    if (!pt) return null;

    // 4. Drafting ORTHO (F8) 90° N/S or E/W axis lock vs soft building corner snap
    if (vState.orthoMode) {
      if ((tool === "polyline" || tool === "polygon") && lState.draftVertices.length >= 1) {
        pt = applyOrthoConstraint(lState.draftVertices[lState.draftVertices.length - 1], pt);
      } else if (tool === "measure" && vState.measurePoints.length === 1) {
        pt = applyOrthoConstraint(vState.measurePoints[0], pt);
      }
    } else if (tool === "polygon" && lState.orthoSnapEnabled) {
      const draft = lState.draftVertices;
      if (draft.length >= 2) {
        pt = sIdx.orthogonalSnap(
          draft[draft.length - 2],
          draft[draft.length - 1],
          pt
        );
      }
    }

    return { point: pt, index: idx, osnap };
  };

  const applyBrushAt = (pt: Vec3) => {
    const state = useViewerStore.getState();
    const sIdx = state.spatialIndex;
    const cData = state.cloudData;
    if (!sIdx || !cData || !paintStrokeRef.current) return;
    const lblState = useLabelStore.getState();
    const targetCls = lblState.brushMode === "erase" ? 0 : lblState.activeClass;
    const hits = sIdx.radiusQuery(pt[0], pt[1], pt[2], lblState.brushRadius);
    const cls = cData.classification;
    const dirty = lblState.dirtyIndices;
    const stroke = paintStrokeRef.current;

    let changed = false;
    for (let i = 0; i < hits.length; i++) {
      const idx = hits[i];
      if (stroke.seen.has(idx)) continue;
      if (cls[idx] !== targetCls) {
        stroke.seen.add(idx);
        stroke.indices.push(idx);
        stroke.prev.push(cls[idx]);
        stroke.next.push(targetCls);
        cls[idx] = targetCls;
        dirty.add(idx);
        changed = true;
      }
    }
    if (changed) {
      state.bumpLabelRevision();
    }
  };

  // Pointer listeners attached cleanly once to WebGL canvas (reads fresh Zustand state via getState())
  useEffect(() => {
    const dom = gl.domElement;

    const onMove = (e: PointerEvent) => {
      const vStore = useViewerStore.getState();
      // Skip all hover raycasting while orbiting/panning/zooming so viewport stays 100% lag-free
      if (e.buttons !== 0 && !paintingRef.current) return;

      const isIdle = vStore.activeTool === "orbit";
      const minIntervalMs = isIdle ? 75 : (vStore.cloudData?.pointCount || 0) > 400_000 ? 25 : 0;
      if (minIntervalMs > 0 && !paintingRef.current) {
        const now = performance.now();
        if (now - lastHoverMoveRef.current < minIntervalMs) return;
        lastHoverMoveRef.current = now;
      }

      const picked = pickAtClientXY(e.clientX, e.clientY);
      const pt = picked ? picked.point : null;

      if (!isIdle) {
        setHoverPoint(pt);
        setActiveOsnap(picked?.osnap || null);
      }
      vStore.setCursorWorldPos(pt);
      if (picked && picked.index >= 0 && vStore.cloudData) {
        const idx = picked.index;
        vStore.setHoveredPointInfo({
          pos: picked.point,
          classId: vStore.cloudData.classification[idx] ?? 0,
          intensity: vStore.cloudData.intensity[idx] ?? 0,
          confidence: vStore.cloudData.confidence[idx] ?? 1,
        });
      } else {
        vStore.setHoveredPointInfo(null);
      }
      if (paintingRef.current && pt && vStore.activeTool === "paint") {
        applyBrushAt(pt);
      }
    };

    const onDown = (e: PointerEvent) => {
      if (e.button === 2) {
        rightClickRef.current = { x: e.clientX, y: e.clientY };
        return;
      }
      if (e.button !== 0) return;
      const vState = useViewerStore.getState();
      const lState = useLabelStore.getState();
      const tool = vState.activeTool;
      if (tool === "orbit" || tool === "lasso" || tool === "cad_edit") return;

      const picked = pickAtClientXY(e.clientX, e.clientY);
      if (!picked) return;
      const pt = picked.point;

      if (tool === "paint") {
        paintingRef.current = true;
        setOrbitEnabled(false);
        paintStrokeRef.current = { indices: [], prev: [], next: [], seen: new Set() };
        applyBrushAt(pt);
      } else if (tool === "measure") {
        vState.addMeasurePoint(pt);
      } else if (tool === "obb" && vState.spatialIndex && vState.cloudData) {
        const obb = vState.spatialIndex.fitTightOBB(
          pt[0],
          pt[1],
          pt[2],
          2.2,
          vState.cloudData.classification,
          lState.activeClass
        );
        void lState.createOBBGeometry(obb);
      } else if (tool === "polyline" || tool === "polygon") {
        const draft = lState.draftVertices;
        if (tool === "polyline" && lState.autoTraceEnabled && draft.length >= 1 && vState.spatialIndex && vState.cloudData) {
          const traced = vState.spatialIndex.traceFeaturePath(
            draft[draft.length - 1],
            pt,
            vState.cloudData.classification,
            lState.activeClass
          );
          for (const tp of traced) {
            lState.addDraftVertex(tp);
          }
        } else {
          lState.addDraftVertex(pt);
        }
      }
    };

    const onUp = (e: PointerEvent) => {
      if (e.button === 2 && rightClickRef.current) {
        const dx = e.clientX - rightClickRef.current.x;
        const dy = e.clientY - rightClickRef.current.y;
        rightClickRef.current = null;
        if (Math.hypot(dx, dy) < 4) {
          const tool = useViewerStore.getState().activeTool;
          if (tool === "polyline" || tool === "polygon") {
            void useLabelStore.getState().commitDraftGeometry(tool);
          }
        }
      }

      if (paintingRef.current) {
        paintingRef.current = false;
        setOrbitEnabled(true);
        const stroke = paintStrokeRef.current;
        if (stroke && stroke.indices.length > 0) {
          useLabelStore.getState().commitPendingAction({
            indices: stroke.indices,
            prevLabels: stroke.prev,
            nextLabels: stroke.next,
          });
        }
        paintStrokeRef.current = null;
      }
    };

    const onDblClick = () => {
      const tool = useViewerStore.getState().activeTool;
      if (tool === "polyline" || tool === "polygon") {
        void useLabelStore.getState().commitDraftGeometry(tool);
      }
    };

    dom.addEventListener("pointermove", onMove);
    dom.addEventListener("pointerdown", onDown);
    window.addEventListener("pointerup", onUp);
    dom.addEventListener("dblclick", onDblClick);

    return () => {
      dom.removeEventListener("pointermove", onMove);
      dom.removeEventListener("pointerdown", onDown);
      window.removeEventListener("pointerup", onUp);
      dom.removeEventListener("dblclick", onDblClick);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [gl, camera, setOrbitEnabled]);

  if (!geometry) return null;

  const activeColor = CLASS_BY_ID[activeClass]?.hexColor || "#06b6d4";

  // Live Rubber-Band anchor (active draft polyline/polygon OR 1-point Measure)
  const rubberAnchor: Vec3 | null =
    (activeTool === "polyline" || activeTool === "polygon") && draftVertices.length >= 1
      ? draftVertices[draftVertices.length - 1]
      : activeTool === "measure" && measurePoints.length === 1
      ? measurePoints[0]
      : null;

  const rubberDx = rubberAnchor && hoverPoint ? hoverPoint[0] - rubberAnchor[0] : 0;
  const rubberDy = rubberAnchor && hoverPoint ? hoverPoint[1] - rubberAnchor[1] : 0;
  const rubberDz = rubberAnchor && hoverPoint ? hoverPoint[2] - rubberAnchor[2] : 0;
  const rubberHoriz = Math.hypot(rubberDx, rubberDy);
  const rubberDist3D = Math.hypot(rubberDx, rubberDy, rubberDz);

  // Measure readout
  let measureDist: number | null = null;
  let measureHoriz: number | null = null;
  let measureDz: number | null = null;
  let measureBearing = "";
  if (measurePoints.length === 2) {
    const [a, b] = measurePoints;
    measureDist = Math.hypot(b[0] - a[0], b[1] - a[1], b[2] - a[2]);
    measureHoriz = Math.hypot(b[0] - a[0], b[1] - a[1]);
    measureDz = b[2] - a[2];
    measureBearing = formatBearing(b[0] - a[0], b[1] - a[1]);
  }

  return (
    <group>
      {(cloudDisplayMode !== "hidden" || Boolean(limitBox?.enabled)) && (
        <points geometry={geometry} frustumCulled={false}>
          <shaderMaterial ref={materialRef} args={[shaderArgs]} />
        </points>
      )}

      {/* 3D Point Paint Brush Sphere */}
      {activeTool === "paint" && hoverPoint && (
        <mesh position={hoverPoint}>
          <sphereGeometry args={[brushRadius, 20, 16]} />
          <meshBasicMaterial
            color={brushMode === "erase" ? "#ef4444" : activeColor}
            transparent
            opacity={0.22}
            depthWrite={false}
          />
        </mesh>
      )}

      {/* CAD OSNAP Marker (END / MID) */}
      {activeOsnap && (
        <group position={activeOsnap.point}>
          <mesh>
            <boxGeometry args={[0.38, 0.38, 0.38]} />
            <meshBasicMaterial color="#22c55e" wireframe />
          </mesh>
          <Html position={[0, 0, 0.45]} center>
            <div className="pointer-events-none rounded-sm border border-emerald-500/80 bg-[#0a0a0a] px-1 py-0.5 font-mono text-[9px] font-bold text-emerald-400">
              {activeOsnap.kind === "endpoint" ? "END" : "MID"}
            </div>
          </Html>
        </group>
      )}

      {/* Smart Snap / Cursor Reticle */}
      {(activeTool === "polyline" || activeTool === "polygon" || activeTool === "obb") &&
        hoverPoint &&
        !activeOsnap && (
          <mesh position={hoverPoint} rotation={[0, 0, 0]}>
            <sphereGeometry args={[0.2, 12, 12]} />
            <meshBasicMaterial color="#f59e0b" />
          </mesh>
        )}

      {/* Live Civil 3D Rubber-Band + Dynamic Bearing/Distance/Grade Readout */}
      {rubberAnchor && hoverPoint && rubberDist3D > 0.01 && (
        <>
          <Line
            points={[rubberAnchor, hoverPoint]}
            color="#f59e0b"
            lineWidth={2}
            dashed
            dashSize={0.4}
            gapSize={0.25}
          />
          <Html
            position={[
              (rubberAnchor[0] + hoverPoint[0]) * 0.5,
              (rubberAnchor[1] + hoverPoint[1]) * 0.5,
              (rubberAnchor[2] + hoverPoint[2]) * 0.5 + 0.75,
            ]}
            center
          >
            <div className="pointer-events-none rounded-sm border border-amber-600/70 bg-[#0a0a0a] px-2 py-0.5 font-mono text-[10px] tabular-nums text-zinc-100 whitespace-nowrap">
              <span className="font-semibold text-amber-400">
                H {formatLength(rubberHoriz, displayUnit, 2)}
              </span>
              <span className="mx-1.5 text-zinc-500">|</span>
              <span>{formatBearing(rubberDx, rubberDy)}</span>
              <span className="mx-1.5 text-zinc-500">|</span>
              <span className="text-zinc-300">
                ΔZ {rubberDz >= 0 ? "+" : ""}
                {formatLength(rubberDz, displayUnit, 2)}
                {rubberHoriz > 0.05 ? ` (${((rubberDz / rubberHoriz) * 100).toFixed(1)}%)` : ""}
              </span>
              {orthoMode && (
                <span className="ml-1.5 rounded-sm bg-amber-600 px-1 py-0.5 text-[9px] font-bold text-black">
                  ORTHO
                </span>
              )}
            </div>
          </Html>
        </>
      )}

      {/* Distance Measurement Overlay */}
      {measurePoints.map((pt, i) => (
        <mesh key={i} position={pt}>
          <sphereGeometry args={[0.25, 12, 12]} />
          <meshBasicMaterial color="#f59e0b" />
        </mesh>
      ))}
      {measurePoints.length === 2 && measureDist !== null && measureHoriz !== null && measureDz !== null && (
        <>
          <Line points={measurePoints} color="#f59e0b" lineWidth={2.5} />
          <Html
            position={[
              (measurePoints[0][0] + measurePoints[1][0]) * 0.5,
              (measurePoints[0][1] + measurePoints[1][1]) * 0.5,
              (measurePoints[0][2] + measurePoints[1][2]) * 0.5 + 0.8,
            ]}
            center
          >
            <div className="rounded-sm border border-amber-600/70 bg-[#0a0a0a] px-2 py-0.5 font-mono text-[11px] tabular-nums text-amber-400 whitespace-nowrap">
              H {formatLength(measureHoriz, displayUnit, 2)} • {measureBearing} • 3D{" "}
              {formatLength(measureDist, displayUnit, 2)} • ΔZ {measureDz >= 0 ? "+" : ""}
              {formatLength(measureDz, displayUnit, 2)}
              {measureHoriz > 0.05 ? ` (${((measureDz / measureHoriz) * 100).toFixed(1)}%)` : ""}
            </div>
          </Html>
        </>
      )}
    </group>
  );
}
