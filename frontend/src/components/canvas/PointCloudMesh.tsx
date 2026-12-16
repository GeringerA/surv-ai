"use client";

import React, { useEffect, useMemo, useRef, useState } from "react";
import * as THREE from "three";
import { useFrame, useThree } from "@react-three/fiber";
import { Html, Line } from "@react-three/drei";
import { useShallow } from "zustand/react/shallow";

import { buildPointCloudShaderArgs } from "@/components/canvas/PointCloudShaders";
import { ParsedPointCloud } from "@/lib/api";
import { findClassDef, MAX_CLASSES } from "@/lib/classes";
import { getCurrentCameraPivot, isCameraInteracting, subscribeCameraInteraction } from "@/lib/cameraPerf";
import { registerLassoSelector } from "@/lib/lassoBridge";
import { applyOrthoConstraint, findCadOsnap, OsnapHit } from "@/lib/osnap";
import { findNearestPolylineEndpoint } from "@/lib/lineExtend";
import { snapFirstClick, traceSmartPath } from "@/lib/smartTrace";
import { Vec3 } from "@/lib/spatial";
import { formatBearing, formatLength } from "@/lib/units";
import { useLabelStore } from "@/stores/labelStore";
import { ColorMode, useViewerStore } from "@/stores/viewerStore";

const COLOR_MODE_MAP: Record<ColorMode, number> = { rgb: 0, elevation: 1, intensity: 2, classification: 3, confidence: 4, consensus: 5, clusters: 6, relief: 7 };

function buildRenderBufferGeometry(cloud: ParsedPointCloud, withInterleavedLod: boolean): THREE.BufferGeometry {
  const geom = new THREE.BufferGeometry();
  const n = cloud.pointCount;
  geom.setAttribute("position", new THREE.BufferAttribute(cloud.positions, 3));
  geom.setAttribute("aRgb", new THREE.BufferAttribute(cloud.rgb, 3, true));
  geom.setAttribute("aIntensity", new THREE.BufferAttribute(cloud.intensity, 1));
  const clsFloat = new Float32Array(n);
  for (let i = 0; i < n; i++) clsFloat[i] = cloud.classification[i];
  geom.setAttribute("aClass", new THREE.BufferAttribute(clsFloat, 1));
  geom.setAttribute("aConfidence", new THREE.BufferAttribute(cloud.confidence, 1));
  const disFloat = new Float32Array(n);
  for (let i = 0; i < n; i++) disFloat[i] = cloud.disagreement[i];
  geom.setAttribute("aDisagree", new THREE.BufferAttribute(disFloat, 1));
  geom.setAttribute("aCluster", new THREE.BufferAttribute(new Float32Array(n), 1));
  geom.setAttribute("aMagic", new THREE.BufferAttribute(new Float32Array(n), 1));

  if (withInterleavedLod && n > 300_000) {
    const idxBuf = new Uint32Array(n);
    const passes = [0, 4, 2, 6, 1, 5, 3, 7];
    let w = 0;
    for (let p = 0; p < 8; p++) for (let i = passes[p]; i < n; i += 8) idxBuf[w++] = i;
    geom.setIndex(new THREE.BufferAttribute(idxBuf, 1));
  }
  geom.computeBoundingSphere();
  return geom;
}

export function PointCloudMesh({ setOrbitEnabled }: { setOrbitEnabled: (enabled: boolean) => void }) {
  const { camera, size, gl } = useThree();

  const vs = useViewerStore(
    useShallow((s) => ({
      cloudData: s.cloudData, detailCloudData: s.detailCloudData, detailEnabled: s.detailEnabled,
      labelRevision: s.labelRevision, clusterResult: s.clusterResult, clusterRevision: s.clusterRevision,
      selectedClusterIds: s.selectedClusterIds, colorMode: s.colorMode, pointSize: s.pointSize,
      clipZRange: s.clipZRange, visibleClasses: s.visibleClasses, cloudDisplayMode: s.cloudDisplayMode,
      limitBox: s.limitBox, flattenToGround: s.flattenToGround, activeTool: s.activeTool,
      measurePoints: s.measurePoints, displayUnit: s.displayUnit, orthoMode: s.orthoMode,
      labelOverlayEnabled: s.labelOverlayEnabled, labelOverlayOpacity: s.labelOverlayOpacity,
      crispPointMode: s.crispPointMode, hyperZoomSplat: s.hyperZoomSplat, crackContrast: s.crackContrast,
      showSynthesizedPoints: s.showSynthesizedPoints, interpMeta: s.interpMeta,
      magicSelectedIndices: s.magicSelectedIndices, magicErasedMask: s.magicErasedMask,
      magicInfillPatches: s.magicInfillPatches, magicRevision: s.magicRevision,
    }))
  );

  const { classes, activeClass, brushRadius, brushMode, draftVertices } = useLabelStore(
    useShallow((s) => ({ classes: s.classes, activeClass: s.activeClass, brushRadius: s.brushRadius, brushMode: s.brushMode, draftVertices: s.draftVertices }))
  );

  const [hoverPoint, setHoverPoint] = useState<Vec3 | null>(null);
  const [activeOsnap, setActiveOsnap] = useState<OsnapHit | null>(null);
  const [magicStrokePts, setMagicStrokePts] = useState<Vec3[]>([]);
  const [tracePreviewPts, setTracePreviewPts] = useState<Vec3[]>([]);
  const rightClickRef = useRef<{ x: number; y: number } | null>(null);
  const lastHoverMoveRef = useRef(0);
  const lastTracePreviewTsRef = useRef(0);
  const lastExtendPreviewTsRef = useRef(0);
  const lastHoverPosRef = useRef({ x: -1, y: -1 });
  const paintingRef = useRef(false);
  const strokeClearTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const magicScribbleRef = useRef<{ seeds: number[]; pts: Vec3[]; seen: Set<number> } | null>(null);
  const paintStrokeRef = useRef<{ indices: number[]; prev: number[]; next: number[]; seen: Set<number> } | null>(null);
  const materialRef = useRef<THREE.ShaderMaterial | null>(null);
  const infillMaterialRef = useRef<THREE.ShaderMaterial | null>(null);

  const { shaderArgs, infillShaderArgs } = useMemo(
    () => ({ shaderArgs: buildPointCloudShaderArgs(), infillShaderArgs: buildPointCloudShaderArgs() }),
    []
  );

  const usingDetail = Boolean(
    vs.limitBox?.enabled && vs.detailEnabled && vs.detailCloudData &&
      vs.activeTool !== "paint" && vs.activeTool !== "lasso" && vs.colorMode !== "clusters" && vs.colorMode !== "consensus"
  );
  const renderCloud = usingDetail ? vs.detailCloudData : vs.cloudData;

  const geometry = useMemo(() => (renderCloud ? buildRenderBufferGeometry(renderCloud, true) : null), [renderCloud]);
  useEffect(() => () => { geometry?.dispose(); }, [geometry]);

  const infillGeometry = useMemo(() => {
    let total = 0;
    for (const p of vs.magicInfillPatches) total += Math.floor(p.positions.length / 3);
    if (total === 0) return null;
    const pos = new Float32Array(total * 3), rgb = new Uint8Array(total * 3), inten = new Float32Array(total);
    const cls = new Uint8Array(total), conf = new Float32Array(total), zeros = new Float32Array(total);
    let off = 0;
    for (const p of vs.magicInfillPatches) {
      const cnt = Math.floor(p.positions.length / 3);
      pos.set(p.positions, off * 3); rgb.set(p.rgb, off * 3); inten.set(p.intensity, off);
      cls.set(p.classification, off); conf.set(p.confidence, off);
      off += cnt;
    }
    const merged: ParsedPointCloud = { pointCount: total, hasConsensus: false, minZ: 0, maxZ: 0, positions: pos, rgb, intensity: inten, classification: cls, confidence: conf, disagreement: new Uint8Array(zeros.length) };
    return buildRenderBufferGeometry(merged, false);
  }, [vs.magicInfillPatches]);
  useEffect(() => () => { infillGeometry?.dispose(); }, [infillGeometry]);

  // Stratified 280K LOD while moving, full resolution on settle
  useEffect(() => {
    if (!geometry || !renderCloud) return;
    const total = renderCloud.pointCount;
    const applyLod = (interacting: boolean) => {
      if (interacting && total > 300_000) {
        geometry.setDrawRange(0, Math.min(total, 280_000));
        if (materialRef.current) materialRef.current.uniforms.uLodSizeBoost.value = 1.32;
      } else {
        geometry.setDrawRange(0, total);
        if (materialRef.current) materialRef.current.uniforms.uLodSizeBoost.value = 1.0;
      }
    };
    applyLod(isCameraInteracting());
    return subscribeCameraInteraction(applyLod);
  }, [geometry, renderCloud]);

  useEffect(() => {
    if (!geometry || !renderCloud) return;
    const attr = geometry.getAttribute("aCluster") as THREE.BufferAttribute | undefined;
    if (!attr) return;
    const arr = attr.array as Float32Array, src = vs.clusterResult?.pointClusters;
    if (src && src.length === arr.length && !usingDetail) for (let i = 0; i < src.length; i++) arr[i] = src[i];
    else arr.fill(0);
    attr.needsUpdate = true;
  }, [geometry, renderCloud, usingDetail, vs.clusterResult, vs.clusterRevision]);

  useEffect(() => {
    if (!geometry || !renderCloud) return;
    const clsAttr = geometry.getAttribute("aClass") as THREE.BufferAttribute | undefined;
    if (clsAttr) {
      const a = clsAttr.array as Float32Array;
      for (let i = 0; i < renderCloud.classification.length; i++) a[i] = renderCloud.classification[i];
      clsAttr.needsUpdate = true;
    }
    const confAttr = geometry.getAttribute("aConfidence") as THREE.BufferAttribute | undefined;
    if (confAttr) { (confAttr.array as Float32Array).set(renderCloud.confidence); confAttr.needsUpdate = true; }
    const disAttr = geometry.getAttribute("aDisagree") as THREE.BufferAttribute | undefined;
    if (disAttr) {
      const da = disAttr.array as Float32Array;
      for (let i = 0; i < renderCloud.disagreement.length; i++) da[i] = renderCloud.disagreement[i];
      disAttr.needsUpdate = true;
    }
  }, [geometry, renderCloud, vs.labelRevision]);

  useEffect(() => {
    if (!geometry || !renderCloud) return;
    const magicAttr = geometry.getAttribute("aMagic") as THREE.BufferAttribute | undefined;
    if (!magicAttr) return;
    const arr = magicAttr.array as Float32Array;
    arr.fill(0);
    if (vs.magicErasedMask?.length === arr.length) for (let i = 0; i < arr.length; i++) if (vs.magicErasedMask[i] === 1) arr[i] = 2.0;
    for (const idx of vs.magicSelectedIndices) if (idx >= 0 && idx < arr.length && arr[idx] < 1.5) arr[idx] = 1.0;
    magicAttr.needsUpdate = true;
  }, [geometry, renderCloud, vs.magicSelectedIndices, vs.magicErasedMask, vs.magicRevision]);

  useEffect(() => {
    const syncMat = (mat: THREE.ShaderMaterial | null) => {
      if (!mat) return;
      const u = mat.uniforms;
      u.uColorMode.value = COLOR_MODE_MAP[vs.colorMode];
      u.uPointSize.value = vs.pointSize;
      u.uClipMinZ.value = vs.clipZRange[0];
      u.uClipMaxZ.value = vs.clipZRange[1];
      u.uCloudDim.value = vs.cloudDisplayMode === "dimmed" && !vs.limitBox?.enabled ? 0.28 : 1.0;
      u.uLimitBoxActive.value = vs.limitBox?.enabled ? 1 : 0;
      if (vs.limitBox?.enabled) {
        (u.uLimitBoxMin.value as THREE.Vector3).set(...vs.limitBox.min);
        (u.uLimitBoxMax.value as THREE.Vector3).set(...vs.limitBox.max);
      }
      if (vs.cloudData) { u.uMinZ.value = vs.cloudData.minZ; u.uMaxZ.value = vs.cloudData.maxZ; u.uFlattenZ.value = vs.cloudData.minZ; }
      u.uFlattenActive.value = vs.flattenToGround ? 1 : 0;
      const visArr = u.uClassVisible.value as number[], palArr = u.uClassPalette.value as THREE.Vector3[];
      for (let i = 0; i < MAX_CLASSES; i++) {
        visArr[i] = vs.visibleClasses[i] === false ? 0.0 : 1.0;
        const def = findClassDef(classes, i);
        if (def && palArr[i]) palArr[i].set(...def.rgbFloat);
      }
      u.uLabelOverlay.value = vs.labelOverlayEnabled ? vs.labelOverlayOpacity : 0.0;
      u.uBrushRadius.value = brushRadius;
      const bRgb = brushMode === "erase" ? [0.95, 0.25, 0.35] : findClassDef(classes, activeClass)?.rgbFloat || [0.96, 0.62, 0.04];
      (u.uBrushColor.value as THREE.Vector3).set(bRgb[0], bRgb[1], bRgb[2]);
      if (vs.activeTool !== "paint") u.uBrushActive.value = 0;
      const selArr = u.uSelClusters.value as number[], selCnt = Math.min(16, vs.selectedClusterIds.length);
      u.uSelClusterCount.value = selCnt;
      for (let i = 0; i < selCnt; i++) selArr[i] = vs.selectedClusterIds[i];
      u.uCrispMode.value = vs.crispPointMode ? 1 : 0;
      u.uHyperZoom.value = vs.hyperZoomSplat ? 1 : 0;
      u.uCrackContrast.value = vs.crackContrast;
      u.uIsInterpolated.value = usingDetail && Boolean(vs.interpMeta) ? 1 : 0;
      u.uShowSynthesized.value = vs.showSynthesizedPoints ? 1 : 0;
    };
    syncMat(materialRef.current);
    syncMat(infillMaterialRef.current);
  }, [infillGeometry, vs, classes, activeClass, brushRadius, brushMode, usingDetail]);

  useFrame(({ camera: activeCam }) => {
    const inf = useViewerStore.getState().inference;
    const isOrtho = activeCam instanceof THREE.OrthographicCamera ? 1 : 0;
    for (const mat of [materialRef.current, infillMaterialRef.current]) {
      if (!mat) continue;
      mat.uniforms.uScanActive.value = inf.running ? 1 : 0;
      if (inf.scanX !== null) mat.uniforms.uScanX.value = inf.scanX;
      mat.uniforms.uIsOrtho.value = isOrtho;
      if (isOrtho === 1) mat.uniforms.uOrthoZoom.value = activeCam.zoom;
    }
  });

  useEffect(() => {
    if (!vs.cloudData) { registerLassoSelector(null); return; }
    const cd = vs.cloudData;
    registerLassoSelector((polyPts) => {
      if (polyPts.length < 3) return [];
      const vis = useViewerStore.getState().visibleClasses, clip = useViewerStore.getState().clipZRange, sel: number[] = [];
      let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
      for (const [px, py] of polyPts) { minX = Math.min(minX, px); maxX = Math.max(maxX, px); minY = Math.min(minY, py); maxY = Math.max(maxY, py); }
      const v = new THREE.Vector3();
      for (let i = 0; i < cd.pointCount; i++) {
        if (vis[cd.classification[i]] === false) continue;
        const pz = cd.positions[i * 3 + 2];
        if (pz < clip[0] || pz > clip[1]) continue;
        v.set(cd.positions[i * 3], cd.positions[i * 3 + 1], pz).project(camera);
        if (v.z < -1 || v.z > 1) continue;
        const sx = (v.x * 0.5 + 0.5) * size.width, sy = (-v.y * 0.5 + 0.5) * size.height;
        if (sx < minX || sx > maxX || sy < minY || sy > maxY) continue;
        let inside = false;
        for (let a = 0, b = polyPts.length - 1; a < polyPts.length; b = a++) {
          const [xi, yi] = polyPts[a], [xj, yj] = polyPts[b];
          if (yi > sy !== yj > sy && sx < ((xj - xi) * (sy - yi)) / (yj - yi + 1e-9) + xi) inside = !inside;
        }
        if (inside) sel.push(i);
      }
      return sel;
    });
    return () => registerLassoSelector(null);
  }, [vs.cloudData, camera, size]);

  const pickAtClientXY = (clientX: number, clientY: number): { point: Vec3; index: number; osnap: OsnapHit | null } | null => {
    const vState = useViewerStore.getState(), lState = useLabelStore.getState();
    const pickDetail = Boolean(
      vState.limitBox?.enabled && vState.detailEnabled && vState.detailCloudData && vState.detailSpatialIndex &&
        vState.activeTool !== "paint" && vState.activeTool !== "lasso" && vState.colorMode !== "clusters" && vState.colorMode !== "consensus"
    );
    const sIdx = pickDetail ? vState.detailSpatialIndex : vState.spatialIndex;
    const cData = pickDetail ? vState.detailCloudData : vState.cloudData;
    if (!sIdx || !cData) return null;
    const tool = vState.activeTool, rect = gl.domElement.getBoundingClientRect();
    const rc = new THREE.Raycaster();
    rc.setFromCamera(new THREE.Vector2(((clientX - rect.left) / rect.width) * 2 - 1, -((clientY - rect.top) / rect.height) * 2 + 1), camera);
    const o: Vec3 = [rc.ray.origin.x, rc.ray.origin.y, rc.ray.origin.z], d: Vec3 = [rc.ray.direction.x, rc.ray.direction.y, rc.ray.direction.z];
    let pt: Vec3 | null = null, idx = -1, osnap: OsnapHit | null = null;

    if (vState.osnapEnabled && (tool === "polyline" || tool === "polygon" || tool === "measure" || tool === "cad_edit")) {
      osnap = findCadOsnap(o, d, lState.geometries, 0.75);
      if (osnap) pt = osnap.point;
    }
    if (!pt && (vState.cloudDisplayMode !== "hidden" || vState.limitBox?.enabled)) {
      const hit = sIdx.raycastPoint(o, d, Math.max(240, sIdx.diagonal * 3), pickDetail ? 0.2 : 0.85, vState.visibleClasses, cData.classification, vState.clipZRange, tool === "orbit" ? 160 : 0);
      if (hit) {
        pt = hit.point; idx = hit.index;
        if ((tool === "polyline" || tool === "polygon") && lState.snapToClass && lState.traceMode === "manual") {
          const sn = sIdx.nearestPoint(pt[0], pt[1], pt[2], 2.0, cData.classification, lState.activeClass > 0 ? lState.activeClass : null);
          if (sn) { pt = sn.point; idx = sn.index; }
        }
      }
    }
    if (!pt && (tool === "polyline" || tool === "polygon" || tool === "measure")) {
      const planeZ = tool === "measure" && vState.measurePoints.length >= 1 ? vState.measurePoints[vState.measurePoints.length - 1][2] : lState.draftVertices.length >= 1 ? lState.draftVertices[lState.draftVertices.length - 1][2] : 0;
      const hv = new THREE.Vector3();
      if (rc.ray.intersectPlane(new THREE.Plane(new THREE.Vector3(0, 0, 1), -planeZ), hv)) {
        pt = [Math.round(hv.x * 1000) / 1000, Math.round(hv.y * 1000) / 1000, Math.round(planeZ * 1000) / 1000];
      }
    }
    if (!pt) return null;
    if (vState.orthoMode) {
      if ((tool === "polyline" || tool === "polygon") && lState.draftVertices.length >= 1) pt = applyOrthoConstraint(lState.draftVertices[lState.draftVertices.length - 1], pt);
      else if (tool === "measure" && vState.measurePoints.length === 1) pt = applyOrthoConstraint(vState.measurePoints[0], pt);
    } else if (tool === "polygon" && lState.orthoSnapEnabled && lState.draftVertices.length >= 2) {
      pt = sIdx.orthogonalSnap(lState.draftVertices[lState.draftVertices.length - 2], lState.draftVertices[lState.draftVertices.length - 1], pt);
    }
    return { point: pt, index: idx, osnap };
  };

  const applyBrushAt = (pt: Vec3) => {
    const state = useViewerStore.getState(), lbl = useLabelStore.getState(), stroke = paintStrokeRef.current;
    if (!state.spatialIndex || !state.cloudData || !stroke) return;
    const target = lbl.brushMode === "erase" ? 0 : lbl.activeClass, cls = state.cloudData.classification;
    let changed = false;
    for (const idx of state.spatialIndex.radiusQuery(pt[0], pt[1], pt[2], lbl.brushRadius)) {
      if (!stroke.seen.has(idx) && cls[idx] !== target) {
        stroke.seen.add(idx); stroke.indices.push(idx); stroke.prev.push(cls[idx]); stroke.next.push(target);
        cls[idx] = target; lbl.dirtyIndices.add(idx); changed = true;
      }
    }
    if (changed) { state.bumpLabelRevision(); state.setActiveStrokeStats({ count: stroke.indices.length, mode: lbl.brushMode, classId: target }); }
  };

  useEffect(() => {
    const dom = gl.domElement;
    const activePair = (v: ReturnType<typeof useViewerStore.getState>) => {
      const det = Boolean(v.limitBox?.enabled && v.detailEnabled && v.detailCloudData && v.detailSpatialIndex);
      return { cloud: det ? v.detailCloudData : v.cloudData, sIdx: det ? v.detailSpatialIndex : v.spatialIndex };
    };

    const onMove = (e: PointerEvent) => {
      if (isCameraInteracting()) return;
      const vStore = useViewerStore.getState();
      if (magicScribbleRef.current && vStore.activeTool === "magic") {
        const pm = pickAtClientXY(e.clientX, e.clientY);
        if (pm && pm.index >= 0) {
          const st = magicScribbleRef.current;
          if (!st.seen.has(pm.index)) { st.seen.add(pm.index); st.seeds.push(pm.index); }
          st.pts.push(pm.point); setMagicStrokePts([...st.pts]);
        }
        return;
      }
      if (e.buttons !== 0 && !paintingRef.current) return;
      const isIdle = vStore.activeTool === "orbit";
      if (isIdle && (e.clientX - lastHoverPosRef.current.x) ** 2 + (e.clientY - lastHoverPosRef.current.y) ** 2 < 9) return;
      const minInt = isIdle ? 140 : (vStore.cloudData?.pointCount || 0) > 400_000 ? 25 : 0;
      if (minInt > 0 && !paintingRef.current) {
        const now = performance.now();
        if (now - lastHoverMoveRef.current < minInt) return;
        lastHoverMoveRef.current = now;
      }
      lastHoverPosRef.current = { x: e.clientX, y: e.clientY };

      const picked = pickAtClientXY(e.clientX, e.clientY), pt = picked?.point ?? null;
      if (!isIdle) { setHoverPoint(pt); setActiveOsnap(picked?.osnap || null); }
      if (materialRef.current) {
        materialRef.current.uniforms.uBrushActive.value = vStore.activeTool === "paint" && pt ? 1 : 0;
        if (pt && vStore.activeTool === "paint") (materialRef.current.uniforms.uBrushPos.value as THREE.Vector3).set(...pt);
      }

      const lHover = useLabelStore.getState();
      if ((vStore.activeTool === "polyline" || vStore.activeTool === "polygon") && pt && lHover.traceMode !== "manual" && lHover.draftVertices.length >= 1) {
        const now = performance.now();
        if (now - lastTracePreviewTsRef.current >= 65) {
          lastTracePreviewTsRef.current = now;
          const { cloud, sIdx } = activePair(vStore), anchor = lHover.draftVertices[lHover.draftVertices.length - 1];
          const span = Math.hypot(pt[0] - anchor[0], pt[1] - anchor[1]);
          setTracePreviewPts(cloud && sIdx && span >= 0.08 && span <= 55.0 ? [anchor, ...traceSmartPath(cloud, sIdx, anchor, pt, lHover.traceMode, lHover.traceStepM)] : []);
        }
      } else {
        setTracePreviewPts((p) => (p.length > 0 ? [] : p));
      }

      if ((vStore.activeTool === "line_extend" || vStore.activeTool === "multiline_extend") && pt && lHover.extendTargets.length > 0) {
        const now = performance.now();
        if (now - lastExtendPreviewTsRef.current >= 60) {
          lastExtendPreviewTsRef.current = now;
          const masterTarget = lHover.extendPreview
            ? lHover.extendTargets.find((t) => t.geomId === lHover.extendPreview?.masterGeomId) || lHover.extendTargets[0]
            : lHover.extendTargets[0];
          const dx = pt[0] - masterTarget.anchor[0], dy = pt[1] - masterTarget.anchor[1];
          const fwdDist = dx * masterTarget.tangent2D[0] + dy * masterTarget.tangent2D[1];
          const totDist = Math.hypot(dx, dy);
          if (totDist >= 0.65 && fwdDist > 0.25) lHover.refreshExtendPreview(pt);
        }
      }

      vStore.setCursorWorldPos(pt);
      const { cloud } = isIdle ? activePair(vStore) : { cloud: vStore.cloudData };
      if (picked && picked.index >= 0 && cloud) {
        vStore.setHoveredPointInfo({ pos: picked.point, classId: cloud.classification[picked.index] ?? 0, intensity: cloud.intensity[picked.index] ?? 0, confidence: cloud.confidence[picked.index] ?? 1 });
      } else vStore.setHoveredPointInfo(null);
      if (paintingRef.current && pt && vStore.activeTool === "paint") applyBrushAt(pt);
    };

    const onDown = (e: PointerEvent) => {
      if (e.button === 2) { rightClickRef.current = { x: e.clientX, y: e.clientY }; return; }
      if (e.button !== 0) return;
      const vState = useViewerStore.getState(), lState = useLabelStore.getState(), tool = vState.activeTool;
      if (tool === "orbit" || tool === "lasso" || tool === "cad_edit") return;
      if (tool === "line_extend" || tool === "multiline_extend") {
        const rect = gl.domElement.getBoundingClientRect();
        const rc = new THREE.Raycaster();
        rc.setFromCamera(new THREE.Vector2(((e.clientX - rect.left) / rect.width) * 2 - 1, -((e.clientY - rect.top) / rect.height) * 2 + 1), camera);
        const epHit = findNearestPolylineEndpoint(
          [rc.ray.origin.x, rc.ray.origin.y, rc.ray.origin.z],
          [rc.ray.direction.x, rc.ray.direction.y, rc.ray.direction.z],
          lState.geometries,
          1.15
        );
        if (epHit) {
          const isBridgeTarget = lState.extendPreview?.tracks.some((tr) => tr.bridgeTargetId === epHit.geomId);
          if (isBridgeTarget) void lState.commitExtendPreview();
          else lState.setExtendTargetFromClick(epHit.geomId, epHit.end, tool === "multiline_extend", e.shiftKey);
          return;
        }
        const pickedExt = pickAtClientXY(e.clientX, e.clientY);
        if (pickedExt && lState.extendTargets.length > 0) {
          lState.refreshExtendPreview(pickedExt.point);
          void lState.commitExtendPreview();
        }
        return;
      }
      const picked = pickAtClientXY(e.clientX, e.clientY);
      if (!picked) return;
      const pt = picked.point;

      if (tool === "paint") {
        if (strokeClearTimerRef.current) { clearTimeout(strokeClearTimerRef.current); strokeClearTimerRef.current = null; }
        paintingRef.current = true; setOrbitEnabled(false);
        paintStrokeRef.current = { indices: [], prev: [], next: [], seen: new Set() };
        if (materialRef.current) {
          materialRef.current.uniforms.uBrushActive.value = 1;
          (materialRef.current.uniforms.uBrushPos.value as THREE.Vector3).set(...pt);
        }
        applyBrushAt(pt);
      } else if (tool === "magic") {
        setOrbitEnabled(false);
        const seeds = picked.index >= 0 ? [picked.index] : [];
        magicScribbleRef.current = { seeds, pts: [pt], seen: new Set(seeds) };
        setMagicStrokePts([pt]);
      } else if (tool === "measure") vState.addMeasurePoint(pt);
      else if (tool === "obb" && vState.spatialIndex && vState.cloudData) {
        void lState.createOBBGeometry(vState.spatialIndex.fitTightOBB(pt[0], pt[1], pt[2], 2.2, vState.cloudData.classification, lState.activeClass));
      } else if (tool === "polyline" || tool === "polygon") {
        const { cloud, sIdx } = activePair(vState), draft = lState.draftVertices;
        setTracePreviewPts([]);
        if (lState.traceMode !== "manual" && cloud && sIdx) {
          if (draft.length === 0) lState.addDraftVertex(snapFirstClick(cloud, sIdx, pt, lState.traceMode));
          else lState.appendDraftVertices(traceSmartPath(cloud, sIdx, draft[draft.length - 1], pt, lState.traceMode, lState.traceStepM));
        } else lState.addDraftVertex(pt);
      }
    };

    const onUp = (e: PointerEvent) => {
      if (e.button === 2 && rightClickRef.current) {
        const d = Math.hypot(e.clientX - rightClickRef.current.x, e.clientY - rightClickRef.current.y);
        rightClickRef.current = null;
        const tool = useViewerStore.getState().activeTool;
        if (d < 4 && (tool === "polyline" || tool === "polygon")) void useLabelStore.getState().commitDraftGeometry(tool);
        if (d < 4 && (tool === "line_extend" || tool === "multiline_extend")) {
          const ls = useLabelStore.getState();
          if (ls.extendPreview?.tracks.some((tr) => tr.added.length > 0)) void ls.commitExtendPreview();
          else ls.clearExtendSession();
        }
      }
      if (magicScribbleRef.current) {
        const st = magicScribbleRef.current; magicScribbleRef.current = null; setMagicStrokePts([]); setOrbitEnabled(true);
        if (st.seeds.length > 0) useViewerStore.getState().runMagicGrab(st.seeds, e.shiftKey ? "add" : e.altKey ? "subtract" : "replace");
      }
      if (paintingRef.current) {
        paintingRef.current = false; setOrbitEnabled(true);
        const st = paintStrokeRef.current; paintStrokeRef.current = null;
        if (st && st.indices.length > 0) {
          useLabelStore.getState().commitPendingAction({ indices: st.indices, prevLabels: st.prev, nextLabels: st.next });
          if (strokeClearTimerRef.current) clearTimeout(strokeClearTimerRef.current);
          strokeClearTimerRef.current = setTimeout(() => useViewerStore.getState().setActiveStrokeStats(null), 2200);
        } else useViewerStore.getState().setActiveStrokeStats(null);
      }
    };

    const onDblClick = (e: MouseEvent) => {
      const tool = useViewerStore.getState().activeTool;
      if (tool === "polyline" || tool === "polygon") { void useLabelStore.getState().commitDraftGeometry(tool); return; }
      if (tool === "line_extend" || tool === "multiline_extend") { void useLabelStore.getState().commitExtendPreview(); return; }
      if (tool === "orbit") {
        const hit = pickAtClientXY(e.clientX, e.clientY);
        if (hit) {
          useViewerStore.getState().setOrbitPivot(hit.point, 1.0);
        } else {
          const rect = dom.getBoundingClientRect();
          if (rect.width > 0 && rect.height > 0) {
            const ndc = new THREE.Vector2(
              ((e.clientX - rect.left) / rect.width) * 2 - 1,
              -((e.clientY - rect.top) / rect.height) * 2 + 1
            );
            const rc = new THREE.Raycaster();
            rc.setFromCamera(ndc, camera);
            const planeZ = getCurrentCameraPivot()?.[2] ?? 0;
            const hv = new THREE.Vector3();
            if (rc.ray.intersectPlane(new THREE.Plane(new THREE.Vector3(0, 0, 1), -planeZ), hv)) {
              useViewerStore.getState().setOrbitPivot([hv.x, hv.y, planeZ], 1.0);
            }
          }
        }
      }
    };

    const onEsc = (e: KeyboardEvent) => {
      if (e.key !== "Escape") return;
      if (paintingRef.current) {
        e.preventDefault(); e.stopImmediatePropagation(); e.stopPropagation();
        const st = paintStrokeRef.current, cls = useViewerStore.getState().cloudData?.classification;
        if (st && cls) { for (let i = 0; i < st.indices.length; i++) cls[st.indices[i]] = st.prev[i]; useViewerStore.getState().bumpLabelRevision(); }
        paintingRef.current = false; paintStrokeRef.current = null; setOrbitEnabled(true);
        useViewerStore.getState().setActiveStrokeStats(null);
        useLabelStore.getState().showHistoryToast("Cancelled stroke");
      } else if (magicScribbleRef.current) {
        e.preventDefault(); e.stopImmediatePropagation(); e.stopPropagation();
        magicScribbleRef.current = null; setMagicStrokePts([]); setOrbitEnabled(true);
        useLabelStore.getState().showHistoryToast("Cancelled magic grab");
      }
    };

    dom.addEventListener("pointermove", onMove);
    dom.addEventListener("pointerdown", onDown);
    window.addEventListener("pointerup", onUp);
    dom.addEventListener("dblclick", onDblClick);
    window.addEventListener("keydown", onEsc, true);
    return () => {
      dom.removeEventListener("pointermove", onMove);
      dom.removeEventListener("pointerdown", onDown);
      window.removeEventListener("pointerup", onUp);
      dom.removeEventListener("dblclick", onDblClick);
      window.removeEventListener("keydown", onEsc, true);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [gl, camera, setOrbitEnabled]);

  if (!geometry) return null;
  const activeColor = findClassDef(classes, activeClass)?.hexColor || "#06b6d4";
  const rubberAnchor: Vec3 | null =
    (vs.activeTool === "polyline" || vs.activeTool === "polygon") && draftVertices.length >= 1
      ? draftVertices[draftVertices.length - 1]
      : vs.activeTool === "measure" && vs.measurePoints.length === 1
      ? vs.measurePoints[0]
      : null;

  const rDx = rubberAnchor && hoverPoint ? hoverPoint[0] - rubberAnchor[0] : 0;
  const rDy = rubberAnchor && hoverPoint ? hoverPoint[1] - rubberAnchor[1] : 0;
  const rDz = rubberAnchor && hoverPoint ? hoverPoint[2] - rubberAnchor[2] : 0;
  const rHoriz = Math.hypot(rDx, rDy);
  const showCloud = vs.cloudDisplayMode !== "hidden" || Boolean(vs.limitBox?.enabled);
  const smartActive = (vs.activeTool === "polyline" || vs.activeTool === "polygon") && tracePreviewPts.length >= 2;

  return (
    <group>
      {showCloud && <points geometry={geometry} frustumCulled={false}><shaderMaterial ref={materialRef} args={[shaderArgs]} /></points>}
      {infillGeometry && showCloud && <points geometry={infillGeometry} frustumCulled={false}><shaderMaterial ref={infillMaterialRef} args={[infillShaderArgs]} /></points>}
      {magicStrokePts.length >= 2 && <Line points={magicStrokePts} color="#f472b6" lineWidth={3} />}

      {vs.activeTool === "paint" && hoverPoint && (
        <group position={hoverPoint}>
          <mesh><sphereGeometry args={[brushRadius, 20, 16]} /><meshBasicMaterial color={brushMode === "erase" ? "#ef4444" : activeColor} transparent opacity={0.14} depthWrite={false} /></mesh>
          <mesh><sphereGeometry args={[brushRadius, 14, 10]} /><meshBasicMaterial color={brushMode === "erase" ? "#f87171" : activeColor} wireframe transparent opacity={0.45} depthWrite={false} /></mesh>
        </group>
      )}

      {activeOsnap && (
        <group position={activeOsnap.point}>
          <mesh><boxGeometry args={[0.38, 0.38, 0.38]} /><meshBasicMaterial color="#22c55e" wireframe /></mesh>
          <Html position={[0, 0, 0.45]} center><div className="pointer-events-none rounded-sm border border-emerald-500/80 bg-[#0a0a0a] px-1 py-0.5 font-mono text-[9px] font-bold text-emerald-400">{activeOsnap.kind === "endpoint" ? "END" : "MID"}</div></Html>
        </group>
      )}

      {(vs.activeTool === "polyline" || vs.activeTool === "polygon" || vs.activeTool === "obb" || vs.activeTool === "line_extend" || vs.activeTool === "multiline_extend") && hoverPoint && !activeOsnap && (
        <mesh position={hoverPoint}><sphereGeometry args={[0.2, 12, 12]} /><meshBasicMaterial color={vs.activeTool === "line_extend" || vs.activeTool === "multiline_extend" ? "#10b981" : "#f59e0b"} /></mesh>
      )}

      {rubberAnchor && hoverPoint && Math.hypot(rDx, rDy, rDz) > 0.01 && (
        <>
          <Line points={smartActive ? tracePreviewPts : [rubberAnchor, hoverPoint]} color={smartActive ? "#22d3ee" : "#f59e0b"} lineWidth={smartActive ? 2.5 : 2} dashed dashSize={0.35} gapSize={0.2} />
          <Html position={[(rubberAnchor[0] + hoverPoint[0]) * 0.5, (rubberAnchor[1] + hoverPoint[1]) * 0.5, (rubberAnchor[2] + hoverPoint[2]) * 0.5 + 0.75]} center>
            <div className="pointer-events-none whitespace-nowrap rounded-sm border border-amber-600/70 bg-[#0a0a0a] px-2 py-0.5 font-mono text-[10px] tabular-nums text-zinc-100">
              <span className="font-semibold text-amber-400">H {formatLength(rHoriz, vs.displayUnit, 2)}</span>
              <span className="mx-1.5 text-zinc-500">|</span><span>{formatBearing(rDx, rDy)}</span>
              <span className="mx-1.5 text-zinc-500">|</span>
              <span className="text-zinc-300">ΔZ {rDz >= 0 ? "+" : ""}{formatLength(rDz, vs.displayUnit, 2)}{rHoriz > 0.05 ? ` (${((rDz / rHoriz) * 100).toFixed(1)}%)` : ""}</span>
              {vs.orthoMode && <span className="ml-1.5 rounded-sm bg-amber-600 px-1 py-0.5 text-[9px] font-bold text-black">ORTHO</span>}
            </div>
          </Html>
        </>
      )}

      {vs.measurePoints.map((pt, i) => <mesh key={i} position={pt}><sphereGeometry args={[0.25, 12, 12]} /><meshBasicMaterial color="#f59e0b" /></mesh>)}
      {vs.measurePoints.length === 2 && (() => {
        const [a, b] = vs.measurePoints, h = Math.hypot(b[0] - a[0], b[1] - a[1]), d3 = Math.hypot(h, b[2] - a[2]), dz = b[2] - a[2];
        return (
          <>
            <Line points={vs.measurePoints} color="#f59e0b" lineWidth={2.5} />
            <Html position={[(a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5, (a[2] + b[2]) * 0.5 + 0.8]} center>
              <div className="whitespace-nowrap rounded-sm border border-amber-600/70 bg-[#0a0a0a] px-2 py-0.5 font-mono text-[11px] tabular-nums text-amber-400">
                H {formatLength(h, vs.displayUnit, 2)} • {formatBearing(b[0] - a[0], b[1] - a[1])} • 3D {formatLength(d3, vs.displayUnit, 2)} • ΔZ {dz >= 0 ? "+" : ""}{formatLength(dz, vs.displayUnit, 2)}{h > 0.05 ? ` (${((dz / h) * 100).toFixed(1)}%)` : ""}
              </div>
            </Html>
          </>
        );
      })()}
    </group>
  );
}
