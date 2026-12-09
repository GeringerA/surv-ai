"use client";

import React, { useEffect, useMemo, useRef, useState } from "react";
import * as THREE from "three";
import { useThree } from "@react-three/fiber";
import { Html, Line } from "@react-three/drei";
import { useShallow } from "zustand/react/shallow";

import { formatLength } from "@/lib/units";
import { useLabelStore } from "@/stores/labelStore";
import { useViewerStore } from "@/stores/viewerStore";

interface DragRect { x0: number; y0: number; x1: number; y1: number; z: number }

export function LimitBoxLayer() {
  const { camera, gl } = useThree();
  const { activeTool, limitBox, spatialIndex, displayUnit } = useViewerStore(
    useShallow((s) => ({ activeTool: s.activeTool, limitBox: s.limitBox, spatialIndex: s.spatialIndex, displayUnit: s.displayUnit }))
  );

  const [dragRect, setDragRect] = useState<DragRect | null>(null);
  const dragRef = useRef<DragRect | null>(null);
  const rcRef = useRef(new THREE.Raycaster());
  const planeRef = useRef(new THREE.Plane(new THREE.Vector3(0, 0, 1), 0));
  const hitVecRef = useRef(new THREE.Vector3());
  const refZ = spatialIndex ? spatialIndex.boundsMin[2] : 0;

  useEffect(() => {
    if (activeTool !== "limit_box") { dragRef.current = null; return; }
    const dom = gl.domElement;
    const project = (cx: number, cy: number): [number, number] | null => {
      const r = dom.getBoundingClientRect();
      if (r.width <= 0 || r.height <= 0) return null;
      planeRef.current.set(new THREE.Vector3(0, 0, 1), -refZ);
      rcRef.current.setFromCamera(new THREE.Vector2(((cx - r.left) / r.width) * 2 - 1, -((cy - r.top) / r.height) * 2 + 1), camera);
      const hit = rcRef.current.ray.intersectPlane(planeRef.current, hitVecRef.current);
      return hit ? [hit.x, hit.y] : null;
    };

    const onDown = (e: PointerEvent) => {
      if (e.button !== 0) return;
      const pt = project(e.clientX, e.clientY);
      if (!pt) return;
      try { dom.setPointerCapture(e.pointerId); } catch { /* ignore */ }
      const next: DragRect = { x0: pt[0], y0: pt[1], x1: pt[0], y1: pt[1], z: refZ };
      dragRef.current = next; setDragRect(next);
    };
    const onMove = (e: PointerEvent) => {
      if (!dragRef.current) return;
      const pt = project(e.clientX, e.clientY);
      if (!pt) return;
      const next: DragRect = { ...dragRef.current, x1: pt[0], y1: pt[1] };
      dragRef.current = next; setDragRect(next);
    };
    const onUp = (e: PointerEvent) => {
      const d = dragRef.current;
      if (!d) return;
      try { dom.releasePointerCapture(e.pointerId); } catch { /* ignore */ }
      dragRef.current = null; setDragRect(null);
      const minX = Math.min(d.x0, d.x1), maxX = Math.max(d.x0, d.x1), minY = Math.min(d.y0, d.y1), maxY = Math.max(d.y0, d.y1);
      if (maxX - minX < 0.15 || maxY - minY < 0.15) return;

      const state = useViewerStore.getState(), cd = state.cloudData;
      let loZ = cd ? cd.minZ : -5, hiZ = cd ? cd.maxZ : 15, pointCount = 0;
      if (cd) {
        let fMin = Infinity, fMax = -Infinity;
        for (let i = 0; i < cd.positions.length; i += 3) {
          const px = cd.positions[i], py = cd.positions[i + 1];
          if (px >= minX && px <= maxX && py >= minY && py <= maxY) {
            const pz = cd.positions[i + 2];
            if (pz < fMin) fMin = pz; if (pz > fMax) fMax = pz;
            pointCount++;
          }
        }
        loZ = (pointCount > 0 ? fMin : cd.minZ) - 0.5;
        hiZ = (pointCount > 0 ? fMax : cd.maxZ) + 0.5;
      }
      state.setLimitBox({ enabled: true, min: [minX, minY, loZ], max: [maxX, maxY, hiZ], pointCount });
      state.setActiveTool("orbit");
    };

    const onEsc = (e: KeyboardEvent) => {
      if (e.key === "Escape" && dragRef.current) {
        e.preventDefault(); e.stopImmediatePropagation(); e.stopPropagation();
        dragRef.current = null; setDragRect(null);
        useLabelStore.getState().showHistoryToast("Cancelled limit box drag");
      }
    };
    dom.addEventListener("pointerdown", onDown); dom.addEventListener("pointermove", onMove);
    dom.addEventListener("pointerup", onUp); dom.addEventListener("pointercancel", onUp);
    window.addEventListener("keydown", onEsc, true);
    return () => {
      dom.removeEventListener("pointerdown", onDown); dom.removeEventListener("pointermove", onMove);
      dom.removeEventListener("pointerup", onUp); dom.removeEventListener("pointercancel", onUp);
      window.removeEventListener("keydown", onEsc, true);
    };
  }, [activeTool, camera, gl, refZ]);

  const boxDims = useMemo(() => {
    if (!limitBox?.enabled) return null;
    const sx = Math.max(0.1, limitBox.max[0] - limitBox.min[0]), sy = Math.max(0.1, limitBox.max[1] - limitBox.min[1]), sz = Math.max(0.2, limitBox.max[2] - limitBox.min[2]);
    const boxGeom = new THREE.BoxGeometry(sx, sy, sz), edgesGeom = new THREE.EdgesGeometry(boxGeom);
    boxGeom.dispose();
    return { sx, sy, sz, cx: (limitBox.min[0] + limitBox.max[0]) * 0.5, cy: (limitBox.min[1] + limitBox.max[1]) * 0.5, cz: (limitBox.min[2] + limitBox.max[2]) * 0.5, edgesGeom };
  }, [limitBox]);
  useEffect(() => () => boxDims?.edgesGeom.dispose(), [boxDims]);

  const ad = activeTool === "limit_box" ? dragRect : null;
  const dMinX = ad ? Math.min(ad.x0, ad.x1) : 0, dMaxX = ad ? Math.max(ad.x0, ad.x1) : 0;
  const dMinY = ad ? Math.min(ad.y0, ad.y1) : 0, dMaxY = ad ? Math.max(ad.y0, ad.y1) : 0;
  const dW = dMaxX - dMinX, dH = dMaxY - dMinY, dZ = (ad?.z ?? 0) + 0.08;

  return (
    <group>
      {ad && dW > 0.05 && dH > 0.05 && (
        <group>
          <mesh position={[(dMinX + dMaxX) * 0.5, (dMinY + dMaxY) * 0.5, dZ]}>
            <planeGeometry args={[dW, dH]} /><meshBasicMaterial color="#f59e0b" transparent opacity={0.14} side={THREE.DoubleSide} depthWrite={false} />
          </mesh>
          <Line points={[[dMinX, dMinY, dZ + 0.02], [dMaxX, dMinY, dZ + 0.02], [dMaxX, dMaxY, dZ + 0.02], [dMinX, dMaxY, dZ + 0.02], [dMinX, dMinY, dZ + 0.02]]} color="#f59e0b" lineWidth={2} />
          <Html position={[(dMinX + dMaxX) * 0.5, (dMinY + dMaxY) * 0.5, dZ + 0.4]} center>
            <div className="pointer-events-none whitespace-nowrap rounded-sm border border-amber-500/80 bg-[#0a0a0a]/95 px-2 py-0.5 font-mono text-[10px] font-semibold tabular-nums text-amber-300">
              {formatLength(dW, displayUnit, 1)} × {formatLength(dH, displayUnit, 1)}
            </div>
          </Html>
        </group>
      )}
      {boxDims && (
        <group position={[boxDims.cx, boxDims.cy, boxDims.cz]}>
          <lineSegments geometry={boxDims.edgesGeom}><lineBasicMaterial color="#06b6d4" /></lineSegments>
          <mesh position={[0, 0, -boxDims.sz * 0.5]}>
            <planeGeometry args={[boxDims.sx, boxDims.sy]} /><meshBasicMaterial color="#06b6d4" transparent opacity={0.05} side={THREE.DoubleSide} depthWrite={false} />
          </mesh>
        </group>
      )}
    </group>
  );
}
