"use client";

import React, { useEffect, useMemo, useRef, useState } from "react";
import * as THREE from "three";
import { useThree } from "@react-three/fiber";
import { Html, Line } from "@react-three/drei";

import { formatLength } from "@/lib/units";
import { useViewerStore } from "@/stores/viewerStore";

interface DragRect {
  x0: number;
  y0: number;
  x1: number;
  y1: number;
  z: number;
}

export function LimitBoxLayer() {
  const { camera, gl } = useThree();
  const activeTool = useViewerStore((s) => s.activeTool);
  const limitBox = useViewerStore((s) => s.limitBox);
  const spatialIndex = useViewerStore((s) => s.spatialIndex);
  const displayUnit = useViewerStore((s) => s.displayUnit);

  const [dragRect, setDragRect] = useState<DragRect | null>(null);
  const dragRef = useRef<DragRect | null>(null);
  const raycasterRef = useRef(new THREE.Raycaster());
  const planeRef = useRef(new THREE.Plane(new THREE.Vector3(0, 0, 1), 0));
  const hitVecRef = useRef(new THREE.Vector3());

  const refZ = spatialIndex ? spatialIndex.boundsMin[2] : 0;

  useEffect(() => {
    if (activeTool !== "limit_box") {
      dragRef.current = null;
      return;
    }

    const dom = gl.domElement;

    const projectToRefPlane = (clientX: number, clientY: number): [number, number] | null => {
      const rect = dom.getBoundingClientRect();
      if (rect.width <= 0 || rect.height <= 0) return null;
      const ndcX = ((clientX - rect.left) / rect.width) * 2 - 1;
      const ndcY = -((clientY - rect.top) / rect.height) * 2 + 1;
      planeRef.current.set(new THREE.Vector3(0, 0, 1), -refZ);
      raycasterRef.current.setFromCamera(new THREE.Vector2(ndcX, ndcY), camera);
      const hit = raycasterRef.current.ray.intersectPlane(planeRef.current, hitVecRef.current);
      if (!hit) return null;
      return [hit.x, hit.y];
    };

    const onPointerDown = (e: PointerEvent) => {
      if (e.button !== 0) return;
      const pt = projectToRefPlane(e.clientX, e.clientY);
      if (!pt) return;
      try {
        dom.setPointerCapture(e.pointerId);
      } catch {
        // Ignore if pointer capture is unavailable
      }
      const next: DragRect = { x0: pt[0], y0: pt[1], x1: pt[0], y1: pt[1], z: refZ };
      dragRef.current = next;
      setDragRect(next);
    };

    const onPointerMove = (e: PointerEvent) => {
      if (!dragRef.current) return;
      const pt = projectToRefPlane(e.clientX, e.clientY);
      if (!pt) return;
      const next: DragRect = {
        ...dragRef.current,
        x1: pt[0],
        y1: pt[1],
      };
      dragRef.current = next;
      setDragRect(next);
    };

    const onPointerUp = (e: PointerEvent) => {
      const d = dragRef.current;
      if (!d) return;
      try {
        dom.releasePointerCapture(e.pointerId);
      } catch {
        // Ignore
      }
      dragRef.current = null;
      setDragRect(null);

      const minX = Math.min(d.x0, d.x1);
      const maxX = Math.max(d.x0, d.x1);
      const minY = Math.min(d.y0, d.y1);
      const maxY = Math.max(d.y0, d.y1);
      if (maxX - minX < 0.4 || maxY - minY < 0.4) return;

      const state = useViewerStore.getState();
      const cd = state.cloudData;
      let localMinZ = cd ? cd.minZ : -5;
      let localMaxZ = cd ? cd.maxZ : 15;
      let pointCount = 0;

      if (cd) {
        const pos = cd.positions;
        let foundMin = Infinity;
        let foundMax = -Infinity;
        for (let i = 0; i < pos.length; i += 3) {
          const px = pos[i];
          const py = pos[i + 1];
          if (px >= minX && px <= maxX && py >= minY && py <= maxY) {
            const pz = pos[i + 2];
            if (pz < foundMin) foundMin = pz;
            if (pz > foundMax) foundMax = pz;
            pointCount += 1;
          }
        }
        if (pointCount > 0) {
          localMinZ = foundMin - 0.5;
          localMaxZ = foundMax + 0.5;
        } else {
          localMinZ = cd.minZ - 0.5;
          localMaxZ = cd.maxZ + 0.5;
        }
      }

      state.setLimitBox({
        enabled: true,
        min: [minX, minY, localMinZ],
        max: [maxX, maxY, localMaxZ],
        pointCount,
      });
      state.setActiveTool("orbit");
    };

    dom.addEventListener("pointerdown", onPointerDown);
    dom.addEventListener("pointermove", onPointerMove);
    dom.addEventListener("pointerup", onPointerUp);
    dom.addEventListener("pointercancel", onPointerUp);
    return () => {
      dom.removeEventListener("pointerdown", onPointerDown);
      dom.removeEventListener("pointermove", onPointerMove);
      dom.removeEventListener("pointerup", onPointerUp);
      dom.removeEventListener("pointercancel", onPointerUp);
    };
  }, [activeTool, camera, gl, refZ]);

  const boxDims = useMemo(() => {
    if (!limitBox?.enabled) return null;
    const sx = Math.max(0.1, limitBox.max[0] - limitBox.min[0]);
    const sy = Math.max(0.1, limitBox.max[1] - limitBox.min[1]);
    const sz = Math.max(0.2, limitBox.max[2] - limitBox.min[2]);
    const cx = (limitBox.min[0] + limitBox.max[0]) * 0.5;
    const cy = (limitBox.min[1] + limitBox.max[1]) * 0.5;
    const cz = (limitBox.min[2] + limitBox.max[2]) * 0.5;
    const boxGeom = new THREE.BoxGeometry(sx, sy, sz);
    const edgesGeom = new THREE.EdgesGeometry(boxGeom);
    boxGeom.dispose();
    return { sx, sy, sz, cx, cy, cz, edgesGeom };
  }, [limitBox]);

  useEffect(() => {
    return () => {
      boxDims?.edgesGeom.dispose();
    };
  }, [boxDims]);

  const activeDrag = activeTool === "limit_box" ? dragRect : null;
  const dMinX = activeDrag ? Math.min(activeDrag.x0, activeDrag.x1) : 0;
  const dMaxX = activeDrag ? Math.max(activeDrag.x0, activeDrag.x1) : 0;
  const dMinY = activeDrag ? Math.min(activeDrag.y0, activeDrag.y1) : 0;
  const dMaxY = activeDrag ? Math.max(activeDrag.y0, activeDrag.y1) : 0;
  const dW = dMaxX - dMinX;
  const dH = dMaxY - dMinY;
  const dZ = (activeDrag?.z ?? 0) + 0.08;

  return (
    <group>
      {/* Live drag selection preview */}
      {activeDrag && dW > 0.05 && dH > 0.05 && (
        <group>
          <mesh position={[(dMinX + dMaxX) * 0.5, (dMinY + dMaxY) * 0.5, dZ]}>
            <planeGeometry args={[dW, dH]} />
            <meshBasicMaterial
              color="#f59e0b"
              transparent
              opacity={0.14}
              side={THREE.DoubleSide}
              depthWrite={false}
            />
          </mesh>
          <Line
            points={[
              [dMinX, dMinY, dZ + 0.02],
              [dMaxX, dMinY, dZ + 0.02],
              [dMaxX, dMaxY, dZ + 0.02],
              [dMinX, dMaxY, dZ + 0.02],
              [dMinX, dMinY, dZ + 0.02],
            ]}
            color="#f59e0b"
            lineWidth={2}
          />
          <Html position={[(dMinX + dMaxX) * 0.5, (dMinY + dMaxY) * 0.5, dZ + 0.4]} center>
            <div className="pointer-events-none whitespace-nowrap rounded-sm border border-amber-500/80 bg-[#0a0a0a]/95 px-2 py-0.5 font-mono text-[10px] font-semibold tabular-nums text-amber-300">
              {formatLength(dW, displayUnit, 1)} × {formatLength(dH, displayUnit, 1)}
            </div>
          </Html>
        </group>
      )}

      {/* Active 3D Limit Box wireframe */}
      {boxDims && (
        <group position={[boxDims.cx, boxDims.cy, boxDims.cz]}>
          <lineSegments geometry={boxDims.edgesGeom}>
            <lineBasicMaterial color="#06b6d4" />
          </lineSegments>
          <mesh position={[0, 0, -boxDims.sz * 0.5]}>
            <planeGeometry args={[boxDims.sx, boxDims.sy]} />
            <meshBasicMaterial
              color="#06b6d4"
              transparent
              opacity={0.05}
              side={THREE.DoubleSide}
              depthWrite={false}
            />
          </mesh>
        </group>
      )}
    </group>
  );
}
