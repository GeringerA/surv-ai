"use client";

import React, { useEffect, useRef, useState } from "react";
import * as THREE from "three";
import { Canvas, useFrame, useThree } from "@react-three/fiber";
import {
  GizmoHelper,
  GizmoViewport,
  OrbitControls,
  OrthographicCamera,
  PerspectiveCamera,
} from "@react-three/drei";
import type { OrbitControls as OrbitControlsImpl } from "three-stdlib";

import { GeometryOverlay } from "@/components/canvas/GeometryOverlay";
import { LimitBoxLayer } from "@/components/canvas/LimitBoxLayer";
import { PointCloudMesh } from "@/components/canvas/PointCloudMesh";
import { ScanPlaneFX } from "@/components/canvas/ScanPlaneFX";
import { SurfaceMeshLayer } from "@/components/canvas/SurfaceMeshLayer";
import { useViewerStore } from "@/stores/viewerStore";

// Ensure global Z-up geospatial orientation across Three.js & OrbitControls
THREE.Object3D.DEFAULT_UP.set(0, 0, 1);

interface CameraRigProps {
  controlsRef: React.RefObject<OrbitControlsImpl | null>;
  perspRef: React.RefObject<THREE.PerspectiveCamera | null>;
  orthoRef: React.RefObject<THREE.OrthographicCamera | null>;
}

function CameraRig({ controlsRef, perspRef, orthoRef }: CameraRigProps) {
  const size = useThree((s) => s.size);
  const cameraPreset = useViewerStore((s) => s.cameraPreset);
  const cameraFocusTarget = useViewerStore((s) => s.cameraFocusTarget);
  const cameraProjection = useViewerStore((s) => s.cameraProjection);
  const savedTargetRef = useRef<[number, number, number]>([0, 0, 2]);
  const savedPosRef = useRef<[number, number, number]>([42, -46, 30]);
  const frameCount = useRef(0);
  const lastTime = useRef(0);

  useFrame(({ camera }) => {
    const now = performance.now();
    if (lastTime.current === 0) {
      lastTime.current = now;
      return;
    }
    frameCount.current += 1;
    if (now - lastTime.current >= 500) {
      const ctrl = controlsRef.current;
      if (ctrl) {
        savedTargetRef.current = [ctrl.target.x, ctrl.target.y, ctrl.target.z];
        savedPosRef.current = [camera.position.x, camera.position.y, camera.position.z];
      }
      const fps = Math.round((frameCount.current * 1000) / (now - lastTime.current));
      useViewerStore.getState().setFps(fps);
      frameCount.current = 0;
      lastTime.current = now;
    }
  });

  // Preserve view framing and match apparent scale when toggling Perspective <-> Orthographic
  useEffect(() => {
    const cam =
      cameraProjection === "orthographic" ? orthoRef.current : perspRef.current;
    if (!cam) return;
    const ctrl = controlsRef.current;
    const [tx, ty, tz] = savedTargetRef.current;
    const [px, py, pz] = savedPosRef.current;
    cam.up.set(0, 0, 1);
    cam.position.set(px, py, pz);

    const dist = Math.max(4, Math.hypot(px - tx, py - ty, pz - tz));
    if (cam instanceof THREE.OrthographicCamera) {
      const visibleH = 2 * dist * Math.tan(THREE.MathUtils.degToRad(25));
      cam.zoom = Math.max(1.5, Math.min(200, size.height / Math.max(4, visibleH)));
      cam.updateProjectionMatrix();
    } else if (cam instanceof THREE.PerspectiveCamera) {
      cam.zoom = 1;
      cam.updateProjectionMatrix();
    }

    if (ctrl) {
      ctrl.target.set(tx, ty, tz);
      ctrl.update();
    } else {
      cam.lookAt(tx, ty, tz);
    }
  }, [cameraProjection, controlsRef, orthoRef, perspRef, size.height]);

  useEffect(() => {
    if (cameraPreset.seq === 0) return;
    const cam =
      cameraProjection === "orthographic" ? orthoRef.current : perspRef.current;
    if (!cam) return;
    const ctrl = controlsRef.current;
    cam.up.set(0, 0, 1);

    const sIdx = useViewerStore.getState().spatialIndex;
    const bMin = sIdx?.boundsMin || [-40, -25, 0];
    const bMax = sIdx?.boundsMax || [40, 25, 10];
    const cx = (bMin[0] + bMax[0]) * 0.5;
    const cy = (bMin[1] + bMax[1]) * 0.5;
    const cz = (bMin[2] + bMax[2]) * 0.5;
    const spanX = Math.max(12, bMax[0] - bMin[0]);
    const spanY = Math.max(12, bMax[1] - bMin[1]);
    const spanZ = Math.max(8, bMax[2] - bMin[2]);
    const diag = Math.max(60, Math.hypot(spanX, spanY, spanZ));
    const dist = diag * 0.95;

    let nextPos: [number, number, number] = [cx + dist * 0.55, cy - dist * 0.65, cz + dist * 0.42];
    if (cameraPreset.preset === "top") {
      nextPos = [cx, cy - 0.01, cz + dist];
    } else if (cameraPreset.preset === "front") {
      nextPos = [cx, cy - dist, cz + spanZ * 0.25];
    } else if (cameraPreset.preset === "side") {
      nextPos = [cx + dist, cy, cz + spanZ * 0.25];
    }
    cam.position.set(nextPos[0], nextPos[1], nextPos[2]);
    savedPosRef.current = nextPos;
    savedTargetRef.current = [cx, cy, cz];

    if (cam instanceof THREE.OrthographicCamera) {
      const aspect = Math.max(0.4, size.width / Math.max(1, size.height));
      let visibleH = spanY * 1.15;
      if (cameraPreset.preset === "top" || cameraPreset.preset === "iso") {
        visibleH = Math.max(spanY * 1.12, (spanX * 1.12) / aspect);
      } else if (cameraPreset.preset === "front" || cameraPreset.preset === "side") {
        const horiz = cameraPreset.preset === "front" ? spanX : spanY;
        visibleH = Math.max(spanZ * 1.6, (horiz * 1.12) / aspect);
      }
      cam.zoom = Math.max(0.8, Math.min(200, size.height / Math.max(8, visibleH)));
      cam.updateProjectionMatrix();
    }

    if (ctrl) {
      ctrl.target.set(cx, cy, cz);
      ctrl.update();
    } else {
      cam.lookAt(cx, cy, cz);
    }
  }, [cameraPreset, cameraProjection, controlsRef, orthoRef, perspRef, size.height, size.width]);

  useEffect(() => {
    if (!cameraFocusTarget) return;
    const cam =
      cameraProjection === "orthographic" ? orthoRef.current : perspRef.current;
    if (!cam) return;
    const ctrl = controlsRef.current;
    cam.up.set(0, 0, 1);
    const [cx, cy, cz] = cameraFocusTarget.center;
    const dist = Math.max(9, cameraFocusTarget.radius * 2.1);

    const curTarget = ctrl ? ctrl.target : new THREE.Vector3(cx, cy, cz);
    const offset = cam.position.clone().sub(curTarget);
    if (offset.lengthSq() < 0.5) {
      offset.set(dist * 0.7, -dist * 0.7, dist * 0.55);
    } else {
      offset.normalize().multiplyScalar(dist);
    }
    const npx = cx + offset.x;
    const npy = cy + offset.y;
    const npz = cz + Math.max(2.5, offset.z);
    cam.position.set(npx, npy, npz);
    savedPosRef.current = [npx, npy, npz];
    savedTargetRef.current = [cx, cy, cz];

    if (cam instanceof THREE.OrthographicCamera) {
      const visibleH = Math.max(6, cameraFocusTarget.radius * 2.4);
      cam.zoom = Math.max(4, Math.min(200, size.height / visibleH));
      cam.updateProjectionMatrix();
    }

    if (ctrl) {
      ctrl.target.set(cx, cy, cz);
      ctrl.update();
    } else {
      cam.lookAt(cx, cy, cz);
    }
  }, [cameraFocusTarget, cameraProjection, controlsRef, orthoRef, perspRef, size.height]);

  return null;
}

export default function ViewerCanvas() {
  const [orbitEnabled, setOrbitEnabled] = useState(true);
  const [shiftHeld, setShiftHeld] = useState(false);
  const controlsRef = useRef<OrbitControlsImpl | null>(null);
  const perspRef = useRef<THREE.PerspectiveCamera | null>(null);
  const orthoRef = useRef<THREE.OrthographicCamera | null>(null);
  const activeTool = useViewerStore((s) => s.activeTool);
  const cameraProjection = useViewerStore((s) => s.cameraProjection);
  const spatialIndex = useViewerStore((s) => s.spatialIndex);
  const pointCount = useViewerStore((s) => s.cloudData?.pointCount || 0);

  const cloudDiag = spatialIndex ? Math.max(80, spatialIndex.diagonal) : 120;
  const farClip = Math.max(1500, cloudDiag * 6);
  const maxOrbitDist = Math.max(300, cloudDiag * 3.5);
  const gridSize = Math.min(2000, Math.max(120, Math.ceil(cloudDiag / 40) * 40));

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Shift") setShiftHeld(true);
    };
    const onKeyUp = (e: KeyboardEvent) => {
      if (e.key === "Shift") setShiftHeld(false);
    };
    const onBlur = () => setShiftHeld(false);
    window.addEventListener("keydown", onKeyDown);
    window.addEventListener("keyup", onKeyUp);
    window.addEventListener("blur", onBlur);
    return () => {
      window.removeEventListener("keydown", onKeyDown);
      window.removeEventListener("keyup", onKeyUp);
      window.removeEventListener("blur", onBlur);
    };
  }, []);

  const isSelectOrOrbit = activeTool === "orbit";

  return (
    <div
      className={`relative h-full w-full bg-black ${isSelectOrOrbit ? "cursor-default" : "cursor-crosshair"}`}
      onContextMenu={(e) => e.preventDefault()}
    >
      <Canvas
        dpr={pointCount > 400_000 ? 1 : [1, 1.5]}
        gl={{ antialias: false, powerPreference: "high-performance" }}
      >
        <PerspectiveCamera
          ref={perspRef}
          makeDefault={cameraProjection === "perspective"}
          fov={50}
          near={0.2}
          far={farClip}
          position={[42, -46, 30]}
          up={[0, 0, 1]}
        />
        <OrthographicCamera
          ref={orthoRef}
          makeDefault={cameraProjection === "orthographic"}
          near={-farClip}
          far={farClip}
          position={[42, -46, 30]}
          zoom={12}
          up={[0, 0, 1]}
        />

        <color attach="background" args={["#000000"]} />
        <ambientLight intensity={0.45} />
        <hemisphereLight args={["#ffffff", "#334155", 0.65]} />
        <directionalLight position={[60, -50, 90]} intensity={0.95} />
        <directionalLight position={[-50, 60, 45]} intensity={0.4} />

        {/* Geospatial Z-up reference grid */}
        <gridHelper
          args={[gridSize, Math.min(80, Math.max(40, Math.round(gridSize / 5))), "#262626", "#121212"]}
          rotation={[Math.PI / 2, 0, 0]}
          position={[0, 0, -0.05]}
        />

        <CameraRig controlsRef={controlsRef} perspRef={perspRef} orthoRef={orthoRef} />
        <PointCloudMesh setOrbitEnabled={setOrbitEnabled} />
        <SurfaceMeshLayer />
        <GeometryOverlay setOrbitEnabled={setOrbitEnabled} />
        <LimitBoxLayer />
        <ScanPlaneFX />

        <OrbitControls
          key={cameraProjection}
          ref={controlsRef}
          makeDefault
          enabled={orbitEnabled && activeTool !== "lasso" && activeTool !== "limit_box"}
          enableDamping={false}
          maxDistance={maxOrbitDist}
          minDistance={2}
          minZoom={2}
          maxZoom={250}
          target={[0, 0, 2]}
          mouseButtons={{
            LEFT: isSelectOrOrbit
              ? cameraProjection === "orthographic"
                ? THREE.MOUSE.PAN
                : THREE.MOUSE.ROTATE
              : undefined,
            MIDDLE: shiftHeld ? THREE.MOUSE.ROTATE : THREE.MOUSE.PAN,
            RIGHT: THREE.MOUSE.ROTATE,
          }}
        />

        <GizmoHelper alignment="bottom-left" margin={[72, 72]}>
          <GizmoViewport
            axisColors={["#ef4444", "#22c55e", "#d97706"]}
            labelColor="#e4e4e7"
          />
        </GizmoHelper>
      </Canvas>
    </div>
  );
}
