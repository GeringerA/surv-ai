"use client";

import React, { useEffect, useMemo, useRef, useState } from "react";
import * as THREE from "three";
import { Canvas, useFrame, useThree } from "@react-three/fiber";
import { GizmoHelper, GizmoViewport, OrthographicCamera, PerspectiveCamera } from "@react-three/drei";
import { useShallow } from "zustand/react/shallow";

import { GeometryOverlay } from "@/components/canvas/GeometryOverlay";
import { LimitBoxLayer } from "@/components/canvas/LimitBoxLayer";
import { PointCloudMesh } from "@/components/canvas/PointCloudMesh";
import { PresenceLayer } from "@/components/canvas/PresenceLayer";
import { ScanPlaneFX } from "@/components/canvas/ScanPlaneFX";
import { SurfaceMeshLayer } from "@/components/canvas/SurfaceMeshLayer";
import { notifyCameraInteraction, setCurrentCameraPivot } from "@/lib/cameraPerf";
import { Vec3 } from "@/lib/spatial";
import { useCollabStore } from "@/stores/collabStore";
import { useViewerStore } from "@/stores/viewerStore";

THREE.Object3D.DEFAULT_UP.set(0, 0, 1);
const WORLD_UP = new THREE.Vector3(0, 0, 1);
const MAX_ABS_PITCH = THREE.MathUtils.degToRad(88.5);
const FLY_KEYS = new Set(["w", "a", "s", "d", "q", "z", "arrowup", "arrowdown", "arrowleft", "arrowright"]);

function buildLevelZUpQuaternion(forward: THREE.Vector3, fallbackRight?: THREE.Vector3): THREE.Quaternion {
  const fwd = forward.clone().normalize();
  const right = new THREE.Vector3().crossVectors(fwd, WORLD_UP);
  if (right.lengthSq() < 1e-8) {
    if (fallbackRight && fallbackRight.lengthSq() > 1e-8) right.copy(fallbackRight).normalize();
    else right.set(1, 0, 0);
  } else right.normalize();
  const up = new THREE.Vector3().crossVectors(right, fwd).normalize();
  return new THREE.Quaternion().setFromRotationMatrix(new THREE.Matrix4().makeBasis(right, up, fwd.clone().negate()));
}

function orientCameraToPivot(cam: THREE.Camera, pivot: THREE.Vector3, fallbackRight?: THREE.Vector3) {
  cam.up.set(0, 0, 1);
  const fwd = pivot.clone().sub(cam.position);
  if (fwd.lengthSq() > 1e-8) cam.quaternion.copy(buildLevelZUpQuaternion(fwd, fallbackRight));
  cam.updateMatrixWorld();
}

function rotateCameraAroundPivot(cam: THREE.Camera, pivot: THREE.Vector3, deltaYaw: number, deltaPitch: number) {
  const fwd = new THREE.Vector3();
  cam.getWorldDirection(fwd);
  fwd.normalize();
  const curPitch = Math.asin(THREE.MathUtils.clamp(fwd.z, -1, 1));
  const actualPitch = THREE.MathUtils.clamp(curPitch + deltaPitch, -MAX_ABS_PITCH, MAX_ABS_PITCH) - curPitch;
  const right = new THREE.Vector3().crossVectors(fwd, WORLD_UP);
  if (right.lengthSq() < 1e-8) { right.set(1, 0, 0).applyQuaternion(cam.quaternion); right.z = 0; }
  if (right.lengthSq() < 1e-8) right.set(1, 0, 0);
  right.normalize();

  const qYaw = new THREE.Quaternion().setFromAxisAngle(WORLD_UP, deltaYaw);
  const qTotal = new THREE.Quaternion().multiplyQuaternions(qYaw, new THREE.Quaternion().setFromAxisAngle(right, actualPitch));
  const offset = cam.position.clone().sub(pivot).applyQuaternion(qTotal);
  cam.position.copy(pivot).add(offset);
  cam.quaternion.copy(buildLevelZUpQuaternion(fwd.clone().applyQuaternion(qTotal).normalize(), right.clone().applyQuaternion(qYaw)));
  cam.up.set(0, 0, 1);
  cam.updateMatrixWorld();
}

function pickCloudAtClientXY(clientX: number, clientY: number, cam: THREE.Camera, dom: HTMLElement, maxPerBucket = 160): Vec3 | null {
  const v = useViewerStore.getState();
  const useDet = Boolean(v.limitBox?.enabled && v.detailEnabled && v.detailCloudData && v.detailSpatialIndex);
  const sIdx = useDet ? v.detailSpatialIndex : v.spatialIndex, cData = useDet ? v.detailCloudData : v.cloudData;
  const rect = dom.getBoundingClientRect();
  if (!sIdx || !cData || rect.width <= 0 || rect.height <= 0) return null;
  const rc = new THREE.Raycaster();
  rc.setFromCamera(new THREE.Vector2(((clientX - rect.left) / rect.width) * 2 - 1, -((clientY - rect.top) / rect.height) * 2 + 1), cam);
  const hit = sIdx.raycastPoint(
    [rc.ray.origin.x, rc.ray.origin.y, rc.ray.origin.z], [rc.ray.direction.x, rc.ray.direction.y, rc.ray.direction.z],
    Math.max(240, sIdx.diagonal * 3), useDet ? 0.25 : 0.85, v.visibleClasses, cData.classification, v.clipZRange, maxPerBucket
  );
  return hit ? hit.point : null;
}

interface SmoothFlyState {
  startPos: THREE.Vector3; endPos: THREE.Vector3;
  startQuat: THREE.Quaternion; endQuat: THREE.Quaternion;
  endPivot: THREE.Vector3; startZoom?: number; endZoom?: number;
  startTime: number; durationMs: number;
}

function SurveyCameraController({
  orbitEnabled, perspRef, orthoRef, pivotRef, maxOrbitDist,
}: {
  orbitEnabled: boolean;
  perspRef: React.RefObject<THREE.PerspectiveCamera | null>;
  orthoRef: React.RefObject<THREE.OrthographicCamera | null>;
  pivotRef: React.MutableRefObject<THREE.Vector3>;
  maxOrbitDist: number;
}) {
  const { size, gl } = useThree();
  const { cameraPreset, cameraFocusTarget, cameraPivotTarget, cameraProjection, cameraFov } = useViewerStore(
    useShallow((s) => ({
      cameraPreset: s.cameraPreset, cameraFocusTarget: s.cameraFocusTarget,
      cameraPivotTarget: s.cameraPivotTarget, cameraProjection: s.cameraProjection, cameraFov: s.cameraFov,
    }))
  );

  const orbitEnabledRef = useRef(orbitEnabled);
  useEffect(() => { orbitEnabledRef.current = orbitEnabled; }, [orbitEnabled]);

  const savedPosRef = useRef<[number, number, number]>([42, -46, 30]);
  const initializedRef = useRef(false);
  const frameCount = useRef(0);
  const lastTime = useRef(0);
  const keysHeldRef = useRef<Set<string>>(new Set());
  const modHeldRef = useRef({ shift: false, alt: false });
  const smoothFlyRef = useRef<SmoothFlyState | null>(null);
  const pivotGizmoRef = useRef<THREE.Group | null>(null);
  const pivotShowUntilRef = useRef(0);
  const wheelAnchorRef = useRef<{ point: Vec3 | null; x: number; y: number; ts: number }>({ point: null, x: -1, y: -1, ts: 0 });
  const dragRef = useRef<{
    active: boolean; mode: "orbit" | "look" | "pan"; button: number; downX: number; downY: number;
    lastX: number; lastY: number; moved: boolean; panPlane: THREE.Plane; grabPt: THREE.Vector3;
  } | null>(null);

  const crosshairGeom = useMemo(() => {
    const geom = new THREE.BufferGeometry();
    geom.setAttribute("position", new THREE.BufferAttribute(new Float32Array([-2.2, 0, 0, 2.2, 0, 0, 0, -2.2, 0, 0, 2.2, 0, 0, 0, -2.2, 0, 0, 2.2]), 3));
    return geom;
  }, []);
  useEffect(() => () => crosshairGeom.dispose(), [crosshairGeom]);

  useFrame(({ camera }, delta) => {
    const now = performance.now();
    if (!initializedRef.current) {
      initializedRef.current = true;
      orientCameraToPivot(camera, pivotRef.current);
      savedPosRef.current = [camera.position.x, camera.position.y, camera.position.z];
      setCurrentCameraPivot([pivotRef.current.x, pivotRef.current.y, pivotRef.current.z]);
    }

    const fly = smoothFlyRef.current;
    if (fly) {
      const t = Math.min(1, (now - fly.startTime) / fly.durationMs), ease = 1 - (1 - t) ** 3;
      camera.position.lerpVectors(fly.startPos, fly.endPos, ease);
      camera.quaternion.slerpQuaternions(fly.startQuat, fly.endQuat, ease);
      camera.up.set(0, 0, 1);
      if (camera instanceof THREE.OrthographicCamera && fly.startZoom !== undefined && fly.endZoom !== undefined) {
        camera.zoom = fly.startZoom + (fly.endZoom - fly.startZoom) * ease;
        camera.updateProjectionMatrix();
      }
      camera.updateMatrixWorld();
      notifyCameraInteraction(120);
      if (t >= 1) {
        pivotRef.current.copy(fly.endPivot);
        savedPosRef.current = [camera.position.x, camera.position.y, camera.position.z];
        smoothFlyRef.current = null;
      }
    } else {
      const cs = useCollabStore.getState();
      if (cs.followingId) {
        const peer = cs.participants.find((p) => p.session_id === cs.followingId);
        if (peer?.camera_pos && peer?.camera_target) {
          const tgtPos = new THREE.Vector3(...peer.camera_pos);
          const tgtPivot = new THREE.Vector3(...peer.camera_target);
          camera.position.lerp(tgtPos, 0.12);
          pivotRef.current.lerp(tgtPivot, 0.12);
          orientCameraToPivot(camera, pivotRef.current);
          savedPosRef.current = [camera.position.x, camera.position.y, camera.position.z];
          notifyCameraInteraction(100);
        }
      }
    }

    if (keysHeldRef.current.size > 0) {
      const k = keysHeldRef.current;
      const fwdIn = (k.has("w") || k.has("arrowup") ? 1 : 0) - (k.has("s") || k.has("arrowdown") ? 1 : 0);
      const strafeIn = (k.has("d") || k.has("arrowright") ? 1 : 0) - (k.has("a") || k.has("arrowleft") ? 1 : 0);
      const elevIn = (k.has("q") ? 1 : 0) - (k.has("z") ? 1 : 0);
      if (fwdIn || strafeIn || elevIn) {
        smoothFlyRef.current = null;
        if (useCollabStore.getState().followingId) useCollabStore.getState().setFollowingId(null);
        const dt = Math.min(0.05, Math.max(0.001, delta));
        const speedMult = modHeldRef.current.shift ? 3.0 : modHeldRef.current.alt ? 0.2 : 1.0;
        const speed = Math.max(0.008, camera.position.distanceTo(pivotRef.current) * 0.9) * speedMult * dt;
        const fwd = new THREE.Vector3();
        camera.getWorldDirection(fwd);
        const right = new THREE.Vector3().crossVectors(fwd, WORLD_UP);
        if (right.lengthSq() > 1e-6) right.normalize(); else right.set(1, 0, 0);
        const move = new THREE.Vector3().addScaledVector(fwd, fwdIn * speed).addScaledVector(right, strafeIn * speed);
        move.z += elevIn * speed;
        camera.position.add(move); pivotRef.current.add(move);
        if (camera instanceof THREE.OrthographicCamera && fwdIn !== 0) {
          camera.zoom = Math.max(0.5, Math.min(50000, camera.zoom * Math.pow(1.0 + 1.8 * speedMult * dt, fwdIn)));
          camera.updateProjectionMatrix();
        }
        camera.updateMatrixWorld();
        savedPosRef.current = [camera.position.x, camera.position.y, camera.position.z];
        notifyCameraInteraction(140);
      }
    }

    const gizmo = pivotGizmoRef.current;
    if (gizmo) {
      const show = (dragRef.current?.active && (dragRef.current.mode === "orbit" || dragRef.current.mode === "pan")) || pivotShowUntilRef.current > now;
      gizmo.visible = show;
      if (show) {
        gizmo.position.copy(pivotRef.current);
        gizmo.scale.setScalar(
          camera instanceof THREE.OrthographicCamera ? Math.max(0.002, 14 / Math.max(1, camera.zoom)) : Math.max(0.002, camera.position.distanceTo(pivotRef.current) * 0.018)
        );
      }
    }

    if (lastTime.current === 0) { lastTime.current = now; return; }
    frameCount.current += 1;
    if (now - lastTime.current >= 500) {
      savedPosRef.current = [camera.position.x, camera.position.y, camera.position.z];
      setCurrentCameraPivot([pivotRef.current.x, pivotRef.current.y, pivotRef.current.z]);
      const vsNow = useViewerStore.getState();
      vsNow.setFps(Math.round((frameCount.current * 1000) / (now - lastTime.current)));
      useCollabStore.getState().publishLocalPresence({
        cursor_xyz: vsNow.cursorWorldPos,
        camera_pos: [camera.position.x, camera.position.y, camera.position.z],
        camera_target: [pivotRef.current.x, pivotRef.current.y, pivotRef.current.z],
        active_tool: vsNow.activeTool,
      });
      frameCount.current = 0; lastTime.current = now;
    }
  });

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const t = e.target as HTMLElement | null;
      if (t instanceof HTMLInputElement || t instanceof HTMLTextAreaElement || t instanceof HTMLSelectElement || t?.isContentEditable || e.ctrlKey || e.metaKey) return;
      modHeldRef.current = { shift: e.shiftKey, alt: e.altKey };
      if (FLY_KEYS.has(e.key.toLowerCase())) keysHeldRef.current.add(e.key.toLowerCase());
    };
    const onKeyUp = (e: KeyboardEvent) => {
      modHeldRef.current = { shift: e.shiftKey, alt: e.altKey };
      keysHeldRef.current.delete(e.key.toLowerCase());
    };
    const onBlur = () => { keysHeldRef.current.clear(); modHeldRef.current = { shift: false, alt: false }; };
    window.addEventListener("keydown", onKeyDown);
    window.addEventListener("keyup", onKeyUp);
    window.addEventListener("blur", onBlur);
    return () => { window.removeEventListener("keydown", onKeyDown); window.removeEventListener("keyup", onKeyUp); window.removeEventListener("blur", onBlur); };
  }, []);

  useEffect(() => {
    const dom = gl.domElement, rc = new THREE.Raycaster(), ndc = new THREE.Vector2(), curHit = new THREE.Vector3(), deltaVec = new THREE.Vector3(), fwd = new THREE.Vector3(), right = new THREE.Vector3(), up = new THREE.Vector3();
    const getCam = () => (cameraProjection === "orthographic" ? orthoRef.current : perspRef.current);
    const preventAux = (e: MouseEvent) => { if (e.button === 1) e.preventDefault(); };

    const touchMap = new Map<number, { x: number; y: number }>();
    let lastTouchMid: { x: number; y: number } | null = null;
    let lastTouchDist = 0;
    let touchTapDown: { id: number; x: number; y: number; ts: number } | null = null;
    let lastTouchTap: { x: number; y: number; ts: number } | null = null;

    const getTwoTouchMetrics = () => {
      const pts = Array.from(touchMap.values());
      const a = pts[0], b = pts[1];
      return {
        mid: { x: (a.x + b.x) * 0.5, y: (a.y + b.y) * 0.5 },
        dist: Math.max(1, Math.hypot(b.x - a.x, b.y - a.y)),
      };
    };

    const onPointerDown = (e: PointerEvent) => {
      const vState = useViewerStore.getState(), cam = getCam();
      if (!orbitEnabledRef.current || !cam || vState.activeTool === "lasso" || vState.activeTool === "limit_box") return;

      if (e.pointerType === "touch") {
        touchMap.set(e.pointerId, { x: e.clientX, y: e.clientY });
        if (touchMap.size >= 2) {
          dragRef.current = null;
          touchTapDown = null;
          const m = getTwoTouchMetrics();
          lastTouchMid = m.mid;
          lastTouchDist = m.dist;
          smoothFlyRef.current = null;
          pivotShowUntilRef.current = performance.now() + 250;
          return;
        }
        touchTapDown = { id: e.pointerId, x: e.clientX, y: e.clientY, ts: performance.now() };
      }

      if (e.button === 1) e.preventDefault();
      const isOrtho = cam instanceof THREE.OrthographicCamera;
      const mode: "orbit" | "look" | "pan" | null =
        e.pointerType === "touch" ? (vState.activeTool !== "orbit" ? null : isOrtho ? "pan" : vState.navMode === "walk" ? "look" : "orbit")
        : e.button === 0 ? (vState.activeTool !== "orbit" ? null : isOrtho && !e.shiftKey ? "pan" : !isOrtho && vState.navMode === "walk" ? "look" : "orbit")
        : e.button === 2 ? "pan"
        : e.button === 1 ? (e.shiftKey || vState.activeTool !== "orbit" ? "orbit" : "pan") : null;
      if (!mode) return;
      smoothFlyRef.current = null;

      let panPlane = new THREE.Plane();
      const grabPt = new THREE.Vector3();
      if (mode === "pan") {
        cam.getWorldDirection(fwd);
        const hitPt = pickCloudAtClientXY(e.clientX, e.clientY, cam, dom, 160);
        if (hitPt) grabPt.set(...hitPt);
        else {
          const rect = dom.getBoundingClientRect();
          ndc.set(((e.clientX - rect.left) / Math.max(1, rect.width)) * 2 - 1, -((e.clientY - rect.top) / Math.max(1, rect.height)) * 2 + 1);
          rc.setFromCamera(ndc, cam);
          if (!rc.ray.intersectPlane(new THREE.Plane().setFromNormalAndCoplanarPoint(fwd, pivotRef.current), grabPt)) {
            grabPt.copy(cam.position).addScaledVector(rc.ray.direction, Math.max(2.0, cam.position.distanceTo(pivotRef.current)));
          }
        }
        panPlane = new THREE.Plane().setFromNormalAndCoplanarPoint(fwd, grabPt);
      } else if (mode === "orbit") {
        cam.getWorldDirection(fwd);
        const toP = pivotRef.current.clone().sub(cam.position), dist = toP.length();
        if (toP.dot(fwd) <= 0.05 || dist < 0.08) {
          const hitPt = pickCloudAtClientXY(e.clientX, e.clientY, cam, dom, 160);
          if (hitPt) pivotRef.current.set(...hitPt);
          else pivotRef.current.copy(cam.position).addScaledVector(fwd, Math.max(2.0, dist));
        }
      }
      dragRef.current = { active: true, mode, button: e.button, downX: e.clientX, downY: e.clientY, lastX: e.clientX, lastY: e.clientY, moved: false, panPlane, grabPt };
    };

    const onPointerMove = (e: PointerEvent) => {
      const cam = getCam();
      if (e.pointerType === "touch" && touchMap.has(e.pointerId)) {
        touchMap.set(e.pointerId, { x: e.clientX, y: e.clientY });
        if (touchMap.size >= 2 && cam) {
          const { mid, dist } = getTwoTouchMetrics();
          if (lastTouchMid && lastTouchDist > 0) {
            const rect = dom.getBoundingClientRect();
            const dx = mid.x - lastTouchMid.x;
            const dy = mid.y - lastTouchMid.y;
            const scale = Math.max(0.5, Math.min(2.0, lastTouchDist / dist));
            notifyCameraInteraction(160);

            if (rect.height > 0 && (Math.abs(dx) > 0.1 || Math.abs(dy) > 0.1)) {
              cam.getWorldDirection(fwd);
              right.setFromMatrixColumn(cam.matrixWorld, 0).normalize();
              up.setFromMatrixColumn(cam.matrixWorld, 1).normalize();
              let panScale = 0.01;
              if (cam instanceof THREE.OrthographicCamera) {
                panScale = (cam.top - cam.bottom) / Math.max(1, cam.zoom * rect.height);
              } else {
                const pDist = Math.max(0.4, cam.position.distanceTo(pivotRef.current));
                panScale = (2 * pDist * Math.tan(THREE.MathUtils.degToRad(cam.fov * 0.5))) / rect.height;
              }
              deltaVec.copy(right).multiplyScalar(-dx * panScale).addScaledVector(up, dy * panScale);
              cam.position.add(deltaVec);
              pivotRef.current.add(deltaVec);
            }

            if (Math.abs(scale - 1.0) > 0.002) {
              if (cam instanceof THREE.OrthographicCamera) {
                cam.zoom = Math.max(0.5, Math.min(50000, cam.zoom / scale));
                cam.updateProjectionMatrix();
              } else {
                const pull = cam.position.clone().sub(pivotRef.current);
                const nextLen = Math.min(maxOrbitDist, Math.max(0.08, pull.length() * scale));
                cam.position.copy(pivotRef.current).add(pull.normalize().multiplyScalar(nextLen));
              }
            }
            cam.updateMatrixWorld();
            pivotShowUntilRef.current = performance.now() + 280;
            savedPosRef.current = [cam.position.x, cam.position.y, cam.position.z];
            setCurrentCameraPivot([pivotRef.current.x, pivotRef.current.y, pivotRef.current.z]);
          }
          lastTouchMid = mid;
          lastTouchDist = dist;
          return;
        }
      }

      const drag = dragRef.current;
      if (!drag?.active || !cam) return;
      if (!drag.moved) {
        if (Math.hypot(e.clientX - drag.downX, e.clientY - drag.downY) < 3) return;
        drag.moved = true;
        if (useCollabStore.getState().followingId) useCollabStore.getState().setFollowingId(null);
        if (drag.mode === "orbit" || drag.mode === "pan") pivotShowUntilRef.current = performance.now() + 200;
      }
      const dx = e.clientX - drag.lastX, dy = e.clientY - drag.lastY;
      drag.lastX = e.clientX; drag.lastY = e.clientY;
      if (dx === 0 && dy === 0) return;
      notifyCameraInteraction(160);

      if (drag.mode === "pan") {
        const rect = dom.getBoundingClientRect();
        if (rect.width <= 0 || rect.height <= 0) return;
        ndc.set(((e.clientX - rect.left) / rect.width) * 2 - 1, -((e.clientY - rect.top) / rect.height) * 2 + 1);
        rc.setFromCamera(ndc, cam);
        if (rc.ray.intersectPlane(drag.panPlane, curHit)) {
          deltaVec.subVectors(drag.grabPt, curHit);
          cam.position.add(deltaVec); pivotRef.current.add(deltaVec); cam.updateMatrixWorld();
          pivotShowUntilRef.current = performance.now() + 250;
          savedPosRef.current = [cam.position.x, cam.position.y, cam.position.z];
        }
      } else if (drag.mode === "orbit") {
        rotateCameraAroundPivot(cam, pivotRef.current, -dx * 0.0055, -dy * 0.0055);
        pivotShowUntilRef.current = performance.now() + 250;
        savedPosRef.current = [cam.position.x, cam.position.y, cam.position.z];
      } else {
        rotateCameraAroundPivot(cam, cam.position, -dx * 0.0038, -dy * 0.0038);
        cam.getWorldDirection(fwd);
        const keepDist = Math.max(1.0, cam.position.distanceTo(pivotRef.current));
        pivotRef.current.copy(cam.position).addScaledVector(fwd, keepDist);
        savedPosRef.current = [cam.position.x, cam.position.y, cam.position.z];
      }
    };

    const onPointerUp = (e: PointerEvent) => {
      if (e.pointerType === "touch") {
        touchMap.delete(e.pointerId);
        if (touchMap.size < 2) {
          lastTouchMid = null;
          lastTouchDist = 0;
        }
        if (touchTapDown && touchTapDown.id === e.pointerId) {
          const now = performance.now();
          const moved = Math.hypot(e.clientX - touchTapDown.x, e.clientY - touchTapDown.y);
          const held = now - touchTapDown.ts;
          touchTapDown = null;
          if (moved <= 14 && held <= 320 && useViewerStore.getState().activeTool === "orbit") {
            if (lastTouchTap && now - lastTouchTap.ts < 320 && Math.hypot(e.clientX - lastTouchTap.x, e.clientY - lastTouchTap.y) < 28) {
              lastTouchTap = null;
              dragRef.current = null;
              const cam = getCam();
              if (cam) {
                const hitPt = pickCloudAtClientXY(e.clientX, e.clientY, cam, dom, 160);
                if (hitPt) {
                  useViewerStore.getState().setOrbitPivot(hitPt, 1.0);
                } else {
                  const rect = dom.getBoundingClientRect();
                  if (rect.width > 0 && rect.height > 0) {
                    ndc.set(((e.clientX - rect.left) / rect.width) * 2 - 1, -((e.clientY - rect.top) / rect.height) * 2 + 1);
                    rc.setFromCamera(ndc, cam);
                    const planeZ = pivotRef.current.z;
                    if (rc.ray.intersectPlane(new THREE.Plane(new THREE.Vector3(0, 0, 1), -planeZ), curHit)) {
                      useViewerStore.getState().setOrbitPivot([curHit.x, curHit.y, planeZ], 1.0);
                    }
                  }
                }
              }
              return;
            }
            lastTouchTap = { x: e.clientX, y: e.clientY, ts: now };
          }
        }
      }

      const drag = dragRef.current;
      if (!drag?.active || e.button !== drag.button) return;
      const { moved: wasMoved, button: btn, mode: wasMode } = drag;
      dragRef.current = null;
      if ((wasMode === "orbit" || wasMode === "pan") && wasMoved) pivotShowUntilRef.current = performance.now() + 500;
      if (btn === 1 && !wasMoved) {
        const cam = getCam(), hitPt = cam ? pickCloudAtClientXY(e.clientX, e.clientY, cam, dom, 160) : null;
        if (cam && hitPt) {
          const nextPivot = new THREE.Vector3(...hitPt);
          pivotRef.current.copy(nextPivot);
          pivotShowUntilRef.current = performance.now() + 900;
          cam.getWorldDirection(fwd);
          const curDist = Math.max(0.15, cam.position.distanceTo(nextPivot));
          const endPos = cam instanceof THREE.OrthographicCamera
            ? nextPivot.clone().addScaledVector(fwd, -nextPivot.clone().sub(cam.position).dot(fwd))
            : nextPivot.clone().addScaledVector(fwd, -curDist);
          const endFwd = cam instanceof THREE.OrthographicCamera ? fwd : nextPivot.clone().sub(endPos).normalize();
          smoothFlyRef.current = {
            startPos: cam.position.clone(), endPos, startQuat: cam.quaternion.clone(),
            endQuat: buildLevelZUpQuaternion(endFwd, new THREE.Vector3().crossVectors(fwd, WORLD_UP)),
            endPivot: nextPivot, startTime: performance.now(), durationMs: 180,
          };
        }
      }
    };

    const onPointerCancel = (e: PointerEvent) => {
      if (e.pointerType === "touch") {
        touchMap.delete(e.pointerId);
        lastTouchMid = null;
        lastTouchDist = 0;
        touchTapDown = null;
      }
      dragRef.current = null;
    };

    dom.addEventListener("mousedown", preventAux); dom.addEventListener("auxclick", preventAux);
    dom.addEventListener("pointerdown", onPointerDown);
    window.addEventListener("pointermove", onPointerMove);
    window.addEventListener("pointerup", onPointerUp);
    window.addEventListener("pointercancel", onPointerCancel);
    return () => {
      dom.removeEventListener("mousedown", preventAux); dom.removeEventListener("auxclick", preventAux);
      dom.removeEventListener("pointerdown", onPointerDown);
      window.removeEventListener("pointermove", onPointerMove);
      window.removeEventListener("pointerup", onPointerUp);
      window.removeEventListener("pointercancel", onPointerCancel);
    };
  }, [gl, cameraProjection, orthoRef, perspRef, pivotRef, maxOrbitDist]);

  useEffect(() => {
    const dom = gl.domElement, rc = new THREE.Raycaster(), ndc = new THREE.Vector2(), fwd = new THREE.Vector3();
    const anchorVec = new THREE.Vector3(), toTarget = new THREE.Vector3(), pull = new THREE.Vector3(), beforePt = new THREE.Vector3(), afterPt = new THREE.Vector3();

    const onWheel = (e: WheelEvent) => {
      if (Math.abs(e.deltaY) < 0.01) return;
      e.preventDefault(); smoothFlyRef.current = null; notifyCameraInteraction(160);
      const cam = cameraProjection === "orthographic" ? orthoRef.current : perspRef.current;
      const rect = dom.getBoundingClientRect();
      if (!cam || rect.width <= 0 || rect.height <= 0) return;

      const notches = Math.sign(e.deltaY) * Math.min(3.5, Math.max(0.45, Math.abs(e.deltaY) / 100));
      ndc.set(((e.clientX - rect.left) / rect.width) * 2 - 1, -((e.clientY - rect.top) / rect.height) * 2 + 1);

      if (cam instanceof THREE.OrthographicCamera) {
        beforePt.set(ndc.x, ndc.y, 0).unproject(cam);
        cam.zoom = Math.max(0.5, Math.min(50000, cam.zoom * Math.pow(1.32, -notches)));
        cam.updateProjectionMatrix();
        pull.subVectors(beforePt, afterPt.set(ndc.x, ndc.y, 0).unproject(cam));
        cam.position.add(pull); pivotRef.current.add(pull); cam.updateMatrixWorld();
        savedPosRef.current = [cam.position.x, cam.position.y, cam.position.z];
        return;
      }

      const vState = useViewerStore.getState();
      if ((e.ctrlKey || e.metaKey) && cam instanceof THREE.PerspectiveCamera) {
        cam.fov = THREE.MathUtils.clamp(cam.fov * Math.pow(1.18, notches), 3, 60);
        cam.updateProjectionMatrix(); vState.setCameraFov(cam.fov); return;
      }

      cam.getWorldDirection(fwd);
      const now = performance.now(), wa = wheelAnchorRef.current;
      if (now - wa.ts > 220 || Math.hypot(e.clientX - wa.x, e.clientY - wa.y) > 14) {
        wheelAnchorRef.current = { point: pickCloudAtClientXY(e.clientX, e.clientY, cam, dom, 160), x: e.clientX, y: e.clientY, ts: now };
      }

      if (vState.navMode === "walk") {
        rc.setFromCamera(ndc, cam);
        let hitDist = Math.max(0.5, cam.position.distanceTo(pivotRef.current));
        if (wheelAnchorRef.current.point) {
          anchorVec.set(...wheelAnchorRef.current.point);
          const d = anchorVec.distanceTo(cam.position);
          if (anchorVec.sub(cam.position).dot(fwd) > 0.02) hitDist = d;
        }
        const step = Math.max(0.03, hitDist * 0.22) * -notches;
        cam.position.addScaledVector(rc.ray.direction, step); pivotRef.current.addScaledVector(rc.ray.direction, step);
      } else if (notches < 0) {
        let hasAnchor = false;
        if (wheelAnchorRef.current.point) {
          anchorVec.set(...wheelAnchorRef.current.point);
          if (toTarget.subVectors(anchorVec, cam.position).dot(fwd) > 0.015) hasAnchor = true;
        }
        if (!hasAnchor) {
          rc.setFromCamera(ndc, cam);
          anchorVec.copy(cam.position).addScaledVector(rc.ray.direction, Math.max(0.25, cam.position.distanceTo(pivotRef.current)));
        }
        const anchorDist = cam.position.distanceTo(anchorVec);
        if (anchorDist > 0.35) {
          const frac = 1.0 - Math.pow(0.66, -notches);
          cam.position.lerp(anchorVec, frac); pivotRef.current.lerp(anchorVec, frac * 0.42);
        } else {
          rc.setFromCamera(ndc, cam);
          cam.position.addScaledVector(rc.ray.direction, Math.max(0.015, anchorDist * 0.42) * -notches);
        }
        toTarget.subVectors(pivotRef.current, cam.position);
        if (toTarget.length() < 0.015 || toTarget.dot(fwd) <= 0.01) pivotRef.current.copy(cam.position).addScaledVector(fwd, 0.015);
      } else {
        pull.subVectors(cam.position, pivotRef.current);
        const nextLen = Math.min(maxOrbitDist, Math.max(0.08, pull.length()) * Math.pow(1.3, notches));
        cam.position.copy(pivotRef.current).add(pull.normalize().multiplyScalar(nextLen));
      }

      cam.updateMatrixWorld();
      savedPosRef.current = [cam.position.x, cam.position.y, cam.position.z];
      setCurrentCameraPivot([pivotRef.current.x, pivotRef.current.y, pivotRef.current.z]);
    };
    dom.addEventListener("wheel", onWheel, { passive: false });
    return () => dom.removeEventListener("wheel", onWheel);
  }, [gl, cameraProjection, orthoRef, perspRef, pivotRef, maxOrbitDist]);

  useEffect(() => {
    const cam = cameraProjection === "orthographic" ? orthoRef.current : perspRef.current;
    if (!cam) return;
    smoothFlyRef.current = null;
    cam.position.set(...savedPosRef.current);
    orientCameraToPivot(cam, pivotRef.current);
    const dist = Math.max(0.25, pivotRef.current.distanceTo(cam.position));
    if (cam instanceof THREE.OrthographicCamera) {
      cam.zoom = Math.max(1.5, Math.min(50000, size.height / Math.max(0.4, 2 * dist * Math.tan(THREE.MathUtils.degToRad(25)))));
    } else if (cam instanceof THREE.PerspectiveCamera) cam.zoom = 1;
    cam.updateProjectionMatrix();
    cam.updateMatrixWorld();
  }, [cameraProjection, orthoRef, perspRef, pivotRef, size.height]);

  useEffect(() => {
    if (cameraPreset.seq === 0) return;
    const cam = cameraProjection === "orthographic" ? orthoRef.current : perspRef.current;
    if (!cam) return;
    smoothFlyRef.current = null;
    const sIdx = useViewerStore.getState().spatialIndex;
    const bMin = sIdx?.boundsMin || [-40, -25, 0], bMax = sIdx?.boundsMax || [40, 25, 10];
    const cx = (bMin[0] + bMax[0]) * 0.5, cy = (bMin[1] + bMax[1]) * 0.5, cz = (bMin[2] + bMax[2]) * 0.5;
    const spanX = Math.max(12, bMax[0] - bMin[0]), spanY = Math.max(12, bMax[1] - bMin[1]), spanZ = Math.max(8, bMax[2] - bMin[2]);
    const dist = Math.max(60, Math.hypot(spanX, spanY, spanZ)) * 0.95;
    const nextPos: [number, number, number] =
      cameraPreset.preset === "top" ? [cx, cy - 0.01, cz + dist]
      : cameraPreset.preset === "front" ? [cx, cy - dist, cz + spanZ * 0.25]
      : cameraPreset.preset === "side" ? [cx + dist, cy, cz + spanZ * 0.25]
      : [cx + dist * 0.55, cy - dist * 0.65, cz + dist * 0.42];
    cam.position.set(...nextPos); pivotRef.current.set(cx, cy, cz); savedPosRef.current = nextPos;
    orientCameraToPivot(cam, pivotRef.current);
    if (cam instanceof THREE.OrthographicCamera) {
      const aspect = Math.max(0.4, size.width / Math.max(1, size.height));
      const visH = cameraPreset.preset === "top" || cameraPreset.preset === "iso"
        ? Math.max(spanY * 1.12, (spanX * 1.12) / aspect)
        : Math.max(spanZ * 1.6, ((cameraPreset.preset === "front" ? spanX : spanY) * 1.12) / aspect);
      cam.zoom = Math.max(0.8, Math.min(50000, size.height / Math.max(8, visH)));
      cam.updateProjectionMatrix();
    }
  }, [cameraPreset, cameraProjection, orthoRef, perspRef, pivotRef, size.height, size.width]);

  useEffect(() => {
    if (!cameraFocusTarget) return;
    const cam = cameraProjection === "orthographic" ? orthoRef.current : perspRef.current;
    if (!cam) return;
    smoothFlyRef.current = null;
    const [cx, cy, cz] = cameraFocusTarget.center, dist = Math.max(0.4, cameraFocusTarget.radius * 1.8);
    const offset = cam.position.clone().sub(pivotRef.current);
    if (offset.lengthSq() < 0.04) offset.set(dist * 0.7, -dist * 0.7, dist * 0.55); else offset.normalize().multiplyScalar(dist);
    const nextPos: [number, number, number] = [cx + offset.x, cy + offset.y, cz + Math.max(0.15, offset.z)];
    cam.position.set(...nextPos); pivotRef.current.set(cx, cy, cz); savedPosRef.current = nextPos;
    orientCameraToPivot(cam, pivotRef.current);
    if (cam instanceof THREE.OrthographicCamera) {
      cam.zoom = Math.max(4, Math.min(50000, size.height / Math.max(0.4, cameraFocusTarget.radius * 2.2)));
      cam.updateProjectionMatrix();
    }
  }, [cameraFocusTarget, cameraProjection, orthoRef, perspRef, pivotRef, size.height]);

  useEffect(() => {
    if (!cameraPivotTarget) return;
    const cam = cameraProjection === "orthographic" ? orthoRef.current : perspRef.current;
    if (!cam) return;
    const nextPivot = new THREE.Vector3(...cameraPivotTarget.point), ray = cam.position.clone().sub(pivotRef.current);
    const factor = cameraPivotTarget.zoomFactor ?? 1.0, nextDist = Math.max(0.01, Math.max(0.01, ray.length()) * factor);
    if (ray.lengthSq() < 1e-4) ray.set(0.6, -0.6, 0.5);
    const endPos = nextPivot.clone().add(ray.normalize().multiplyScalar(nextDist)), curFwd = new THREE.Vector3();
    cam.getWorldDirection(curFwd);
    pivotShowUntilRef.current = performance.now() + 1100; pivotRef.current.copy(nextPivot);
    smoothFlyRef.current = {
      startPos: cam.position.clone(), endPos, startQuat: cam.quaternion.clone(),
      endQuat: buildLevelZUpQuaternion(nextPivot.clone().sub(endPos).normalize(), new THREE.Vector3().crossVectors(curFwd, WORLD_UP)),
      endPivot: nextPivot, startZoom: cam instanceof THREE.OrthographicCamera ? cam.zoom : undefined,
      endZoom: cam instanceof THREE.OrthographicCamera && factor !== 1.0 ? Math.max(0.8, Math.min(50000, cam.zoom / factor)) : undefined,
      startTime: performance.now(), durationMs: 200,
    };
  }, [cameraPivotTarget, cameraProjection, orthoRef, perspRef, pivotRef]);

  useEffect(() => {
    const cam = perspRef.current;
    if (cam && Math.abs(cam.fov - cameraFov) > 0.05) { cam.fov = cameraFov; cam.updateProjectionMatrix(); }
  }, [cameraFov, perspRef]);

  return (
    <group ref={pivotGizmoRef} visible={false}>
      <mesh renderOrder={999}><octahedronGeometry args={[0.9, 0]} /><meshBasicMaterial color="#EB5E28" wireframe depthTest={false} /></mesh>
      <lineSegments geometry={crosshairGeom} renderOrder={999}><lineBasicMaterial color="#22d3ee" depthTest={false} /></lineSegments>
    </group>
  );
}

export default function ViewerCanvas() {
  const [orbitEnabled, setOrbitEnabled] = useState(true);
  const perspRef = useRef<THREE.PerspectiveCamera | null>(null);
  const orthoRef = useRef<THREE.OrthographicCamera | null>(null);
  const pivotRef = useRef<THREE.Vector3>(new THREE.Vector3(0, 0, 2));
  const { activeTool, cameraProjection, spatialIndex, limitBox } = useViewerStore(
    useShallow((s) => ({ activeTool: s.activeTool, cameraProjection: s.cameraProjection, spatialIndex: s.spatialIndex, limitBox: s.limitBox }))
  );

  const cloudDiag = spatialIndex ? Math.max(80, spatialIndex.diagonal) : 120;
  const lbDiag = limitBox?.enabled ? Math.max(2, Math.hypot(limitBox.max[0] - limitBox.min[0], limitBox.max[1] - limitBox.min[1], limitBox.max[2] - limitBox.min[2])) : 0;
  const farClip = limitBox?.enabled ? Math.max(250, lbDiag * 25) : Math.max(1500, cloudDiag * 6);
  const gridSize = Math.min(2000, Math.max(120, Math.ceil(cloudDiag / 40) * 40));

  return (
    <div className={`relative h-full w-full bg-[#0B0E13] ${activeTool === "orbit" ? "cursor-default" : "cursor-crosshair"}`} style={{ touchAction: "none" }} onContextMenu={(e) => e.preventDefault()}>
      <Canvas dpr={[1, 1.25]} gl={{ antialias: false, powerPreference: "high-performance" }}>
        <PerspectiveCamera ref={perspRef} makeDefault={cameraProjection === "perspective"} fov={50} near={0.001} far={farClip} position={[42, -46, 30]} up={[0, 0, 1]} />
        <OrthographicCamera ref={orthoRef} makeDefault={cameraProjection === "orthographic"} near={-farClip} far={farClip} position={[42, -46, 30]} zoom={12} up={[0, 0, 1]} />
        <color attach="background" args={["#000000"]} />
        <ambientLight intensity={0.45} />
        <hemisphereLight args={["#ffffff", "#334155", 0.65]} />
        <directionalLight position={[60, -50, 90]} intensity={0.95} />
        <directionalLight position={[-50, 60, 45]} intensity={0.4} />
        <gridHelper args={[gridSize, Math.min(80, Math.max(40, Math.round(gridSize / 5))), "#262626", "#121212"]} rotation={[Math.PI / 2, 0, 0]} position={[0, 0, -0.05]} />

        <SurveyCameraController orbitEnabled={orbitEnabled} perspRef={perspRef} orthoRef={orthoRef} pivotRef={pivotRef} maxOrbitDist={Math.max(300, cloudDiag * 3.5)} />
        <PointCloudMesh setOrbitEnabled={setOrbitEnabled} />
        <SurfaceMeshLayer />
        <GeometryOverlay setOrbitEnabled={setOrbitEnabled} />
        <PresenceLayer />
        <LimitBoxLayer />
        <ScanPlaneFX />

        <GizmoHelper
          alignment="bottom-left"
          margin={[72, 72]}
          onTarget={() => pivotRef.current}
          onUpdate={() => {
            const cam = cameraProjection === "orthographic" ? orthoRef.current : perspRef.current;
            if (cam) orientCameraToPivot(cam, pivotRef.current);
          }}
        >
          <GizmoViewport axisColors={["#ef4444", "#22c55e", "#d97706"]} labelColor="#e4e4e7" />
        </GizmoHelper>
      </Canvas>
    </div>
  );
}
