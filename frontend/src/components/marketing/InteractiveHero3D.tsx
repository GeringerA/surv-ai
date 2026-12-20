"use client";

import React, { Component, type ComponentRef, useCallback, useEffect, useMemo, useRef, useState } from "react";
import * as THREE from "three";
import { Canvas, useFrame, useThree } from "@react-three/fiber";
import { Line, OrbitControls } from "@react-three/drei";
import Link from "next/link";
import { ArrowUpRight, Pause, Play } from "lucide-react";

import { buildPointCloudShaderArgs } from "@/components/canvas/PointCloudShaders";
import { CLASS_DEFINITIONS, MAX_CLASSES } from "@/lib/classes";
import { DemoTileId, loadDemoBundle, LoadedDemoBundle } from "@/lib/demoLoader";
import { DEFAULT_SURVEY_UNIT, formatCoord, SURVEY_UNIT_ORDER, SurveyUnit, UNIT_META } from "@/lib/units";

if (typeof window !== "undefined") {
  THREE.Object3D.DEFAULT_UP.set(0, 0, 1);
}

type LayerToggleKey = "SURFACES" | "CURBS" | "PAINT" | "LIGHTS" | "UTILITIES";
type HeroColorMode = "rgb" | "relief";
type HeroViewMode = "3d" | "sheet";

const FEATURE_COLORS: Record<string, string> = {
  asphalt_surface: "#64748b",
  sidewalk_surface: "#d6cfc3",
  curb_gutter_surface: "#94a3b8",
  ada_ramp: "#f59e0b",
  turf_surface: "#65a30d",
  landscape_surface: "#a88d6d",
  contour_major: "#d97706",
  contour_minor: "#a88d6d",
  tree_canopy: "#22c55e",
  edge_of_pavement: "#f59e0b",
  curb_flowline: "#38bdf8",
  top_of_curb: "#10b981",
  back_of_curb: "#e879f9",
  paint_white_line: "#f8fafc",
  lane_marking: "#f8fafc",
  paint_yellow_line: "#facc15",
  road_centerline: "#facc15",
  crosswalk: "#f8fafc",
  stop_bar: "#fb7185",
  turn_arrow: "#a3e635",
  parking_line: "#cbd5e1",
  streetlight: "#fbbf24",
  lamppost: "#fbbf24",
  traffic_signal: "#fb923c",
  utility_pole: "#ec4899",
  traffic_sign: "#22d3ee",
  fire_hydrant: "#ef4444",
  bollard: "#fb923c",
  manhole: "#06b6d4",
  storm_inlet: "#38bdf8",
  overhead_wire: "#f43f5e",
  wire: "#f43f5e",
};

const SURFACE_SET = new Set([
  "asphalt_surface",
  "sidewalk_surface",
  "curb_gutter_surface",
  "ada_ramp",
  "turf_surface",
  "landscape_surface",
  "contour_major",
  "contour_minor",
]);
const FILLED_OPACITY: Record<string, number> = {
  asphalt_surface: 0.22,
  sidewalk_surface: 0.28,
  curb_gutter_surface: 0.26,
  turf_surface: 0.26,
  landscape_surface: 0.22,
  ada_ramp: 0.45,
  crosswalk: 0.78,
  stop_bar: 0.80,
  turn_arrow: 0.82,
  tree_canopy: 0.16,
};
const PAINT_SET = new Set([
  "paint_white_line",
  "paint_yellow_line",
  "lane_marking",
  "road_centerline",
  "crosswalk",
  "stop_bar",
  "turn_arrow",
  "parking_line",
]);
const CURB_SET = new Set(["edge_of_pavement", "curb_flowline", "top_of_curb", "back_of_curb"]);
const LIGHT_POLE_SET = new Set(["streetlight", "lamppost", "traffic_signal", "utility_pole"]);
const UTIL_SIGN_SET = new Set(["traffic_sign", "fire_hydrant", "bollard", "manhole", "storm_inlet", "overhead_wire", "wire", "tree_canopy"]);

function featureGroup(ftype: string): LayerToggleKey | null {
  if (SURFACE_SET.has(ftype)) return "SURFACES";
  if (CURB_SET.has(ftype)) return "CURBS";
  if (PAINT_SET.has(ftype)) return "PAINT";
  if (LIGHT_POLE_SET.has(ftype)) return "LIGHTS";
  if (UTIL_SIGN_SET.has(ftype)) return "UTILITIES";
  return null;
}

function FilledPolygon3D({
  verts,
  color,
  opacity,
  zOffset = 0,
  renderOrder = 4,
}: {
  verts: number[][];
  color: string;
  opacity: number;
  zOffset?: number;
  renderOrder?: number;
}) {
  const { geom, meanZ } = useMemo(() => {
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
    <mesh geometry={geom} position={[0, 0, meanZ + zOffset]} renderOrder={renderOrder}>
      <meshBasicMaterial color={color} transparent opacity={opacity} depthWrite={false} side={THREE.DoubleSide} />
    </mesh>
  );
}

class WebGLErrorBoundary extends Component<{ fallback: React.ReactNode; children: React.ReactNode }, { err: boolean }> {
  state = { err: false };
  static getDerivedStateFromError() { return { err: true }; }
  render() { return this.state.err ? this.props.fallback : this.props.children; }
}

function pickHeroPointAtClientXY(
  clientX: number,
  clientY: number,
  camera: THREE.Camera,
  dom: HTMLElement,
  positions: Float32Array,
  fallbackZ: number
): THREE.Vector3 | null {
  const rect = dom.getBoundingClientRect();
  if (rect.width <= 0 || rect.height <= 0) return null;
  const px = clientX - rect.left;
  const py = clientY - rect.top;
  camera.updateMatrixWorld();
  const vp = new THREE.Matrix4().multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse);
  const m = vp.elements;
  const n = Math.floor(positions.length / 3);

  const tightR2 = 14 * 14;
  const wideR2 = 36 * 36;
  let bestCloseIdx = -1;
  let bestCloseZ = Infinity;
  let bestWideIdx = -1;
  let bestWideD2 = Infinity;

  for (let i = 0; i < n; i++) {
    const o = i * 3;
    const x = positions[o];
    const y = positions[o + 1];
    const z = positions[o + 2];
    const w = m[3] * x + m[7] * y + m[11] * z + m[15];
    if (w <= 0) continue;
    const ndcX = (m[0] * x + m[4] * y + m[8] * z + m[12]) / w;
    const ndcY = (m[1] * x + m[5] * y + m[9] * z + m[13]) / w;
    const ndcZ = (m[2] * x + m[6] * y + m[10] * z + m[14]) / w;
    if (ndcZ < -1 || ndcZ > 1) continue;
    const sx = (ndcX * 0.5 + 0.5) * rect.width;
    const sy = (-ndcY * 0.5 + 0.5) * rect.height;
    const d2 = (sx - px) * (sx - px) + (sy - py) * (sy - py);
    if (d2 <= tightR2) {
      if (ndcZ < bestCloseZ) {
        bestCloseZ = ndcZ;
        bestCloseIdx = i;
      }
    } else if (d2 <= wideR2 && d2 < bestWideD2) {
      bestWideD2 = d2;
      bestWideIdx = i;
    }
  }

  const pickIdx = bestCloseIdx >= 0 ? bestCloseIdx : bestWideIdx;
  if (pickIdx >= 0) {
    const o = pickIdx * 3;
    return new THREE.Vector3(positions[o], positions[o + 1], positions[o + 2]);
  }

  const ndc = new THREE.Vector2((px / rect.width) * 2 - 1, -(py / rect.height) * 2 + 1);
  const rc = new THREE.Raycaster();
  rc.setFromCamera(ndc, camera);
  const hit = new THREE.Vector3();
  if (rc.ray.intersectPlane(new THREE.Plane(new THREE.Vector3(0, 0, 1), -fallbackZ), hit)) {
    hit.x = THREE.MathUtils.clamp(hit.x, -60, 60);
    hit.y = THREE.MathUtils.clamp(hit.y, -60, 60);
    return hit;
  }
  return null;
}

function HeroScene({
  bundle,
  colorMode,
  layers,
  autoOrbit,
  onPauseOrbit,
  onHoverCoords,
}: {
  bundle: LoadedDemoBundle;
  colorMode: HeroColorMode;
  layers: Record<LayerToggleKey, boolean>;
  autoOrbit: boolean;
  onPauseOrbit: () => void;
  onHoverCoords: (pt: [number, number, number] | null) => void;
}) {
  const { camera, gl } = useThree();
  const materialRef = useRef<THREE.ShaderMaterial | null>(null);
  const controlsRef = useRef<ComponentRef<typeof OrbitControls>>(null);
  const pivotGizmoRef = useRef<THREE.Group | null>(null);
  const isDraggingRef = useRef(false);
  const pivotShowUntilRef = useRef(0);
  const flyRef = useRef<{
    startTarget: THREE.Vector3;
    endTarget: THREE.Vector3;
    startCamPos: THREE.Vector3;
    endCamPos: THREE.Vector3;
    startTime: number;
    durationMs: number;
  } | null>(null);
  const shaderArgs = useMemo(() => buildPointCloudShaderArgs(), []);
  const crosshairGeom = useMemo(() => {
    const g = new THREE.BufferGeometry();
    g.setAttribute(
      "position",
      new THREE.Float32BufferAttribute([-1.5, 0, 0, 1.5, 0, 0, 0, -1.5, 0, 0, 1.5, 0, 0, 0, -1.5, 0, 0, 1.5], 3)
    );
    return g;
  }, []);
  useEffect(() => () => crosshairGeom.dispose(), [crosshairGeom]);

  const geometry = useMemo(() => {
    const geom = new THREE.BufferGeometry();
    const n = bundle.cloud.pointCount;
    geom.setAttribute("position", new THREE.BufferAttribute(bundle.cloud.positions, 3));
    geom.setAttribute("aRgb", new THREE.BufferAttribute(bundle.cloud.rgb, 3, true));
    geom.setAttribute("aIntensity", new THREE.BufferAttribute(bundle.cloud.intensity, 1));
    const clsFloat = new Float32Array(n);
    for (let i = 0; i < n; i++) clsFloat[i] = bundle.cloud.classification[i];
    geom.setAttribute("aClass", new THREE.BufferAttribute(clsFloat, 1));
    geom.setAttribute("aConfidence", new THREE.BufferAttribute(bundle.cloud.confidence, 1));
    geom.setAttribute("aDisagree", new THREE.BufferAttribute(new Float32Array(n), 1));
    geom.setAttribute("aCluster", new THREE.BufferAttribute(new Float32Array(n), 1));
    geom.setAttribute("aMagic", new THREE.BufferAttribute(new Float32Array(n), 1));
    geom.computeBoundingSphere();
    return geom;
  }, [bundle]);

  useEffect(() => () => geometry.dispose(), [geometry]);

  useEffect(() => {
    const mat = materialRef.current;
    if (!mat) return;
    mat.uniforms.uColorMode.value = colorMode === "rgb" ? 0 : 7;
    mat.uniforms.uMinZ.value = bundle.cloud.minZ;
    mat.uniforms.uMaxZ.value = bundle.cloud.maxZ;
    mat.uniforms.uPointSize.value = bundle.tileId === "co_intersection" ? 4.2 : 3.6;
    mat.uniforms.uCrispMode.value = 0;
    mat.uniforms.uHyperZoom.value = 1;
    mat.uniforms.uCloudDim.value = 1.0;
    mat.uniforms.uLabelOverlay.value = 0.0;
    const visArr = mat.uniforms.uClassVisible.value as number[];
    const palArr = mat.uniforms.uClassPalette.value as THREE.Vector3[];
    for (let i = 0; i < MAX_CLASSES; i++) {
      visArr[i] = 1.0;
      const c = CLASS_DEFINITIONS.find((x) => x.id === i);
      if (c && palArr[i]) palArr[i].set(...c.rgbFloat);
    }
  }, [colorMode, bundle]);

  const visibleGeoms = useMemo(
    () =>
      bundle.geometries.filter((g) => {
        const grp = featureGroup(String(g.geometry?.feature_type || ""));
        return grp !== null && layers[grp] && (g.geometry?.vertices?.length ?? 0) >= 2;
      }),
    [bundle, layers]
  );

  useEffect(() => {
    const dom = gl.domElement;
    const setPivotFromClient = (clientX: number, clientY: number) => {
      onPauseOrbit();
      const controls = controlsRef.current;
      if (!controls) return;
      const hit = pickHeroPointAtClientXY(
        clientX,
        clientY,
        camera,
        dom,
        bundle.cloud.positions,
        controls.target.z
      );
      if (!hit) return;
      const delta = hit.clone().sub(controls.target);
      flyRef.current = {
        startTarget: controls.target.clone(),
        endTarget: hit,
        startCamPos: camera.position.clone(),
        endCamPos: camera.position.clone().add(delta),
        startTime: performance.now(),
        durationMs: 220,
      };
      pivotShowUntilRef.current = performance.now() + 1100;
    };

    const onDblClick = (e: MouseEvent) => {
      setPivotFromClient(e.clientX, e.clientY);
    };

    let touchDown: { id: number; x: number; y: number; ts: number } | null = null;
    let lastTap: { x: number; y: number; ts: number } | null = null;

    const onPointerDown = (e: PointerEvent) => {
      if (e.pointerType !== "touch") return;
      if (!e.isPrimary) {
        touchDown = null;
        return;
      }
      touchDown = { id: e.pointerId, x: e.clientX, y: e.clientY, ts: performance.now() };
    };

    const onPointerUp = (e: PointerEvent) => {
      if (e.pointerType !== "touch" || !touchDown || touchDown.id !== e.pointerId) return;
      const now = performance.now();
      const moved = Math.hypot(e.clientX - touchDown.x, e.clientY - touchDown.y);
      const held = now - touchDown.ts;
      touchDown = null;
      if (moved > 14 || held > 320) return;

      if (lastTap && now - lastTap.ts < 320 && Math.hypot(e.clientX - lastTap.x, e.clientY - lastTap.y) < 28) {
        lastTap = null;
        setPivotFromClient(e.clientX, e.clientY);
      } else {
        lastTap = { x: e.clientX, y: e.clientY, ts: now };
      }
    };

    dom.addEventListener("dblclick", onDblClick);
    dom.addEventListener("pointerdown", onPointerDown);
    dom.addEventListener("pointerup", onPointerUp);
    return () => {
      dom.removeEventListener("dblclick", onDblClick);
      dom.removeEventListener("pointerdown", onPointerDown);
      dom.removeEventListener("pointerup", onPointerUp);
    };
  }, [gl, camera, bundle, onPauseOrbit]);

  useFrame(() => {
    const now = performance.now();
    const controls = controlsRef.current;
    const fly = flyRef.current;
    if (fly && controls) {
      const t = Math.min(1, (now - fly.startTime) / Math.max(1, fly.durationMs));
      const ease = 1 - Math.pow(1 - t, 3);
      controls.target.lerpVectors(fly.startTarget, fly.endTarget, ease);
      camera.position.lerpVectors(fly.startCamPos, fly.endCamPos, ease);
      controls.update();
      if (t >= 1) flyRef.current = null;
    }
    const gizmo = pivotGizmoRef.current;
    if (gizmo) {
      const show = isDraggingRef.current || pivotShowUntilRef.current > now;
      gizmo.visible = show;
      if (show && controls) {
        gizmo.position.copy(controls.target);
        gizmo.scale.setScalar(Math.max(0.05, camera.position.distanceTo(controls.target) * 0.018));
      }
    }
  });

  const maxDist = bundle.tileId === "co_intersection" ? 56 : 32;

  return (
    <>
      <color attach="background" args={["#0B0E13"]} />
      <points
        geometry={geometry}
        frustumCulled={false}
        onPointerMove={(e) => {
          onHoverCoords([e.point.x, e.point.y, e.point.z]);
        }}
        onPointerOut={() => onHoverCoords(null)}
      >
        <shaderMaterial ref={materialRef} args={[shaderArgs]} transparent={false} depthWrite />
      </points>

      {visibleGeoms.map((g) => {
        const ftype = String(g.geometry?.feature_type || "");
        const verts = g.geometry.vertices!;
        const isPoly = g.annotation_type === "polygon";
        const color = FEATURE_COLORS[ftype] || "#10b981";
        const isContour = ftype === "contour_major" || ftype === "contour_minor";
        const isSurfaceFill = ftype in FILLED_OPACITY;
        const fillOpacity = FILLED_OPACITY[ftype] ?? 0;
        const isMarkingFill = ftype === "crosswalk" || ftype === "stop_bar" || ftype === "turn_arrow";
        const liftZ = PAINT_SET.has(ftype) || ftype === "manhole" ? 0.045 : isSurfaceFill ? 0.015 : 0.0;
        const pts: [number, number, number][] = (isPoly ? [...verts, verts[0]] : verts).map((v) => [
          v[0],
          v[1],
          v[2] + liftZ,
        ]);
        const isVertical = LIGHT_POLE_SET.has(ftype) || ftype === "traffic_sign" || ftype === "fire_hydrant" || ftype === "bollard";
        const basePt = pts[0];
        const tipPt = pts[pts.length - 1];
        const isLuminaire = ftype === "streetlight" || ftype === "lamppost" || ftype === "traffic_signal";

        return (
          <group key={g.id}>
            {isPoly && isSurfaceFill && (
              <FilledPolygon3D
                verts={verts}
                color={color}
                opacity={fillOpacity}
                zOffset={isMarkingFill ? 0.04 : 0.01}
                renderOrder={isMarkingFill ? 7 : 3}
              />
            )}
            <Line
              points={pts}
              color={color}
              lineWidth={isVertical ? 3.0 : isContour ? 1.15 : SURFACE_SET.has(ftype) ? 1.0 : PAINT_SET.has(ftype) ? 2.1 : 2.6}
              dashed={ftype === "contour_minor"}
              dashSize={0.5}
              gapSize={0.3}
              depthTest={SURFACE_SET.has(ftype) && !isMarkingFill}
              renderOrder={isContour ? 5 : isMarkingFill ? 8 : SURFACE_SET.has(ftype) ? 4 : 10}
            />
            {isVertical && basePt && (
              <mesh position={[basePt[0], basePt[1], basePt[2] + 0.03]} renderOrder={11}>
                <ringGeometry args={[0.24, 0.42, 20]} />
                <meshBasicMaterial color={color} side={THREE.DoubleSide} depthTest={false} />
              </mesh>
            )}
            {isLuminaire && tipPt && (
              <mesh position={tipPt} renderOrder={12}>
                <sphereGeometry args={[ftype === "traffic_signal" ? 0.30 : 0.24, 14, 14]} />
                <meshBasicMaterial color={color} depthTest={false} />
              </mesh>
            )}
            {ftype === "traffic_sign" && tipPt && (
              <mesh position={tipPt} rotation={[0, Number((g.attributes as Record<string, unknown>)?.panel_yaw || 0), 0]} renderOrder={12}>
                <boxGeometry args={[0.55, 0.08, 0.55]} />
                <meshBasicMaterial color="#22d3ee" depthTest={false} />
              </mesh>
            )}
            {ftype === "fire_hydrant" && tipPt && (
              <mesh position={tipPt} renderOrder={12}>
                <sphereGeometry args={[0.18, 12, 12]} />
                <meshBasicMaterial color="#ef4444" depthTest={false} />
              </mesh>
            )}
          </group>
        );
      })}

      <group ref={pivotGizmoRef} visible={false}>
        <mesh renderOrder={999}>
          <octahedronGeometry args={[0.9, 0]} />
          <meshBasicMaterial color="#EB5E28" wireframe depthTest={false} />
        </mesh>
        <lineSegments geometry={crosshairGeom} renderOrder={999}>
          <lineBasicMaterial color="#22d3ee" depthTest={false} />
        </lineSegments>
      </group>

      <OrbitControls
        ref={controlsRef}
        makeDefault
        target={[0.0, 0.0, 0.8]}
        autoRotate={autoOrbit}
        autoRotateSpeed={0.42}
        enableDamping
        dampingFactor={0.07}
        enablePan
        enableRotate
        enableZoom
        screenSpacePanning
        mouseButtons={{ LEFT: THREE.MOUSE.ROTATE, MIDDLE: THREE.MOUSE.DOLLY, RIGHT: THREE.MOUSE.PAN }}
        touches={{ ONE: THREE.TOUCH.ROTATE, TWO: THREE.TOUCH.DOLLY_PAN }}
        minDistance={3.0}
        maxDistance={maxDist}
        onStart={() => {
          isDraggingRef.current = true;
          flyRef.current = null;
          onPauseOrbit();
        }}
        onEnd={() => {
          isDraggingRef.current = false;
          pivotShowUntilRef.current = performance.now() + 500;
        }}
      />
    </>
  );
}

export function InteractiveHero3D() {
  const [tileId, setTileId] = useState<DemoTileId>("co_intersection");
  const [viewMode, setViewMode] = useState<HeroViewMode>("3d");
  const [unit, setUnit] = useState<SurveyUnit>(DEFAULT_SURVEY_UNIT);
  const [bundle, setBundle] = useState<LoadedDemoBundle | null>(null);
  const [colorMode, setColorMode] = useState<HeroColorMode>("rgb");
  const [autoOrbit, setAutoOrbit] = useState(true);
  const [hoverPt, setHoverPt] = useState<[number, number, number] | null>(null);
  const [webglSupported, setWebglSupported] = useState(true);
  const [layers, setLayers] = useState<Record<LayerToggleKey, boolean>>({
    SURFACES: true,
    CURBS: true,
    PAINT: true,
    LIGHTS: true,
    UTILITIES: true,
  });

  useEffect(() => {
    try {
      const c = document.createElement("canvas");
      setWebglSupported(Boolean(c.getContext("webgl2") || c.getContext("webgl")));
    } catch {
      setWebglSupported(false);
    }
  }, []);

  useEffect(() => {
    let alive = true;
    loadDemoBundle(tileId)
      .then((res) => { if (alive) setBundle(res); })
      .catch(() => {});
    return () => { alive = false; };
  }, [tileId]);

  const uShort = UNIT_META[unit].short;
  const handlePauseOrbit = useCallback(() => setAutoOrbit(false), []);
  const toggleLayer = (k: LayerToggleKey) => setLayers((prev) => ({ ...prev, [k]: !prev[k] }));
  const camPos: [number, number, number] =
    tileId === "co_intersection" ? [15.0, -21.0, 14.5] : [7.6, -9.2, 5.8];

  const fallbackView = (
    <div className="flex h-full w-full items-center justify-center bg-[#0B0E13] px-6 text-center font-mono text-xs text-zinc-400">
      This browser can&apos;t show the 3D preview (it needs WebGL2). Try a current version of Chrome or Safari, or download the sample DXF.
    </div>
  );

  return (
    <div className="relative flex h-[470px] w-full flex-col overflow-hidden rounded-2xl border-[1.5px] border-[#141210] bg-white shadow-[0_24px_64px_rgba(20,18,16,0.10)] sm:h-[540px] lg:h-[600px]">
      {/* Architectural Light Header Bar */}
      <div className="z-20 flex flex-wrap items-center justify-between gap-2 border-b border-[#DCD6CC] bg-[#FAF8F4] px-3 py-2 sm:px-4 sm:py-2.5">
        <div className="flex min-w-0 max-w-full items-center gap-2 font-mono text-[11px]">
          <span className="inline-flex h-2 w-2 shrink-0 rounded-full bg-[#EB5E28]" />
          <div className="no-scrollbar flex overflow-x-auto rounded-lg border border-[#DCD6CC] bg-[#F3EFE7] p-0.5">
            {([
              ["co_intersection", "Signalized Intersection"],
              ["x_nw_02", "Urban Median"],
              ["v_w_03", "Arterial Corridor"],
            ] as const).map(([tid, label]) => (
              <button
                key={tid}
                type="button"
                onClick={() => {
                  setTileId(tid);
                  if (tid !== "co_intersection") setViewMode("3d");
                }}
                className={`shrink-0 rounded-md px-2.5 py-1 text-[10px] font-semibold transition-colors ${
                  tileId === tid ? "bg-[#141210] text-[#FAF8F4]" : "text-[#6D665E] hover:text-[#141210]"
                }`}
              >
                {label}
              </button>
            ))}
          </div>
        </div>

        <div className="no-scrollbar flex max-w-full items-center gap-1.5 overflow-x-auto font-mono text-[10px]">
          {tileId === "co_intersection" && (
            <div className="flex shrink-0 rounded-lg border border-[#DCD6CC] bg-[#F3EFE7] p-0.5">
              {([
                ["3d", "3D View"],
                ["sheet", "2D Topo Sheet"],
              ] as const).map(([vm, vlbl]) => (
                <button
                  key={vm}
                  type="button"
                  onClick={() => setViewMode(vm)}
                  className={`rounded-md px-2 py-1 font-semibold transition-colors ${
                    viewMode === vm ? "bg-[#141210] text-[#FAF8F4]" : "text-[#6D665E] hover:text-[#141210]"
                  }`}
                >
                  {vlbl}
                </button>
              ))}
            </div>
          )}

          <div className="flex shrink-0 rounded-lg border border-[#DCD6CC] bg-[#F3EFE7] p-0.5" title="Display units: ft -> US ft -> m">
            {SURVEY_UNIT_ORDER.map((u) => (
              <button
                key={u}
                type="button"
                onClick={() => setUnit(u)}
                title={UNIT_META[u].tooltip}
                className={`rounded-md px-2 py-1 font-semibold transition-colors ${
                  unit === u ? "bg-[#EB5E28] text-white" : "text-[#6D665E] hover:text-[#141210]"
                }`}
              >
                {UNIT_META[u].short}
              </button>
            ))}
          </div>

          <div className="flex shrink-0 rounded-lg border border-[#DCD6CC] bg-[#F3EFE7] p-0.5">
            {([
              ["rgb", "Color"],
              ["relief", "Relief"],
            ] as const).map(([m, lbl]) => (
              <button
                key={m}
                type="button"
                onClick={() => setColorMode(m)}
                className={`rounded-md px-2 py-1 font-semibold transition-colors ${
                  colorMode === m
                    ? "border border-[#EB5E28]/35 bg-[#FDEAE2] text-[#EB5E28]"
                    : "text-[#6D665E] hover:text-[#141210]"
                }`}
              >
                {lbl}
              </button>
            ))}
          </div>

          <button
            type="button"
            onClick={() => setAutoOrbit((v) => !v)}
            className="flex shrink-0 items-center gap-1 rounded-lg border border-[#DCD6CC] bg-white px-2.5 py-1 font-semibold text-[#141210] hover:border-[#141210]"
          >
            {autoOrbit ? <Pause className="h-3 w-3 text-[#EB5E28]" /> : <Play className="h-3 w-3 text-emerald-600" />}
            <span>Orbit</span>
          </button>

          <Link
            href={`/studio?demo=${tileId}&signup=1`}
            className="flex shrink-0 items-center gap-1 rounded-lg bg-[#EB5E28] px-3 py-1 font-semibold text-white transition-colors hover:bg-[#141210]"
          >
            Open in your workspace <ArrowUpRight className="h-3 w-3" />
          </Link>
        </div>
      </div>

      {/* Dense Solid 3D Canvas OR 2D Shaded Topo Survey Sheet */}
      {viewMode === "sheet" && tileId === "co_intersection" ? (
        <div className="relative flex flex-1 items-center justify-center overflow-hidden bg-[#FAF8F4] p-2 sm:p-4">
          {/* eslint-disable-next-line @next/next/no-img-element */}
          <img
            src="/demo/co_intersection_topo_sheet.jpg"
            alt="Existing conditions topographic and planimetric survey sheet for the Colorado Springs signalized intersection"
            className="h-full w-full rounded-lg border border-[#DCD6CC] object-contain"
          />
          <a
            href="/demo/co_intersection_topo_sheet.jpg"
            target="_blank"
            rel="noopener noreferrer"
            className="absolute right-4 bottom-4 flex items-center gap-1 rounded-lg border border-[#141210] bg-[#FAF8F4]/95 px-3 py-1.5 font-mono text-[10px] font-semibold text-[#141210] shadow-sm transition-colors hover:bg-[#EB5E28] hover:border-[#EB5E28] hover:text-white"
          >
            Open Full Sheet <ArrowUpRight className="h-3 w-3" />
          </a>
        </div>
      ) : (
      <div className="relative flex-1 bg-[#0B0E13]" style={{ touchAction: "none" }} onContextMenu={(e) => e.preventDefault()}>
        {!webglSupported ? (
          fallbackView
        ) : !bundle ? (
          <div className="flex h-full items-center justify-center font-mono text-xs text-zinc-400">
            Streaming 220,000-point 3D scan...
          </div>
        ) : (
          <WebGLErrorBoundary fallback={fallbackView}>
            <Canvas
              key={tileId}
              dpr={[1, 2]}
              camera={{ position: camPos, fov: 38, near: 0.1, far: 300, up: [0, 0, 1] }}
              gl={{ antialias: true, powerPreference: "high-performance" }}
            >
              <HeroScene
                bundle={bundle}
                colorMode={colorMode}
                layers={layers}
                autoOrbit={autoOrbit}
                onPauseOrbit={handlePauseOrbit}
                onHoverCoords={setHoverPt}
              />
            </Canvas>
          </WebGLErrorBoundary>
        )}

        {/* Top-left coordinate & navigation readout */}
        <div className="pointer-events-none absolute top-3 left-3 max-w-[calc(100%-1.5rem)] rounded-lg border border-white/15 bg-[#0B0E13]/85 px-3 py-1.5 font-mono text-[10px] backdrop-blur-md">
          <div className="hidden text-zinc-300 sm:block">
            L-Drag: Orbit · Dbl-Click: Set Pivot · R-Drag: Pan · Scroll: Zoom · {uShort}
          </div>
          <div className="text-zinc-300 sm:hidden">
            Drag to orbit · Double-tap to pivot · Pinch to zoom
          </div>
          <div className="mt-0.5 truncate text-zinc-100 tabular-nums">
            {hoverPt
              ? `X ${formatCoord(hoverPt[0], unit, 2)}  Y ${formatCoord(hoverPt[1], unit, 2)}  Z ${formatCoord(hoverPt[2], unit, 2)} ${uShort}`
              : `${bundle ? bundle.pointCloud.point_count.toLocaleString() : "220,000"} points · sample scan`}
          </div>
        </div>
      </div>
      )}

      {/* Bottom CAD Layer Bar */}
      <div className="z-20 flex items-center justify-between gap-2 border-t border-[#DCD6CC] bg-[#FAF8F4] px-3 py-2 font-mono text-[10px] sm:px-4">
        <div className="flex flex-wrap items-center gap-1.5">
          <span className="mr-1 shrink-0 font-semibold text-[#6D665E]">Layers</span>
          {([
            ["SURFACES", "Surfaces & contours", "#d97706"],
            ["CURBS", "Curbs", "#10b981"],
            ["PAINT", "Striping & crosswalks", "#eab308"],
            ["LIGHTS", "Lights & poles", "#EB5E28"],
            ["UTILITIES", "Signs & utilities", "#0284c7"],
          ] as const).map(([key, label, hex]) => (
            <button
              key={key}
              type="button"
              onClick={() => toggleLayer(key)}
              className={`flex shrink-0 items-center gap-1.5 rounded-md border px-2 py-0.5 font-medium transition-all ${
                layers[key]
                  ? "border-[#141210]/25 bg-white text-[#141210]"
                  : "border-[#DCD6CC] bg-transparent text-[#9B9182]"
              }`}
            >
              <span className="h-2 w-2 rounded-full" style={{ backgroundColor: layers[key] ? hex : "#C8C0B4" }} />
              {label}
            </button>
          ))}
        </div>
        <span className="hidden shrink-0 text-[10px] font-medium text-[#6D665E] md:inline">
          Automated 3D Extraction · Civil 3D / DXF Ready
        </span>
      </div>
    </div>
  );
}
