"use client";

import React, { Component, useEffect, useMemo, useRef, useState } from "react";
import * as THREE from "three";
import { Canvas } from "@react-three/fiber";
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

type LayerToggleKey = "CURBS" | "PAINT" | "LIGHTS" | "UTILITIES";
type HeroColorMode = "rgb" | "relief";

const FEATURE_COLORS: Record<string, string> = {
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
const UTIL_SIGN_SET = new Set(["traffic_sign", "fire_hydrant", "bollard", "manhole", "storm_inlet", "overhead_wire", "wire"]);

function featureGroup(ftype: string): LayerToggleKey | null {
  if (CURB_SET.has(ftype)) return "CURBS";
  if (PAINT_SET.has(ftype)) return "PAINT";
  if (LIGHT_POLE_SET.has(ftype)) return "LIGHTS";
  if (UTIL_SIGN_SET.has(ftype)) return "UTILITIES";
  return null;
}

class WebGLErrorBoundary extends Component<{ fallback: React.ReactNode; children: React.ReactNode }, { err: boolean }> {
  state = { err: false };
  static getDerivedStateFromError() { return { err: true }; }
  render() { return this.state.err ? this.props.fallback : this.props.children; }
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
  const materialRef = useRef<THREE.ShaderMaterial | null>(null);
  const shaderArgs = useMemo(() => buildPointCloudShaderArgs(), []);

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

  const maxDist = bundle.tileId === "co_intersection" ? 56 : 32;

  return (
    <>
      <color attach="background" args={["#090d14"]} />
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
        const liftZ = PAINT_SET.has(ftype) || ftype === "manhole" ? 0.025 : 0.0;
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
            <Line
              points={pts}
              color={color}
              lineWidth={isVertical ? 3.0 : PAINT_SET.has(ftype) ? 2.4 : 2.75}
              depthTest={false}
              renderOrder={10}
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

      <OrbitControls
        makeDefault
        target={[0.0, 0.0, 0.8]}
        autoRotate={autoOrbit}
        autoRotateSpeed={0.42}
        enableDamping
        dampingFactor={0.07}
        minDistance={3.0}
        maxDistance={maxDist}
        onStart={onPauseOrbit}
      />
    </>
  );
}

export function InteractiveHero3D() {
  const [tileId, setTileId] = useState<DemoTileId>("co_intersection");
  const [unit, setUnit] = useState<SurveyUnit>(DEFAULT_SURVEY_UNIT);
  const [bundle, setBundle] = useState<LoadedDemoBundle | null>(null);
  const [colorMode, setColorMode] = useState<HeroColorMode>("rgb");
  const [autoOrbit, setAutoOrbit] = useState(true);
  const [hoverPt, setHoverPt] = useState<[number, number, number] | null>(null);
  const [webglSupported, setWebglSupported] = useState(true);
  const [layers, setLayers] = useState<Record<LayerToggleKey, boolean>>({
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
  const toggleLayer = (k: LayerToggleKey) => setLayers((prev) => ({ ...prev, [k]: !prev[k] }));
  const camPos: [number, number, number] =
    tileId === "co_intersection" ? [15.0, -21.0, 14.5] : [7.6, -9.2, 5.8];

  const fallbackView = (
    <div className="flex h-full w-full items-center justify-center bg-[#090d14] font-mono text-xs text-zinc-400">
      WebGL2 viewport unavailable — open Interactive 3D Studio to inspect locally.
    </div>
  );

  return (
    <div className="relative flex h-[500px] w-full flex-col overflow-hidden rounded-2xl border border-white/[0.1] bg-[#090d14] shadow-[0_28px_90px_rgba(0,0,0,0.72)] lg:h-[580px]">
      {/* Minimal Mach9-style Header Bar */}
      <div className="z-20 flex flex-wrap items-center justify-between gap-2 border-b border-white/[0.07] bg-[#0b1018]/90 px-4 py-2.5 backdrop-blur-md">
        <div className="flex items-center gap-2 font-mono text-[11px]">
          <span className="inline-flex h-2 w-2 rounded-full bg-emerald-400 shadow-[0_0_8px_#34d399]" />
          <div className="flex rounded-md border border-white/10 bg-black/50 p-0.5">
            {([
              ["co_intersection", "Signalized Intersection"],
              ["x_nw_02", "Urban Median"],
              ["v_w_03", "Arterial Corridor"],
            ] as const).map(([tid, label]) => (
              <button
                key={tid}
                type="button"
                onClick={() => setTileId(tid)}
                className={`rounded px-2.5 py-1 text-[10px] font-semibold transition-colors ${
                  tileId === tid ? "bg-emerald-400 text-black" : "text-zinc-400 hover:text-white"
                }`}
              >
                {label}
              </button>
            ))}
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-1.5 font-mono text-[10px]">
          <div className="flex rounded-md border border-white/10 bg-black/50 p-0.5" title="Display units: ft -> sft -> m">
            {SURVEY_UNIT_ORDER.map((u) => (
              <button
                key={u}
                type="button"
                onClick={() => setUnit(u)}
                title={UNIT_META[u].tooltip}
                className={`rounded px-2 py-1 font-semibold transition-colors ${
                  unit === u ? "bg-amber-400 text-black" : "text-zinc-400 hover:text-white"
                }`}
              >
                {UNIT_META[u].short}
              </button>
            ))}
          </div>

          <div className="flex rounded-md border border-white/10 bg-black/50 p-0.5">
            {([
              ["rgb", "True Color"],
              ["relief", "Relief"],
            ] as const).map(([m, lbl]) => (
              <button
                key={m}
                type="button"
                onClick={() => setColorMode(m)}
                className={`rounded px-2 py-1 font-semibold transition-colors ${
                  colorMode === m ? "bg-cyan-500/25 text-cyan-300" : "text-zinc-400 hover:text-white"
                }`}
              >
                {lbl}
              </button>
            ))}
          </div>

          <button
            type="button"
            onClick={() => setAutoOrbit((v) => !v)}
            className="flex items-center gap-1 rounded-md border border-white/10 bg-black/50 px-2.5 py-1 text-zinc-300 hover:border-white/25"
          >
            {autoOrbit ? <Pause className="h-3 w-3 text-amber-400" /> : <Play className="h-3 w-3 text-emerald-400" />}
            <span>Orbit</span>
          </button>

          <Link
            href={`/studio?demo=${tileId}`}
            className="flex items-center gap-1 rounded-md bg-white px-3 py-1 font-semibold text-black transition-colors hover:bg-emerald-300"
          >
            Open Studio <ArrowUpRight className="h-3 w-3" />
          </Link>
        </div>
      </div>

      {/* Dense Solid 3D Canvas */}
      <div className="relative flex-1">
        {!webglSupported ? (
          fallbackView
        ) : !bundle ? (
          <div className="flex h-full items-center justify-center font-mono text-xs text-zinc-400">
            Streaming 220,000-point 3D corridor...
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
                onPauseOrbit={() => setAutoOrbit(false)}
                onHoverCoords={setHoverPt}
              />
            </Canvas>
          </WebGLErrorBoundary>
        )}

        {/* Top-left coordinate & surface readout */}
        <div className="pointer-events-none absolute top-3 left-3 rounded-lg border border-white/10 bg-[#090d14]/80 px-3 py-1.5 font-mono text-[10px] backdrop-blur-md">
          <div className="text-zinc-400">Drag to Orbit · Scroll to Zoom · {uShort}</div>
          <div className="mt-0.5 text-zinc-100 tabular-nums">
            {hoverPt
              ? `X ${formatCoord(hoverPt[0], unit, 2)}  Y ${formatCoord(hoverPt[1], unit, 2)}  Z ${formatCoord(hoverPt[2], unit, 2)} ${uShort}`
              : `${bundle ? bundle.pointCloud.point_count.toLocaleString() : "220,000"} pts · Full-Height Solid Cloud`}
          </div>
        </div>
      </div>

      {/* Clean Bottom CAD Layer Bar */}
      <div className="z-20 flex flex-wrap items-center justify-between gap-2 border-t border-white/[0.07] bg-[#0b1018]/95 px-4 py-2 font-mono text-[10px]">
        <div className="flex flex-wrap items-center gap-1.5">
          <span className="mr-1 text-zinc-500">CAD LAYERS:</span>
          {([
            ["CURBS", "Curbs (EOP/FL/TOC/BOC)", "#10b981"],
            ["PAINT", "Paint & Crosswalks", "#facc15"],
            ["LIGHTS", "Streetlights & Poles", "#fbbf24"],
            ["UTILITIES", "Signs & Utilities", "#22d3ee"],
          ] as const).map(([key, label, hex]) => (
            <button
              key={key}
              type="button"
              onClick={() => toggleLayer(key)}
              className={`flex items-center gap-1.5 rounded border px-2 py-0.5 transition-all ${
                layers[key] ? "border-white/20 bg-white/[0.06] text-zinc-100" : "border-white/5 bg-transparent text-zinc-600"
              }`}
            >
              <span className="h-2 w-2 rounded-full" style={{ backgroundColor: layers[key] ? hex : "#3f3f46" }} />
              {label}
            </button>
          ))}
        </div>
        <span className="text-[10px] text-zinc-400">Automated 3D Extraction · Civil 3D / DXF Ready</span>
      </div>
    </div>
  );
}
