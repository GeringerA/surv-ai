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

const LAYER_COLORS: Record<string, string> = {
  edge_of_pavement: "#f59e0b",
  curb_flowline: "#38bdf8",
  top_of_curb: "#10b981",
  back_of_curb: "#e879f9",
};

type LayerToggleKey = "EOP" | "FL" | "TOC" | "BOC";
type HeroColorMode = "rgb" | "relief";

function featureGroup(ftype: string): LayerToggleKey | null {
  if (ftype === "edge_of_pavement") return "EOP";
  if (ftype === "curb_flowline") return "FL";
  if (ftype === "top_of_curb") return "TOC";
  if (ftype === "back_of_curb") return "BOC";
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
    mat.uniforms.uPointSize.value = 3.6;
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
        const color = LAYER_COLORS[ftype] || "#10b981";
        return (
          <Line
            key={g.id}
            points={verts}
            color={color}
            lineWidth={2.75}
            depthTest={false}
            renderOrder={10}
          />
        );
      })}

      <OrbitControls
        makeDefault
        target={[0.0, 0.2, 0.2]}
        autoRotate={autoOrbit}
        autoRotateSpeed={0.45}
        enableDamping
        dampingFactor={0.07}
        minDistance={3.0}
        maxDistance={26}
        onStart={onPauseOrbit}
      />
    </>
  );
}

export function InteractiveHero3D() {
  const [tileId, setTileId] = useState<DemoTileId>("x_nw_02");
  const [unit, setUnit] = useState<SurveyUnit>(DEFAULT_SURVEY_UNIT);
  const [bundle, setBundle] = useState<LoadedDemoBundle | null>(null);
  const [colorMode, setColorMode] = useState<HeroColorMode>("rgb");
  const [autoOrbit, setAutoOrbit] = useState(true);
  const [hoverPt, setHoverPt] = useState<[number, number, number] | null>(null);
  const [webglSupported, setWebglSupported] = useState(true);
  const [layers, setLayers] = useState<Record<LayerToggleKey, boolean>>({
    EOP: true,
    FL: true,
    TOC: true,
    BOC: true,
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
          <div className="flex rounded-md border border-white/10 bg-black/50 p-0.5" title="Display units: ft → sft → m">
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
            Streaming 200,000-point 3D corridor...
          </div>
        ) : (
          <WebGLErrorBoundary fallback={fallbackView}>
            <Canvas
              dpr={[1, 2]}
              camera={{ position: [6.8, -8.2, 5.2], fov: 38, near: 0.1, far: 250, up: [0, 0, 1] }}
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
              : `${bundle ? bundle.pointCloud.point_count.toLocaleString() : "200,000"} pts · Solid Surface Splat`}
          </div>
        </div>
      </div>

      {/* Clean Bottom CAD Layer Bar */}
      <div className="z-20 flex flex-wrap items-center justify-between gap-2 border-t border-white/[0.07] bg-[#0b1018]/95 px-4 py-2 font-mono text-[10px]">
        <div className="flex flex-wrap items-center gap-1.5">
          <span className="mr-1 text-zinc-500">CAD LAYERS:</span>
          {([
            ["EOP", "EOP", "#f59e0b"],
            ["FL", "Flowline", "#38bdf8"],
            ["TOC", "Top of Curb", "#10b981"],
            ["BOC", "Back of Curb", "#e879f9"],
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
