"use client";

import React, { Component, useEffect, useMemo, useRef, useState } from "react";
import * as THREE from "three";
import { Canvas } from "@react-three/fiber";
import { Line, OrbitControls } from "@react-three/drei";
import Link from "next/link";
import { ArrowUpRight, Compass, Pause, Play } from "lucide-react";

import { buildPointCloudShaderArgs } from "@/components/canvas/PointCloudShaders";
import { CLASS_DEFINITIONS, MAX_CLASSES } from "@/lib/classes";
import { DemoTileId, loadDemoBundle, LoadedDemoBundle } from "@/lib/demoLoader";
import { DEFAULT_SURVEY_UNIT, formatCoord, formatDetailLength, SURVEY_UNIT_ORDER, SurveyUnit, UNIT_META } from "@/lib/units";

if (typeof window !== "undefined") {
  THREE.Object3D.DEFAULT_UP.set(0, 0, 1);
}

const LAYER_COLORS: Record<string, string> = {
  top_of_curb: "#10b981",
  back_of_curb: "#d946ef",
  curb_flowline: "#38bdf8",
  edge_of_pavement: "#f59e0b",
  road_centerline: "#facc15",
  driveway: "#fb923c",
  contour_major: "#ef4444",
  contour_minor: "#94a3b8",
  tree_canopy: "#4ade80",
};

type LayerToggleKey = "EOP" | "FL" | "TOC" | "BOC" | "ALTA";
type HeroColorMode = "rgb" | "relief" | "classification";

function featureGroup(ftype: string): LayerToggleKey {
  if (ftype === "edge_of_pavement") return "EOP";
  if (ftype === "curb_flowline") return "FL";
  if (ftype === "top_of_curb") return "TOC";
  if (ftype === "back_of_curb") return "BOC";
  return "ALTA";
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
    mat.uniforms.uColorMode.value = colorMode === "rgb" ? 0 : colorMode === "relief" ? 7 : 3;
    mat.uniforms.uMinZ.value = bundle.cloud.minZ;
    mat.uniforms.uMaxZ.value = bundle.cloud.maxZ;
    mat.uniforms.uPointSize.value = 2.6;
    mat.uniforms.uCrispMode.value = 1;
    mat.uniforms.uHyperZoom.value = 0;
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
        return layers[grp] && (g.geometry?.vertices?.length ?? 0) >= 2;
      }),
    [bundle, layers]
  );

  return (
    <>
      <color attach="background" args={["#07090d"]} />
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
        const color = LAYER_COLORS[ftype] || "#f59e0b";
        const isCurb = ["top_of_curb", "back_of_curb", "curb_flowline", "edge_of_pavement"].includes(ftype);
        const pts = g.annotation_type === "polygon" ? [...verts, verts[0]] : verts;
        return (
          <Line
            key={g.id}
            points={pts}
            color={color}
            lineWidth={isCurb ? 2.6 : 1.5}
            dashed={ftype === "contour_minor"}
            dashSize={0.4}
            gapSize={0.25}
            depthTest={false}
            renderOrder={10}
          />
        );
      })}

      <OrbitControls
        makeDefault
        target={[0, 0, 0.25]}
        autoRotate={autoOrbit}
        autoRotateSpeed={0.55}
        enableDamping
        dampingFactor={0.07}
        minDistance={2.5}
        maxDistance={34}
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
    ALTA: true,
  });

  useEffect(() => {
    try {
      const c = document.createElement("canvas");
      const ok = Boolean(c.getContext("webgl2") || c.getContext("webgl"));
      setWebglSupported(ok);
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

  const fallbackImg = (
    <div className="relative flex h-full w-full items-center justify-center bg-[#07090d]">
      <img src="/demo/X_NW_02_hero.png" alt="SURV.AI Gen-8 3D curb extraction preview" className="h-full w-full object-cover opacity-90" />
      <div className="absolute bottom-3 left-3 rounded border border-white/10 bg-black/80 px-2.5 py-1 font-mono text-[11px] text-zinc-300">
        Static preview render · Launch Studio for full WebGL2 view
      </div>
    </div>
  );

  const toggleLayer = (k: LayerToggleKey) => setLayers((prev) => ({ ...prev, [k]: !prev[k] }));
  const uShort = UNIT_META[unit].short;
  const revealM = tileId === "x_nw_02" ? 0.139 : 0.152;
  const headM = tileId === "x_nw_02" ? 0.148 : 0.156;
  const curbMetrics = `${formatDetailLength(revealM, unit)} reveal · ${formatDetailLength(headM, unit)} head`;

  return (
    <div className="relative flex h-[470px] w-full flex-col overflow-hidden rounded-xl border border-white/[0.1] bg-[#07090d] shadow-[0_24px_80px_rgba(0,0,0,0.65)] lg:h-[540px]">
      {/* Top Floating Instrument Bar */}
      <div className="z-20 flex flex-wrap items-center justify-between gap-2 border-b border-white/[0.07] bg-[#0a0d13]/90 px-3 py-2 backdrop-blur-md">
        <div className="flex items-center gap-1.5 font-mono text-[11px]">
          <span className="inline-flex h-2 w-2 rounded-full bg-emerald-400 shadow-[0_0_8px_#34d399]" />
          <span className="font-semibold text-zinc-200">GX1 LIVE SCENE</span>
          <div className="ml-1 flex rounded border border-white/10 bg-black/50 p-0.5">
            {(["x_nw_02", "v_w_03"] as const).map((tid) => (
              <button
                key={tid}
                type="button"
                onClick={() => setTileId(tid)}
                className={`rounded px-2 py-0.5 text-[10px] font-semibold uppercase transition-colors ${
                  tileId === tid ? "bg-emerald-500 text-black" : "text-zinc-400 hover:text-white"
                }`}
              >
                {tid}
              </button>
            ))}
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-1.5 font-mono text-[10px]">
          <div className="flex rounded border border-white/10 bg-black/50 p-0.5" title="Display linear units (International Foot → US Survey Foot → Metric)">
            {SURVEY_UNIT_ORDER.map((u) => (
              <button
                key={u}
                type="button"
                onClick={() => setUnit(u)}
                title={UNIT_META[u].tooltip}
                className={`rounded px-1.5 py-0.5 font-semibold transition-colors ${
                  unit === u ? "bg-amber-500 text-black" : "text-zinc-400 hover:text-white"
                }`}
              >
                {UNIT_META[u].short}
              </button>
            ))}
          </div>
          <div className="flex rounded border border-white/10 bg-black/50 p-0.5">
            {([
              ["rgb", "RGB"],
              ["relief", "Relief"],
              ["classification", "Class"],
            ] as const).map(([m, lbl]) => (
              <button
                key={m}
                type="button"
                onClick={() => setColorMode(m)}
                className={`rounded px-2 py-0.5 font-semibold transition-colors ${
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
            className="flex items-center gap-1 rounded border border-white/10 bg-black/50 px-2 py-1 text-zinc-300 hover:border-white/25"
            title="Toggle auto-orbit"
          >
            {autoOrbit ? <Pause className="h-3 w-3 text-amber-400" /> : <Play className="h-3 w-3 text-emerald-400" />}
            <span>Orbit</span>
          </button>

          <Link
            href={`/studio?demo=${tileId}`}
            className="flex items-center gap-1 rounded bg-white px-2.5 py-1 font-semibold text-black transition-colors hover:bg-emerald-300"
          >
            Inspect in Studio <ArrowUpRight className="h-3 w-3" />
          </Link>
        </div>
      </div>

      {/* Interactive 3D Viewport */}
      <div className="relative flex-1">
        {!webglSupported ? (
          fallbackImg
        ) : !bundle ? (
          <div className="flex h-full items-center justify-center font-mono text-xs text-zinc-400">
            Loading 42,800-point WebGL2 tile ({tileId.toUpperCase()})...
          </div>
        ) : (
          <WebGLErrorBoundary fallback={fallbackImg}>
            <Canvas
              dpr={[1, 2]}
              camera={{ position: [9.5, -10.5, 6.2], fov: 42, near: 0.1, far: 250, up: [0, 0, 1] }}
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

        {/* Inset 1:1 Curb Readout & Hover Telemetry */}
        <div className="pointer-events-none absolute top-3 left-3 flex flex-col gap-1.5">
          <div className="rounded border border-white/10 bg-[#080b10]/85 px-2.5 py-1.5 font-mono text-[10px] backdrop-blur-md">
            <div className="flex items-center gap-1.5 text-zinc-400">
              <Compass className="h-3 w-3 text-cyan-400" />
              <span>Local SLAM ({uShort}) · Drag to Orbit · Scroll to Zoom</span>
            </div>
            <div className="mt-0.5 text-zinc-200 tabular-nums">
              {hoverPt
                ? `X ${formatCoord(hoverPt[0], unit, 2)}  Y ${formatCoord(hoverPt[1], unit, 2)}  Z ${formatCoord(hoverPt[2], unit, 2)} ${uShort}`
                : `${bundle ? bundle.pointCloud.point_count.toLocaleString() : "42,795"} pts · ${bundle ? bundle.geometries.length : 25} CAD breaklines`}
            </div>
          </div>
        </div>

        <div className="pointer-events-none absolute right-3 bottom-3 rounded border border-emerald-500/30 bg-[#080b10]/90 px-2.5 py-1.5 font-mono text-[10px] backdrop-blur-md">
          <div className="text-[9px] uppercase tracking-wider text-zinc-400">Cross-Section Geometry (Gen-8 V3)</div>
          <div className="font-semibold text-emerald-300 tabular-nums">{curbMetrics}</div>
        </div>
      </div>

      {/* Bottom Breakline Toggles Bar */}
      <div className="z-20 flex flex-wrap items-center justify-between gap-2 border-t border-white/[0.07] bg-[#0a0d13]/95 px-3 py-2 font-mono text-[10px]">
        <div className="flex flex-wrap items-center gap-1.5">
          <span className="mr-1 text-zinc-500">LAYERS:</span>
          {([
            ["EOP", "EOP", "#f59e0b"],
            ["FL", "Flowline", "#38bdf8"],
            ["TOC", "Top Curb", "#10b981"],
            ["BOC", "Back Curb", "#d946ef"],
            ["ALTA", "ALTA / Contours", "#fb923c"],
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
        <span className="text-[9px] text-rose-300/90">AI Proposed — Uncertified · Edit in Studio</span>
      </div>
    </div>
  );
}
