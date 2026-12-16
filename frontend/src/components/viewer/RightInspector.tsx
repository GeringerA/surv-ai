"use client";

import React, { useEffect, useState } from "react";
import { Activity, Check, Cpu, Download, Eye, EyeOff, FolderSync, Layers, Loader2, MoveRight, Play, RefreshCw, RotateCcw, Rows3, Sparkles, Trash2, Users } from "lucide-react";
import { useShallow } from "zustand/react/shallow";

import { PanelSection, PillGroup, SliderRow, SmallBtn, StatRow } from "@/components/ui/Mini";
import { api, HFCatalogItem, shouldUseStaticDemoOnly, TrainedModelDTO, WS_BASE } from "@/lib/api";
import { findClassDef } from "@/lib/classes";
import { exportGeometriesDxfClient, exportGeometriesGeojsonClient } from "@/lib/demoLoader";
import { openProfileForGeometry } from "@/lib/geometryUtils";
import { isExtendablePolyline } from "@/lib/lineExtend";
import { fitGradeStyle, formatError, fromMeters, METERS_PER_UNIT, toMeters, UNIT_META } from "@/lib/units";
import { cn, formatNumber } from "@/lib/utils";
import { useDemoCadStore } from "@/stores/demoCadStore";
import { useLabelStore } from "@/stores/labelStore";
import { useViewerStore } from "@/stores/viewerStore";

const INSPECTOR_FEATURE_COLORS: Record<string, string> = {
  top_of_curb: "#10b981",
  back_of_curb: "#d946ef",
  curb_flowline: "#38bdf8",
  edge_of_pavement: "#f59e0b",
  road_centerline: "#facc15",
  paint_white_line: "#f8fafc",
  paint_yellow_line: "#facc15",
  lane_marking: "#f8fafc",
  crosswalk: "#f8fafc",
  stop_bar: "#fb7185",
  turn_arrow: "#a3e635",
  parking_line: "#cbd5e1",
  sidewalk_edge: "#a78bfa",
  sidewalk_back: "#c4b5fd",
  ada_ramp: "#fbbf24",
  driveway: "#fb923c",
  contour_major: "#ef4444",
  contour_minor: "#94a3b8",
  tree_canopy: "#4ade80",
  tree_trunk: "#4ade80",
  building_footprint: "#e2e8f0",
  building_roofline: "#38bdf8",
  streetlight: "#fbbf24",
  lamppost: "#fbbf24",
  traffic_signal: "#fb923c",
  traffic_sign: "#22d3ee",
  utility_pole: "#ec4899",
  fire_hydrant: "#ef4444",
  bollard: "#fb923c",
  manhole: "#06b6d4",
  storm_inlet: "#38bdf8",
  utility_cabinet: "#cbd5e1",
  overhead_wire: "#f43f5e",
  wire: "#f43f5e",
};

type TabId = "inference" | "features" | "cluster" | "consensus";

const CAD_CATS: { id: number | "all"; label: string }[] = [
  { id: "all", label: "All" }, { id: 3, label: "Curb" }, { id: 2, label: "Paint" },
  { id: 7, label: "Light/Pole" }, { id: 9, label: "Sign" }, { id: 8, label: "Wire" }, { id: 5, label: "Bldg" },
];
const EXPORTS: { kind: "dxf" | "geojson" | "las" | "hitl-corrections"; label: string }[] = [
  { kind: "dxf", label: "DXF R2018" }, { kind: "geojson", label: "GeoJSON" }, { kind: "las", label: "LAS 1.4" }, { kind: "hitl-corrections", label: "HITL JSON" },
];

export function RightInspector() {
  const [tab, setTab] = useState<TabId>("inference");
  const [models, setModels] = useState<TrainedModelDTO[]>([]);
  const [selectedModelId, setSelectedModelId] = useState("active");
  const [runtime, setRuntime] = useState<"auto" | "onnx" | "pytorch">("auto");
  const [runVectorization, setRunVectorization] = useState(true);
  const [hfCatalog, setHfCatalog] = useState<HFCatalogItem[]>([]);
  const [hfInput, setHfInput] = useState("");
  const [hfLoading, setHfLoading] = useState(false);
  const [hfError, setHfError] = useState<string | null>(null);
  const [revectorizing, setRevectorizing] = useState(false);
  const [gen8Busy, setGen8Busy] = useState(false);
  const d = useDemoCadStore(useShallow((s) => ({ demoMode: s.demoMode, coordinateFrame: s.coordinateFrame })));

  const [clustAlg, setClustAlg] = useState<"dbscan" | "kmeans">("dbscan");
  const [clustSensitivity, setClustSensitivity] = useState(0.5);
  const [clustZWeight, setClustZWeight] = useState(1.5);
  const [clustColorWeight, setClustColorWeight] = useState(0.35);
  const [clustIntensityWeight, setClustIntensityWeight] = useState(0.3);
  const [clustExcludeGround, setClustExcludeGround] = useState(true);
  const [clustMinPts, setClustMinPts] = useState(25);
  const [clustUseLimitBox, setClustUseLimitBox] = useState(true);
  const [clustAssignClass, setClustAssignClass] = useState(7);
  const [clustAssignMsg, setClustAssignMsg] = useState<string | null>(null);

  const v = useViewerStore(useShallow((s) => ({
    activePointCloud: s.activePointCloud, setActiveTool: s.setActiveTool, inference: s.inference, setInferenceState: s.setInferenceState,
    reloadPointCloudBinary: s.reloadPointCloudBinary, setColorMode: s.setColorMode, showAiGhost: s.showAiGhost,
    setShowAiGhost: s.setShowAiGhost, cadCategoryFilter: s.cadCategoryFilter, setCadCategoryFilter: s.setCadCategoryFilter,
    isolateSelectedCad: s.isolateSelectedCad, setIsolateSelectedCad: s.setIsolateSelectedCad, showBoundingBoxes: s.showBoundingBoxes,
    toggleShowBoundingBoxes: s.toggleShowBoundingBoxes, displayUnit: s.displayUnit, limitBox: s.limitBox, focusOnBounds: s.focusOnBounds,
    clusterResult: s.clusterResult, selectedClusterIds: s.selectedClusterIds, clusterLoading: s.clusterLoading, clusterError: s.clusterError,
    runPointCloudClustering: s.runPointCloudClustering, toggleClusterSelection: s.toggleClusterSelection,
    setSelectedClusterIds: s.setSelectedClusterIds, clearClusterResult: s.clearClusterResult, assignSelectedClustersToClass: s.assignSelectedClustersToClass,
  })));
  const l = useLabelStore(useShallow((s) => ({
    classes: s.classes, geometries: s.geometries, selectedGeometryId: s.selectedGeometryId, selectedVertexIndex: s.selectedVertexIndex,
    selectGeometry: s.selectGeometry, setSelectedVertexIndex: s.setSelectedVertexIndex, deleteGeometry: s.deleteGeometry,
    moveGeometryVertexLocal: s.moveGeometryVertexLocal, moveGeometryObbLocal: s.moveGeometryObbLocal, commitGeometryEdit: s.commitGeometryEdit,
    deleteGeometryVertex: s.deleteGeometryVertex, approveGeometry: s.approveGeometry, revertGeometry: s.revertGeometry,
    loadGeometries: s.loadGeometries, evaluateAllFits: s.evaluateAllFits, evaluatingFits: s.evaluatingFits,
    smoothSelectedGeometry: s.smoothSelectedGeometry, simplifySelectedGeometry: s.simplifySelectedGeometry,
    snapSelectedGeometryCorners: s.snapSelectedGeometryCorners, initExtendFromSelection: s.initExtendFromSelection, runGen8Extract: s.runGen8Extract,
    hitlSummary: s.hitlSummary, loadHitlSummary: s.loadHitlSummary, syncCadToLabels: s.syncCadToLabels, syncingLabels: s.syncingLabels,
    lastSyncResult: s.lastSyncResult, annotators: s.annotators, activeAnnotatorId: s.activeAnnotatorId, setActiveAnnotator: s.setActiveAnnotator,
    consensus: s.consensus, loadConsensus: s.loadConsensus, resolveConsensus: s.resolveConsensus,
  })));

  const pcId = v.activePointCloud?.id;
  const applyModelList = (list: TrainedModelDTO[]) => {
    setModels(list);
    setSelectedModelId((prev) => (prev !== "active" && list.some((m) => m.id === prev) ? prev : (list.find((m) => m.is_active) || list[0])?.id || "active"));
  };
  const refreshModels = async () => applyModelList(await api.listModels());

  useEffect(() => {
    if (d.demoMode) setTab("features");
  }, [d.demoMode]);

  useEffect(() => {
    if (!pcId || pcId.startsWith("demo-") || d.demoMode || shouldUseStaticDemoOnly()) return;
    let active = true;
    api.listModels().then((list) => { if (active) applyModelList(list); }).catch(() => {});
    api.getHfCatalog().then((res) => { if (active) setHfCatalog(res.models || []); }).catch(() => {});
    return () => { active = false; };
  }, [pcId, d.demoMode]);

  useEffect(() => {
    if (!pcId) return;
    void l.loadConsensus(pcId);
    void l.loadHitlSummary(pcId);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [pcId]);

  const handleHfImport = async (repoOrUrl?: string) => {
    const target = (repoOrUrl ?? hfInput).trim();
    if (!target || hfLoading) return;
    setHfLoading(true);
    setHfError(null);
    try {
      const imported = await api.importHfModel({ url_or_id: target, activate: true });
      await refreshModels();
      setSelectedModelId(imported.id);
      if (!repoOrUrl) setHfInput("");
    } catch (err) {
      setHfError(String(err));
    } finally {
      setHfLoading(false);
    }
  };

  const handleRevectorize = async () => {
    if (!pcId || revectorizing) return;
    setRevectorizing(true);
    try {
      await api.revectorizePointCloud(pcId, { annotatorId: l.activeAnnotatorId });
      await Promise.all([l.loadGeometries(pcId), l.loadHitlSummary(pcId)]);
      setTab("features");
    } finally {
      setRevectorizing(false);
    }
  };

  const handleRunInference = async () => {
    if (!pcId || v.inference.running) return;
    v.setInferenceState({ running: true, progress: 0.02, stage: "Queuing job", logs: [] });
    try {
      const job = await api.startInference({ point_cloud_id: pcId, model_id: selectedModelId, run_vectorization: runVectorization, runtime });
      v.setInferenceState({ jobId: job.id });
      let finished = false;
      const finishJob = async (status: string, logs?: string[]) => {
        if (finished) return;
        finished = true;
        clearInterval(poll);
        ws.close();
        if (status === "completed") {
          await v.reloadPointCloudBinary();
          await Promise.all([l.loadGeometries(pcId), l.loadConsensus(pcId), l.loadHitlSummary(pcId)]);
          v.setColorMode("classification");
        }
        v.setInferenceState({ running: false, progress: status === "completed" ? 1 : 0, stage: status === "completed" ? "Completed" : "Failed", scanX: null, ...(logs ? { logs } : {}) });
      };
      const ws = new WebSocket(`${WS_BASE}/api/inference/${job.id}/stream`);
      ws.onmessage = (evt) => {
        const d = JSON.parse(evt.data);
        v.setInferenceState({ progress: d.progress ?? 0, stage: d.stage ?? "", scanX: d.scan_x ?? null, logs: d.logs ?? [] });
        if (d.status === "completed" || d.status === "failed") void finishJob(d.status);
      };
      const poll = setInterval(async () => {
        try {
          const st = await api.getInferenceStatus(job.id);
          v.setInferenceState({ progress: st.progress, stage: st.stage, logs: st.logs });
          if (st.status === "completed" || st.status === "failed") void finishJob(st.status, st.logs);
        } catch {
          clearInterval(poll);
        }
      }, 900);
    } catch (err) {
      v.setInferenceState({ running: false, stage: `Error: ${err}` });
    }
  };

  const selectedModel = models.find((m) => m.id === selectedModelId) || models.find((m) => m.is_active) || models[0];
  const selectedCfg = (selectedModel?.config || {}) as { hf_repo_id?: string; hf_url?: string; hf_dataset?: string; class_mapping?: Record<string, number> };
  const selectedGeom = l.geometries.find((g) => g.id === l.selectedGeometryId) || null;
  const filteredGeoms = l.geometries.filter((g) => v.cadCategoryFilter === "all" || g.class_id === v.cadCategoryFilter);
  const uShort = UNIT_META[v.displayUnit].short;
  const tabs: { id: TabId; label: string; Icon: React.ComponentType<{ className?: string }> }[] = [
    { id: "inference", label: "Model", Icon: Cpu },
    { id: "features", label: `CAD (${l.geometries.length})`, Icon: Layers },
    { id: "cluster", label: "Cluster", Icon: Sparkles },
    { id: "consensus", label: "QA", Icon: Users },
  ];
  const clusterSliders = [
    { label: "EPS SENSITIVITY", val: clustSensitivity.toFixed(2), v: clustSensitivity, min: 0.1, max: 1.0, step: 0.05, set: setClustSensitivity },
    { label: "Z ELEV WEIGHT", val: `${clustZWeight.toFixed(1)}×`, v: clustZWeight, min: 0.2, max: 4.0, step: 0.1, set: setClustZWeight },
    { label: "RGB WEIGHT", val: clustColorWeight.toFixed(2), v: clustColorWeight, min: 0, max: 2.0, step: 0.05, set: setClustColorWeight },
    { label: "INT WEIGHT", val: clustIntensityWeight.toFixed(2), v: clustIntensityWeight, min: 0, max: 2.0, step: 0.05, set: setClustIntensityWeight },
    { label: "MIN CLUSTER PTS", val: String(clustMinPts), v: clustMinPts, min: 5, max: 200, step: 5, set: (n: number) => setClustMinPts(Math.round(n)) },
  ];

  return (
    <div className="flex h-full w-80 shrink-0 flex-col border-l border-[#222225] bg-[#0a0a0a] text-zinc-200">
      <div className="grid grid-cols-4 border-b border-[#222225] font-mono text-[10px]">
        {tabs.map(({ id, label, Icon }) => (
          <button
            key={id}
            onClick={() => setTab(id)}
            className={cn("flex items-center justify-center gap-1 border-b-2 py-2.5 font-medium transition-colors", tab === id ? "border-amber-600 text-amber-400" : "border-transparent text-zinc-500 hover:text-zinc-200")}
          >
            <Icon className="h-3 w-3" /> {label}
          </button>
        ))}
      </div>

      {tab === "inference" && (
        <div className="flex-1 space-y-3 overflow-y-auto p-3 text-xs">
          <PanelSection
            title="Model Checkpoint"
            right={selectedModel && (
              <button type="button" onClick={async () => { await api.deleteModel(selectedModel.id); await refreshModels(); }} title="Remove model from registry" className="text-zinc-500 hover:text-rose-400">
                <Trash2 className="h-3 w-3" />
              </button>
            )}
          >
            <select value={selectedModelId} onChange={(e) => setSelectedModelId(e.target.value)} className="w-full rounded-sm border border-[#2e2e33] bg-[#111113] px-2 py-1.5 font-mono text-[11px] text-zinc-100 outline-none focus:border-amber-600">
              {models.map((m) => <option key={m.id} value={m.id}>{m.name} {m.is_active ? "(Active)" : ""}</option>)}
            </select>
          </PanelSection>

          <PanelSection title="Import Hugging Face Pretrained">
            <div className="flex gap-1">
              <input value={hfInput} onChange={(e) => setHfInput(e.target.value)} placeholder="repo/id or HF URL..." className="min-w-0 flex-1 rounded-sm border border-[#2e2e33] bg-[#111113] px-2 py-1 font-mono text-[10px] text-zinc-100 outline-none focus:border-cyan-500" />
              <SmallBtn tone="cyan" active disabled={hfLoading || !hfInput.trim()} onClick={() => void handleHfImport()}>
                {hfLoading ? <Loader2 className="h-3 w-3 animate-spin" /> : "Load"}
              </SmallBtn>
            </div>
            {hfCatalog.length > 0 && (
              <div className="flex flex-wrap gap-1 pt-1">
                {hfCatalog.map((item) => (
                  <button key={item.repo_id} type="button" onClick={() => void handleHfImport(item.repo_id)} title={`${item.dataset} • mIoU ${(item.miou * 100).toFixed(1)}% • OA ${(item.oa * 100).toFixed(1)}% — ${item.notes}`} className="rounded-sm border border-[#25252b] bg-[#111113] px-1.5 py-0.5 font-mono text-[9px] text-zinc-300 hover:border-cyan-500/60 hover:text-cyan-300">
                    + {item.label}
                  </button>
                ))}
              </div>
            )}
            {hfError && <div className="font-mono text-[10px] text-rose-400">{hfError}</div>}
          </PanelSection>

          {selectedCfg.hf_repo_id && (
            <PanelSection title={`HF Mapping (${selectedCfg.hf_dataset || "custom"})`}>
              <a href={selectedCfg.hf_url || `https://huggingface.co/${selectedCfg.hf_repo_id}`} target="_blank" rel="noreferrer" className="block truncate font-mono text-[10px] font-semibold text-cyan-300 hover:underline">
                {selectedCfg.hf_repo_id}
              </a>
              {selectedCfg.class_mapping && (
                <div className="flex max-h-24 flex-wrap gap-1 overflow-y-auto pt-1">
                  {Object.entries(selectedCfg.class_mapping).map(([srcCls, tgtId]) => {
                    const cls = findClassDef(l.classes, tgtId);
                    return (
                      <span key={srcCls} className="rounded-sm border border-[#222225] bg-[#111113] px-1 py-0.5 font-mono text-[9px] text-zinc-300">
                        {srcCls} → <span style={{ color: cls?.hexColor || "#f59e0b" }}>{cls?.name || tgtId}</span>
                      </span>
                    );
                  })}
                </div>
              )}
            </PanelSection>
          )}

          <div className="space-y-2 border-t border-[#222225] pt-3">
            <label className="flex items-center justify-between font-mono text-[10px] text-zinc-400">
              <span>RUNTIME</span>
              <select value={runtime} onChange={(e) => setRuntime(e.target.value as "auto" | "onnx" | "pytorch")} className="rounded-sm border border-[#2e2e33] bg-[#111113] px-2 py-1 text-[10px] text-zinc-200">
                <option value="auto">Auto (ONNX / PyTorch CUDA)</option>
                <option value="onnx">ONNX Runtime</option>
                <option value="pytorch">PyTorch CUDA</option>
              </select>
            </label>
            <label className="flex cursor-pointer items-center justify-between text-[11px] text-zinc-300">
              <span>Auto-Vectorize CAD Features</span>
              <input type="checkbox" checked={runVectorization} onChange={(e) => setRunVectorization(e.target.checked)} className="accent-amber-600" />
            </label>
            <div className="grid grid-cols-3 gap-1.5 pt-1">
              <button onClick={() => void handleRunInference()} disabled={!pcId || v.inference.running} className="col-span-2 flex items-center justify-center gap-1.5 rounded-sm bg-amber-600 py-2 font-mono text-[11px] font-semibold text-black hover:bg-amber-500 disabled:opacity-45">
                {v.inference.running ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Play className="h-3.5 w-3.5" />}
                {v.inference.running ? `${Math.round(v.inference.progress * 100)}%` : "Run Inference"}
              </button>
              <SmallBtn onClick={() => void handleRevectorize()} disabled={!pcId || revectorizing} title="Re-extract CAD vectors from current point labels">
                {revectorizing ? <Loader2 className="h-3 w-3 animate-spin" /> : <RefreshCw className="h-3 w-3" />} Re-Vec
              </SmallBtn>
            </div>
            <button
              type="button"
              onClick={async () => {
                setGen8Busy(true);
                try { await l.runGen8Extract(true); setTab("features"); }
                finally { setGen8Busy(false); }
              }}
              disabled={!pcId || gen8Busy}
              className="flex w-full items-center justify-center gap-1.5 rounded-sm border border-emerald-500/50 bg-emerald-500/15 py-2 font-mono text-[11px] font-semibold text-emerald-300 transition-colors hover:bg-emerald-500/25 disabled:opacity-45"
            >
              {gen8Busy ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Sparkles className="h-3.5 w-3.5" />}
              Run Automated Extraction
            </button>
            {v.inference.stage && (
              <div className="rounded-sm border border-[#222225] bg-[#111113] p-2 font-mono text-[10px]">
                <div className="flex justify-between text-amber-400"><span className="truncate">{v.inference.stage}</span><span>{Math.round(v.inference.progress * 100)}%</span></div>
                <div className="mt-1 h-1 w-full overflow-hidden rounded-full bg-zinc-800"><div className="h-full bg-amber-500 transition-all" style={{ width: `${Math.round(v.inference.progress * 100)}%` }} /></div>
              </div>
            )}
          </div>

          {v.inference.logs.length > 0 && (
            <PanelSection title="Pipeline Log">
              <div className="max-h-40 space-y-0.5 overflow-y-auto rounded-sm border border-[#222225] bg-black p-2 font-mono text-[9px] text-zinc-400">
                {v.inference.logs.slice(-14).map((line, i) => <div key={i} className="truncate">{line}</div>)}
              </div>
            </PanelSection>
          )}
        </div>
      )}

      {tab === "features" && (
        <div className="flex flex-1 flex-col overflow-hidden text-xs">
          <div className="space-y-2 border-b border-[#222225] p-3">
            {l.hitlSummary && (
              <div className="grid grid-cols-4 gap-1 text-center font-mono text-[10px] tabular-nums">
                {([["Total", l.hitlSummary.total, "text-zinc-100"], ["Approved", l.hitlSummary.approved, "text-emerald-400"], ["Edited", l.hitlSummary.corrected, "text-amber-400"], ["Manual", l.hitlSummary.manual, "text-cyan-400"]] as const).map(([lbl, val, cls]) => (
                  <div key={lbl} className="rounded-sm border border-[#222225] bg-[#111113] py-1">
                    <div className={cn("font-bold", cls)}>{val}</div>
                    <div className="text-[9px] text-zinc-500">{lbl}</div>
                  </div>
                ))}
              </div>
            )}
            <div className="flex flex-wrap gap-1">
              <SmallBtn tone="amber" active={v.showAiGhost} onClick={() => v.setShowAiGhost(!v.showAiGhost)} title="Show pre-edit AI geometry ghost">
                {v.showAiGhost ? <Eye className="h-3 w-3" /> : <EyeOff className="h-3 w-3" />} AI Ghost
              </SmallBtn>
              <SmallBtn tone="cyan" onClick={() => void l.syncCadToLabels()} disabled={l.syncingLabels}><FolderSync className="h-3 w-3" /> {l.syncingLabels ? "Syncing..." : "Sync Labels"}</SmallBtn>
              <SmallBtn onClick={() => void l.evaluateAllFits()} disabled={l.evaluatingFits}>{l.evaluatingFits ? <Loader2 className="h-3 w-3 animate-spin" /> : "Fit"}</SmallBtn>
              <SmallBtn tone="cyan" active={v.showBoundingBoxes} onClick={v.toggleShowBoundingBoxes}>OBBs</SmallBtn>
              <SmallBtn tone="amber" active={v.isolateSelectedCad} onClick={() => v.setIsolateSelectedCad(!v.isolateSelectedCad)}>Isolate</SmallBtn>
            </div>
            {l.lastSyncResult && <div className="font-mono text-[10px] text-emerald-400">Synced {formatNumber(l.lastSyncResult.updated_points)} pts across {l.lastSyncResult.geometries_synced} CAD features</div>}
            <div className="flex flex-wrap gap-1">
              {CAD_CATS.map((cat) => (
                <button key={String(cat.id)} onClick={() => v.setCadCategoryFilter(cat.id)} className={cn("rounded-sm border px-1.5 py-0.5 font-mono text-[9px] font-semibold", v.cadCategoryFilter === cat.id ? "border-amber-600 bg-amber-600/20 text-amber-300" : "border-[#222225] bg-[#111113] text-zinc-400")}>
                  {cat.label}
                </button>
              ))}
            </div>
          </div>

          {selectedGeom && (
            <div className="max-h-72 space-y-2 overflow-y-auto border-b border-[#222225] bg-[#0e0e12] p-3">
              <div className="flex items-center justify-between gap-2">
                <span className="truncate font-semibold text-zinc-100">{selectedGeom.label}</span>
                {selectedGeom.attributes?.fit && (
                  <span className={cn("rounded-sm border px-1.5 py-0.5 font-mono text-[9px] font-semibold", fitGradeStyle(selectedGeom.attributes.fit.quality_grade).badgeClass)}>
                    RMSE ±{formatError(selectedGeom.attributes.fit.rmse_3d_m, v.displayUnit)} ({(selectedGeom.attributes.fit.inlier_ratio * 100).toFixed(0)}%)
                  </span>
                )}
              </div>
              <div className="flex flex-wrap items-center gap-1.5 font-mono text-[9px]">
                <span
                  className={cn(
                    "rounded-sm border px-1.5 py-0.5 font-semibold",
                    selectedGeom.review_status === "approved"
                      ? "border-emerald-500/50 bg-emerald-500/15 text-emerald-300"
                      : selectedGeom.review_status === "corrected"
                      ? "border-amber-500/50 bg-amber-500/15 text-amber-300"
                      : "border-rose-500/40 bg-rose-500/10 text-rose-300"
                  )}
                >
                  {selectedGeom.review_status === "approved"
                    ? "Verified"
                    : selectedGeom.review_status === "corrected"
                    ? "Edited"
                    : "Needs Review"}
                </span>
                <span className="rounded-sm border border-[#25252b] bg-[#111115] px-1.5 py-0.5 text-zinc-400">
                  Local SLAM ({uShort})
                </span>
              </div>
              <div className="flex flex-wrap gap-1">
                <SmallBtn tone="emerald" onClick={() => void l.approveGeometry(selectedGeom.id)}><Check className="h-3 w-3" /> Approve</SmallBtn>
                <SmallBtn onClick={() => void l.revertGeometry(selectedGeom.id)}><RotateCcw className="h-3 w-3" /> Revert</SmallBtn>
                <SmallBtn tone="cyan" onClick={() => void l.syncCadToLabels([selectedGeom.id])}><FolderSync className="h-3 w-3" /> Sync</SmallBtn>
                <SmallBtn onClick={() => openProfileForGeometry(selectedGeom)}><Activity className="h-3 w-3" /> Profile</SmallBtn>
                <SmallBtn tone="rose" onClick={() => void l.deleteGeometry(selectedGeom.id)}><Trash2 className="h-3 w-3" /></SmallBtn>
              </div>
              {selectedGeom.annotation_type === "polyline" && (
                <div className="flex flex-wrap gap-1 pt-0.5">
                  <SmallBtn tone="cyan" onClick={() => void l.snapSelectedGeometryCorners(false)} title="Lock curb vertices onto exact concrete corners (0.07 ft / 0.07 US ft / 2 cm)">
                    Snap Corner (0.07 ft)
                  </SmallBtn>
                  <SmallBtn tone="amber" onClick={() => void l.snapSelectedGeometryCorners(true)} title="Snap TOC and derive coupled Back of Curb (0.49 ft / 0.49 US ft / 15 cm)">
                    Derive BOC (0.49 ft)
                  </SmallBtn>
                  <SmallBtn onClick={() => void l.smoothSelectedGeometry()}>Smooth</SmallBtn>
                  <SmallBtn onClick={() => void l.simplifySelectedGeometry()}>Simplify</SmallBtn>
                  {isExtendablePolyline(selectedGeom) && (
                    <>
                      <SmallBtn
                        tone="emerald"
                        onClick={() => {
                          v.setActiveTool("line_extend");
                          l.initExtendFromSelection(false);
                        }}
                        title="Extend this polyline along the 3D point cloud [T]"
                      >
                        <MoveRight className="h-3 w-3" /> Extend
                      </SmallBtn>
                      <SmallBtn
                        tone="cyan"
                        onClick={() => {
                          v.setActiveTool("multiline_extend");
                          l.initExtendFromSelection(true);
                        }}
                        title="Multi-Line Extend parallel corridor bundle [U]"
                      >
                        <Rows3 className="h-3 w-3" /> Multi-Extend
                      </SmallBtn>
                    </>
                  )}
                </div>
              )}
              {selectedGeom.geometry.vertices && (
                <div className="space-y-1 font-mono text-[10px]">
                  <div className="text-[9px] uppercase text-zinc-500">Vertices ({uShort})</div>
                  {selectedGeom.geometry.vertices.slice(0, 12).map((pt, vi) => (
                    <div key={vi} className={cn("grid grid-cols-[26px_1fr_1fr_1fr_20px] items-center gap-1 rounded-sm p-0.5", l.selectedVertexIndex === vi && "bg-amber-600/15")}>
                      <button type="button" onClick={() => l.setSelectedVertexIndex(vi)} className="text-left text-amber-400">V{vi}</button>
                      {[0, 1, 2].map((ax) => (
                        <input
                          key={ax} type="number" step="0.01" value={Number(fromMeters(pt[ax], v.displayUnit).toFixed(3))}
                          onChange={(e) => { const nxt: [number, number, number] = [...pt]; nxt[ax] = toMeters(parseFloat(e.target.value) || 0, v.displayUnit); l.moveGeometryVertexLocal(selectedGeom.id, vi, nxt); }}
                          onBlur={() => void l.commitGeometryEdit(selectedGeom.id)}
                          className="w-full rounded-sm border border-[#25252b] bg-black px-1 py-0.5 text-[10px] text-zinc-200 tabular-nums"
                        />
                      ))}
                      <button type="button" onClick={() => void l.deleteGeometryVertex(selectedGeom.id, vi)} className="text-zinc-500 hover:text-rose-400" title="Delete vertex">×</button>
                    </div>
                  ))}
                </div>
              )}
              {selectedGeom.annotation_type === "obb" && selectedGeom.geometry.center && selectedGeom.geometry.size && (
                <div className="grid grid-cols-2 gap-1 font-mono text-[10px]">
                  {([
                    ["CX", fromMeters(selectedGeom.geometry.center[0], v.displayUnit), (val: number) => l.moveGeometryObbLocal(selectedGeom.id, { center: [toMeters(val, v.displayUnit), selectedGeom.geometry.center![1], selectedGeom.geometry.center![2]] })],
                    ["CY", fromMeters(selectedGeom.geometry.center[1], v.displayUnit), (val: number) => l.moveGeometryObbLocal(selectedGeom.id, { center: [selectedGeom.geometry.center![0], toMeters(val, v.displayUnit), selectedGeom.geometry.center![2]] })],
                    ["CZ", fromMeters(selectedGeom.geometry.center[2], v.displayUnit), (val: number) => l.moveGeometryObbLocal(selectedGeom.id, { center: [selectedGeom.geometry.center![0], selectedGeom.geometry.center![1], toMeters(val, v.displayUnit)] })],
                    ["Yaw°", ((selectedGeom.geometry.yaw || 0) * 180) / Math.PI, (val: number) => l.moveGeometryObbLocal(selectedGeom.id, { yaw: (val * Math.PI) / 180 })],
                  ] as const).map(([lbl, num, onUpd]) => (
                    <label key={lbl} className="flex items-center justify-between gap-1 rounded-sm border border-[#25252b] bg-black px-1.5 py-0.5">
                      <span className="text-zinc-500">{lbl}</span>
                      <input type="number" step="0.05" value={Number(num.toFixed(2))} onChange={(e) => onUpd(parseFloat(e.target.value) || 0)} onBlur={() => void l.commitGeometryEdit(selectedGeom.id)} className="w-16 bg-transparent text-right text-zinc-100 outline-none" />
                    </label>
                  ))}
                </div>
              )}
            </div>
          )}

          <div className="flex-1 space-y-1 overflow-y-auto p-2">
            {filteredGeoms.map((g) => {
              const cls = findClassDef(l.classes, g.class_id);
              const fColor = INSPECTOR_FEATURE_COLORS[String(g.geometry?.feature_type || "")] || cls?.hexColor || "#f59e0b";
              return (
                <button key={g.id} type="button" onClick={() => l.selectGeometry(g.id)} className={cn("flex w-full items-center justify-between rounded-sm border px-2 py-1.5 text-left transition-colors", g.id === l.selectedGeometryId ? "border-amber-600 bg-amber-600/10" : "border-[#1f1f24] bg-[#111113] hover:border-zinc-700")}>
                  <div className="flex min-w-0 items-center gap-2">
                    <span className="h-2.5 w-2.5 shrink-0 rounded-[2px]" style={{ backgroundColor: fColor }} />
                    <span className="truncate font-medium text-zinc-100">{g.label}</span>
                  </div>
                  <span className="font-mono text-[9px] text-zinc-500">{g.review_status}</span>
                </button>
              );
            })}
          </div>
          <div className="grid grid-cols-2 gap-1 border-t border-[#222225] p-2.5">
            {EXPORTS.map((ex) => (
              <SmallBtn
                key={ex.kind}
                onClick={async () => {
                  if (!pcId) return;
                  if (!d.demoMode) {
                    try { await api.downloadExport(pcId, ex.kind, l.activeAnnotatorId, v.displayUnit); return; }
                    catch { /* fall through to client-side download */ }
                  }
                  const off = (v.activePointCloud?.offset || [0, 0, 0]) as [number, number, number];
                  const scale = 1 / METERS_PER_UNIT[v.displayUnit];
                  let text = "", mime = "text/plain", ext = "txt";
                  if (ex.kind === "dxf") { text = exportGeometriesDxfClient(l.geometries, off, scale); mime = "application/dxf"; ext = "dxf"; }
                  else if (ex.kind === "geojson") { text = exportGeometriesGeojsonClient(l.geometries, off, scale); mime = "application/geo+json"; ext = "geojson"; }
                  else if (ex.kind === "hitl-corrections") { text = JSON.stringify({ point_cloud_id: pcId, coordinate_frame: d.coordinateFrame, records: l.geometries }, null, 2); mime = "application/json"; ext = "hitl.json"; }
                  else { window.open("/demo/surv-ai-sample-corridor.dxf", "_blank"); return; }
                  const url = URL.createObjectURL(new Blob([text], { type: mime }));
                  const a = document.createElement("a");
                  a.href = url; a.download = `${v.activePointCloud?.name || pcId}.${ext}`; a.click();
                  URL.revokeObjectURL(url);
                }}
                disabled={!pcId}
              >
                <Download className="h-3 w-3" /> {ex.label}
              </SmallBtn>
            ))}
          </div>
        </div>
      )}

      {tab === "cluster" && (
        <div className="flex-1 space-y-3 overflow-y-auto p-3 text-xs">
          <PanelSection title="Unsupervised 3D Clustering">
            <PillGroup items={[{ id: "dbscan" as const, label: "DBSCAN" }, { id: "kmeans" as const, label: "K-Means" }]} value={clustAlg} onChange={setClustAlg} activeClass="bg-violet-600/30 text-violet-200 border border-violet-500/50" />
            {clusterSliders.map((sl) => <SliderRow key={sl.label} label={sl.label} valueLabel={sl.val} value={sl.v} min={sl.min} max={sl.max} step={sl.step} onChange={sl.set} accentClass="accent-violet-400" />)}
            <label className="flex cursor-pointer items-center justify-between text-[11px] text-zinc-300">
              <span>Exclude Ground / Road</span>
              <input type="checkbox" checked={clustExcludeGround} onChange={(e) => setClustExcludeGround(e.target.checked)} className="accent-violet-500" />
            </label>
            <label className="flex cursor-pointer items-center justify-between text-[11px] text-zinc-300">
              <span>Limit Box ROI Only</span>
              <input type="checkbox" checked={clustUseLimitBox && Boolean(v.limitBox)} disabled={!v.limitBox} onChange={(e) => setClustUseLimitBox(e.target.checked)} className="accent-violet-500" />
            </label>
            <div className="flex gap-1.5 pt-1">
              <button
                onClick={() => void v.runPointCloudClustering({ algorithm: clustAlg, sensitivity: clustSensitivity, zWeight: clustZWeight, colorWeight: clustColorWeight, intensityWeight: clustIntensityWeight, excludeGround: clustExcludeGround, minClusterSize: clustMinPts, useLimitBox: clustUseLimitBox && Boolean(v.limitBox), annotatorId: l.activeAnnotatorId })}
                disabled={!pcId || v.clusterLoading}
                className="flex flex-1 items-center justify-center gap-1.5 rounded-sm bg-violet-600 py-1.5 font-mono text-[11px] font-semibold text-white hover:bg-violet-500 disabled:opacity-45"
              >
                {v.clusterLoading ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Sparkles className="h-3.5 w-3.5" />} Run Clustering
              </button>
              {v.clusterResult && <SmallBtn onClick={v.clearClusterResult}>Clear</SmallBtn>}
            </div>
            {v.clusterError && <div className="font-mono text-[10px] text-rose-400">{v.clusterError}</div>}
          </PanelSection>
          {v.clusterResult && (
            <>
              <div className="flex items-center justify-between font-mono text-[10px] text-zinc-400">
                <span>{v.clusterResult.cluster_count} clusters ({formatNumber(v.clusterResult.clustered_points)} pts)</span>
                <button type="button" onClick={() => v.setSelectedClusterIds(v.clusterResult!.clusters.map((c) => c.id))} className="text-violet-300 hover:underline">Select All</button>
              </div>
              <div className="max-h-56 space-y-1 overflow-y-auto">
                {v.clusterResult.clusters.map((c) => (
                  <div
                    key={c.id}
                    onClick={(e) => v.toggleClusterSelection(c.id, e.shiftKey || e.ctrlKey)}
                    onDoubleClick={() => v.focusOnBounds([(c.bounds_min[0] + c.bounds_max[0]) * 0.5, (c.bounds_min[1] + c.bounds_max[1]) * 0.5, (c.bounds_min[2] + c.bounds_max[2]) * 0.5], Math.max(4, Math.hypot(c.bounds_max[0] - c.bounds_min[0], c.bounds_max[1] - c.bounds_min[1], c.bounds_max[2] - c.bounds_min[2])))}
                    className={cn("flex cursor-pointer items-center justify-between rounded-sm border px-2 py-1 text-[11px]", v.selectedClusterIds.includes(c.id) ? "border-violet-500 bg-violet-500/15" : "border-[#222225] bg-[#111113]")}
                  >
                    <div className="flex items-center gap-2 truncate"><span className="h-2.5 w-2.5 shrink-0 rounded-[2px]" style={{ backgroundColor: c.color_hex }} /><span className="font-semibold">#{c.id} · {c.dominant_class}</span></div>
                    <span className="font-mono text-[10px] text-zinc-400 tabular-nums">{formatNumber(c.point_count)}</span>
                  </div>
                ))}
              </div>
              <div className="flex gap-1.5 border-t border-[#222225] pt-2">
                <select value={clustAssignClass} onChange={(e) => setClustAssignClass(Number(e.target.value))} className="flex-1 rounded-sm border border-[#2e2e33] bg-[#111113] px-2 py-1 font-mono text-[10px]">
                  {l.classes.map((c) => <option key={c.id} value={c.id}>{c.name}</option>)}
                </select>
                <SmallBtn tone="amber" active disabled={v.selectedClusterIds.length === 0} onClick={async () => { const n = await v.assignSelectedClustersToClass(clustAssignClass); setClustAssignMsg(`Assigned ${formatNumber(n)} pts`); setTimeout(() => setClustAssignMsg(null), 3000); }}>
                  Assign ({v.selectedClusterIds.length})
                </SmallBtn>
              </div>
              {clustAssignMsg && <div className="font-mono text-[10px] text-emerald-400">{clustAssignMsg}</div>}
            </>
          )}
        </div>
      )}

      {tab === "consensus" && (
        <div className="flex-1 space-y-3 overflow-y-auto p-3 text-xs">
          <PanelSection title="Active Annotator Layer">
            <select value={l.activeAnnotatorId} onChange={(e) => void l.setActiveAnnotator(e.target.value)} className="w-full rounded-sm border border-[#2e2e33] bg-[#111113] px-2 py-1.5 font-mono text-[11px]">
              {l.annotators.map((a) => <option key={a.id} value={a.id}>{a.name} ({a.role})</option>)}
            </select>
          </PanelSection>
          {l.consensus && (
            <PanelSection title="Inter-Annotator QA" right={<SmallBtn tone="amber" onClick={() => v.setColorMode("consensus")}>View Disagreements</SmallBtn>}>
              <StatRow label="Cohen's Kappa" value={l.consensus.cohens_kappa.toFixed(3)} valueClass="text-emerald-400" />
              <StatRow label="Agreement" value={`${(l.consensus.agreement_rate * 100).toFixed(1)}%`} />
              <StatRow label="Conflicts" value={formatNumber(l.consensus.disagreement_count)} valueClass="text-amber-400" />
              <div className="space-y-1 pt-2">
                {Object.entries(l.consensus.per_class_iou).map(([name, iou]) => (
                  <div key={name} className="space-y-0.5 font-mono text-[10px]">
                    <div className="flex justify-between"><span className="text-zinc-400">{name}</span><span className="text-zinc-200">{(iou * 100).toFixed(0)}%</span></div>
                    <div className="h-1 w-full rounded-full bg-zinc-800"><div className="h-full rounded-full bg-amber-500" style={{ width: `${Math.min(100, iou * 100)}%` }} /></div>
                  </div>
                ))}
              </div>
              <div className="grid grid-cols-2 gap-1.5 pt-2">
                <SmallBtn tone="emerald" onClick={() => void l.resolveConsensus("accept_a")}>Accept {l.consensus.annotator_a?.name || "Primary"}</SmallBtn>
                <SmallBtn tone="cyan" onClick={() => void l.resolveConsensus("accept_b")}>Accept {l.consensus.annotator_b?.name || "Secondary"}</SmallBtn>
              </div>
            </PanelSection>
          )}
        </div>
      )}
    </div>
  );
}
