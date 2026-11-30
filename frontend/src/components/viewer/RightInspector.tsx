"use client";

import React, { useEffect, useState } from "react";
import {
  Activity,
  CheckCircle2,
  Cpu,
  Crosshair,
  Download,
  ExternalLink,
  GitCompare,
  Layers,
  Loader2,
  Play,
  RefreshCw,
  RotateCcw,
  Sparkles,
  Trash2,
  Users,
} from "lucide-react";

import { api, HFCatalogItem, TrainedModelDTO, WS_BASE } from "@/lib/api";
import { CLASS_BY_ID, CLASS_DEFINITIONS } from "@/lib/classes";
import { focusOnGeometry, openProfileForGeometry } from "@/lib/geometryUtils";
import { Vec3 } from "@/lib/spatial";
import {
  fitGradeStyle,
  formatCoord,
  formatError,
  formatLength,
  fromMeters,
  toMeters,
  UNIT_META,
} from "@/lib/units";
import { cn, formatNumber } from "@/lib/utils";
import { useLabelStore } from "@/stores/labelStore";
import { useViewerStore } from "@/stores/viewerStore";

type TabId = "inference" | "features" | "consensus";

export function RightInspector() {
  const [tab, setTab] = useState<TabId>("inference");
  const [models, setModels] = useState<TrainedModelDTO[]>([]);
  const [selectedModelId, setSelectedModelId] = useState<string>("active");
  const [runtime, setRuntime] = useState<"auto" | "onnx" | "pytorch">("auto");
  const [runVectorization, setRunVectorization] = useState(true);
  const [hfCatalog, setHfCatalog] = useState<HFCatalogItem[]>([]);
  const [hfInput, setHfInput] = useState("");
  const [hfLoading, setHfLoading] = useState(false);
  const [hfError, setHfError] = useState<string | null>(null);
  const [revectorizing, setRevectorizing] = useState(false);

  const activePointCloud = useViewerStore((s) => s.activePointCloud);
  const inference = useViewerStore((s) => s.inference);
  const setInferenceState = useViewerStore((s) => s.setInferenceState);
  const reloadPointCloudBinary = useViewerStore((s) => s.reloadPointCloudBinary);
  const setColorMode = useViewerStore((s) => s.setColorMode);
  const showAiGhost = useViewerStore((s) => s.showAiGhost);
  const setShowAiGhost = useViewerStore((s) => s.setShowAiGhost);
  const cadCategoryFilter = useViewerStore((s) => s.cadCategoryFilter);
  const setCadCategoryFilter = useViewerStore((s) => s.setCadCategoryFilter);
  const isolateSelectedCad = useViewerStore((s) => s.isolateSelectedCad);
  const setIsolateSelectedCad = useViewerStore((s) => s.setIsolateSelectedCad);
  const displayUnit = useViewerStore((s) => s.displayUnit);

  const geometries = useLabelStore((s) => s.geometries);
  const selectedGeometryId = useLabelStore((s) => s.selectedGeometryId);
  const selectedVertexIndex = useLabelStore((s) => s.selectedVertexIndex);
  const selectGeometry = useLabelStore((s) => s.selectGeometry);
  const setSelectedVertexIndex = useLabelStore((s) => s.setSelectedVertexIndex);
  const deleteGeometry = useLabelStore((s) => s.deleteGeometry);
  const updateGeometry = useLabelStore((s) => s.updateGeometry);
  const moveGeometryVertexLocal = useLabelStore((s) => s.moveGeometryVertexLocal);
  const moveGeometryObbLocal = useLabelStore((s) => s.moveGeometryObbLocal);
  const commitGeometryEdit = useLabelStore((s) => s.commitGeometryEdit);
  const deleteGeometryVertex = useLabelStore((s) => s.deleteGeometryVertex);
  const approveGeometry = useLabelStore((s) => s.approveGeometry);
  const revertGeometry = useLabelStore((s) => s.revertGeometry);
  const loadGeometries = useLabelStore((s) => s.loadGeometries);
  const evaluateAllFits = useLabelStore((s) => s.evaluateAllFits);
  const evaluatingFits = useLabelStore((s) => s.evaluatingFits);
  const hitlSummary = useLabelStore((s) => s.hitlSummary);
  const loadHitlSummary = useLabelStore((s) => s.loadHitlSummary);
  const syncCadToLabels = useLabelStore((s) => s.syncCadToLabels);
  const syncingLabels = useLabelStore((s) => s.syncingLabels);
  const lastSyncResult = useLabelStore((s) => s.lastSyncResult);

  const annotators = useLabelStore((s) => s.annotators);
  const activeAnnotatorId = useLabelStore((s) => s.activeAnnotatorId);
  const setActiveAnnotator = useLabelStore((s) => s.setActiveAnnotator);
  const consensus = useLabelStore((s) => s.consensus);
  const loadConsensus = useLabelStore((s) => s.loadConsensus);
  const resolveConsensus = useLabelStore((s) => s.resolveConsensus);

  const refreshModels = async (preferId?: string) => {
    const list = await api.listModels();
    const done = list.filter((m) => m.status === "completed");
    setModels(done);
    if (preferId) {
      setSelectedModelId(preferId);
      return;
    }
    const active = done.find((m) => m.is_active);
    if (active) setSelectedModelId(active.id);
    else if (done.length > 0) setSelectedModelId(done[0].id);
    else setSelectedModelId("baseline-geometric");
  };

  useEffect(() => {
    let active = true;
    api
      .listModels()
      .then((list) => {
        if (!active) return;
        const done = list.filter((m) => m.status === "completed");
        setModels(done);
        const activeModel = done.find((m) => m.is_active);
        if (activeModel) setSelectedModelId(activeModel.id);
        else if (done.length > 0) setSelectedModelId(done[0].id);
        else setSelectedModelId("baseline-geometric");
      })
      .catch(() => {});
    api
      .getHfCatalog()
      .then((res) => {
        if (active) setHfCatalog(res.models || []);
      })
      .catch(() => {});
    return () => {
      active = false;
    };
  }, []);

  const handleImportHf = async (urlOrId?: string) => {
    const target = (urlOrId ?? hfInput).trim();
    if (!target || hfLoading) return;
    setHfLoading(true);
    setHfError(null);
    try {
      const imported = await api.importHfModel({ url_or_id: target, activate: true });
      if (!urlOrId) setHfInput("");
      await refreshModels(imported.id);
    } catch (err) {
      setHfError(err instanceof Error ? err.message : String(err));
    } finally {
      setHfLoading(false);
    }
  };

  const handleRevectorize = async () => {
    if (!activePointCloud || inference.running || revectorizing) return;
    setRevectorizing(true);
    setInferenceState({
      progress: 0.5,
      stage: "Re-vectorizing CAD features...",
      logs: [...(inference.logs || []), "Running instant parallel CAD vectorization from current point labels..."],
    });
    try {
      const res = await api.revectorizePointCloud(activePointCloud.id);
      await loadGeometries(activePointCloud.id);
      setInferenceState({
        progress: 1.0,
        stage: `Re-vectorized (${res.elapsed_ms} ms)`,
        logs: [
          ...(inference.logs || []),
          `Extracted ${res.feature_count} CAD features (${res.counts?.curbs ?? 0} road/curb breaklines, ${res.counts?.obbs ?? 0} OBBs, ${res.counts?.wires ?? 0} wires, ${res.counts?.buildings ?? 0} buildings) in ${res.elapsed_ms} ms.`,
        ],
      });
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      setInferenceState({
        stage: "Re-vectorize failed",
        logs: [...(inference.logs || []), `Re-vectorize error: ${msg}`],
      });
    } finally {
      setRevectorizing(false);
    }
  };

  const handleRunInference = async () => {
    if (!activePointCloud || inference.running) return;
    setInferenceState({
      running: true,
      progress: 0.02,
      stage: "Submitting inference job...",
      scanX: activePointCloud.bounds_min[0] ?? -40,
      logs: ["Connecting to SURV.AI Inference Worker..."],
    });

    try {
      const job = await api.startInference({
        point_cloud_id: activePointCloud.id,
        model_id: selectedModelId,
        run_vectorization: runVectorization,
        runtime,
      });
      setInferenceState({ jobId: job.id });

      const finishAndSync = async () => {
        await reloadPointCloudBinary("ai");
        await loadGeometries(activePointCloud.id);
        await loadHitlSummary(activePointCloud.id);
        setColorMode("classification");
        setInferenceState({ running: false, progress: 1.0, stage: "Completed", scanX: null });
      };

      const ws = new WebSocket(`${WS_BASE}/api/inference/${job.id}/stream`);
      let finished = false;

      ws.onmessage = async (ev) => {
        const msg = JSON.parse(ev.data);
        if (msg.type === "ping") return;
        setInferenceState({
          progress: msg.progress ?? 0,
          stage: msg.stage ?? "Running",
          scanX: msg.scan_x ?? null,
          logs: msg.logs || [],
        });
        if (msg.type === "completed") {
          finished = true;
          ws.close();
          await finishAndSync();
        } else if (msg.type === "failed") {
          finished = true;
          ws.close();
          setInferenceState({ running: false, stage: `Failed: ${msg.error}` });
        }
      };

      const pollTimer = setInterval(async () => {
        if (finished) {
          clearInterval(pollTimer);
          return;
        }
        try {
          const st = await api.getInferenceStatus(job.id);
          setInferenceState({
            progress: st.progress,
            stage: st.stage,
            logs: st.logs,
          });
          if (st.status === "completed") {
            finished = true;
            clearInterval(pollTimer);
            ws.close();
            await finishAndSync();
          } else if (st.status === "failed") {
            finished = true;
            clearInterval(pollTimer);
            ws.close();
            setInferenceState({ running: false, stage: st.stage });
          }
        } catch {
          clearInterval(pollTimer);
        }
      }, 900);
    } catch (err) {
      setInferenceState({
        running: false,
        stage: `Error: ${String(err)}`,
      });
    }
  };

  const fnameBase = activePointCloud?.filename.replace(/\.(las|laz)$/i, "") || "corridor";

  return (
    <div className="flex h-full w-80 shrink-0 flex-col border-l border-[#222225] bg-[#0a0a0a] text-zinc-200">
      {/* Sharp Tab Bar */}
      <div className="grid grid-cols-3 border-b border-[#222225] bg-[#0a0a0a] font-mono text-[11px]">
        <button
          onClick={() => setTab("inference")}
          className={cn(
            "flex items-center justify-center gap-1.5 border-b-2 py-2 font-medium transition-colors",
            tab === "inference"
              ? "border-amber-600 bg-[#111113] text-amber-400"
              : "border-transparent text-zinc-500 hover:text-zinc-200"
          )}
        >
          <Cpu className="h-3.5 w-3.5" /> Inference
        </button>
        <button
          onClick={() => setTab("features")}
          className={cn(
            "flex items-center justify-center gap-1.5 border-b-2 py-2 font-medium transition-colors",
            tab === "features"
              ? "border-amber-600 bg-[#111113] text-amber-400"
              : "border-transparent text-zinc-500 hover:text-zinc-200"
          )}
        >
          <Layers className="h-3.5 w-3.5" /> CAD ({geometries.length})
        </button>
        <button
          onClick={() => {
            setTab("consensus");
            if (activePointCloud) void loadConsensus(activePointCloud.id);
          }}
          className={cn(
            "flex items-center justify-center gap-1.5 border-b-2 py-2 font-medium transition-colors",
            tab === "consensus"
              ? "border-amber-600 bg-[#111113] text-amber-400"
              : "border-transparent text-zinc-500 hover:text-zinc-200"
          )}
        >
          <GitCompare className="h-3.5 w-3.5" /> QA
        </button>
      </div>

      {/* Tab 1: Server-Side Inference */}
      {tab === "inference" && (() => {
        const selectedModel = models.find((m) => m.id === selectedModelId) || null;
        const selectedCfg = (selectedModel?.config || {}) as {
          source?: string;
          hf_repo_id?: string;
          hf_url?: string;
          dataset?: string;
          class_mapping?: Record<string, number>;
          refine_ground_surfaces?: boolean;
        };
        const isHfModel = selectedCfg.source === "huggingface";

        return (
        <div className="flex flex-1 flex-col gap-3 overflow-y-auto p-3">
          <div>
            <label className="mb-1 block font-mono text-[10px] font-semibold uppercase tracking-wider text-zinc-400">
              Model Checkpoint
            </label>
            <select
              value={selectedModelId}
              onChange={(e) => setSelectedModelId(e.target.value)}
              className="w-full rounded-sm border border-[#323238] bg-[#111113] px-2.5 py-1.5 font-mono text-[11px] text-zinc-100 outline-none focus:border-amber-600"
            >
              <option value="baseline-geometric">
                3D Geometric Pre-Classifier (DTM + Voxel PCA)
              </option>
              {models.map((m) => {
                const mCfg = (m.config || {}) as { source?: string };
                const mHf = mCfg.source === "huggingface";
                return (
                  <option key={m.id} value={m.id}>
                    {m.name} ({m.architecture} • mIoU {((m.metrics?.miou || 0) * 100).toFixed(1)}%)
                    {mHf ? " [HF]" : m.onnx_path ? " [ONNX]" : ""}
                    {m.is_active ? " ★" : ""}
                  </option>
                );
              })}
            </select>
          </div>

          {/* Rapid Paste Hugging Face Model */}
          <div className="rounded-sm border border-[#222225] bg-[#111113] p-2.5">
            <div className="mb-1.5 flex items-center justify-between font-mono text-[10px] font-semibold uppercase tracking-wider text-amber-400">
              <span className="flex items-center gap-1">
                <Sparkles className="h-3 w-3" /> Load HF Model (No Recompile)
              </span>
            </div>
            <div className="flex gap-1.5">
              <input
                type="text"
                value={hfInput}
                onChange={(e) => {
                  setHfInput(e.target.value);
                  if (hfError) setHfError(null);
                }}
                onKeyDown={(e) => {
                  if (e.key === "Enter") {
                    e.preventDefault();
                    void handleImportHf();
                  }
                }}
                placeholder="Paste HF URL or repo (e.g. torch-pointcloud/kpfcnn.toronto3d.open3d)"
                className="min-w-0 flex-1 rounded-sm border border-[#323238] bg-black px-2 py-1 font-mono text-[10px] text-zinc-100 placeholder:text-zinc-600 outline-none focus:border-amber-600"
              />
              <button
                onClick={() => void handleImportHf()}
                disabled={hfLoading || !hfInput.trim()}
                className="flex shrink-0 items-center gap-1 rounded-sm border border-amber-600/50 bg-amber-600/20 px-2.5 py-1 font-mono text-[10px] font-semibold text-amber-300 hover:bg-amber-600/30 disabled:opacity-40"
              >
                {hfLoading ? <Loader2 className="h-3 w-3 animate-spin" /> : "Load"}
              </button>
            </div>
            {hfError && (
              <div className="mt-1.5 rounded-sm border border-rose-500/40 bg-rose-950/40 px-2 py-1 font-mono text-[10px] text-rose-300">
                {hfError}
              </div>
            )}
            {hfCatalog.length > 0 && (
              <div className="mt-2 flex flex-wrap gap-1">
                {hfCatalog.map((item) => (
                  <button
                    key={item.repo_id}
                    onClick={() => void handleImportHf(item.repo_id)}
                    disabled={hfLoading}
                    title={`${item.repo_id} — ${item.notes}`}
                    className="rounded-sm border border-[#2c2c32] bg-black px-1.5 py-0.5 font-mono text-[9px] text-zinc-300 hover:border-amber-600/60 hover:text-amber-300 disabled:opacity-40"
                  >
                    {item.label}
                  </button>
                ))}
              </div>
            )}
          </div>

          {isHfModel && selectedModel && (
            <div className="rounded-sm border border-cyan-500/30 bg-[#0d1418] p-2.5 font-mono text-[10px]">
              <div className="flex items-center justify-between gap-2">
                <a
                  href={selectedCfg.hf_url || `https://huggingface.co/${selectedCfg.hf_repo_id}`}
                  target="_blank"
                  rel="noreferrer"
                  className="flex min-w-0 items-center gap-1 truncate font-semibold text-cyan-300 hover:underline"
                >
                  <span className="truncate">{selectedCfg.hf_repo_id}</span>
                  <ExternalLink className="h-2.5 w-2.5 shrink-0" />
                </a>
                <button
                  onClick={async () => {
                    await api.deleteModel(selectedModel.id);
                    await refreshModels();
                  }}
                  title="Remove HF model from registry"
                  className="rounded-sm border border-[#2c2c32] p-1 text-zinc-400 hover:border-rose-500/50 hover:text-rose-400"
                >
                  <Trash2 className="h-3 w-3" />
                </button>
              </div>
              <div className="mt-1 text-[9px] text-zinc-400">
                Dataset: <span className="text-zinc-200">{selectedCfg.dataset}</span>
                {selectedCfg.refine_ground_surfaces ? " • Road/Curb/Sidewalk ground split ON" : ""}
              </div>
              {selectedCfg.class_mapping && (
                <div className="mt-1.5 flex flex-wrap gap-1">
                  {Object.entries(selectedCfg.class_mapping).map(([srcCls, tgtId]) => {
                    const cls = CLASS_BY_ID[tgtId] || CLASS_BY_ID[0];
                    return (
                      <span
                        key={srcCls}
                        className="inline-flex items-center gap-1 rounded-sm border border-[#262b30] bg-black/70 px-1.5 py-0.5 text-[9px] text-zinc-300"
                      >
                        <span
                          className="h-1.5 w-1.5 rounded-full"
                          style={{ backgroundColor: cls.hexColor }}
                        />
                        {srcCls} → {cls.name}
                      </span>
                    );
                  })}
                </div>
              )}
            </div>
          )}

          <div>
            <label className="mb-1 block font-mono text-[10px] font-semibold uppercase tracking-wider text-zinc-400">
              Execution Runtime
            </label>
            {isHfModel ? (
              <div className="flex items-center justify-between rounded-sm border border-[#323238] bg-[#111113] px-2.5 py-1.5 font-mono text-[11px] text-cyan-300">
                <span>PyTorch CUDA • torch-pointcloud</span>
                <span className="text-[9px] text-zinc-400">Sphere Voting</span>
              </div>
            ) : (
              <select
                value={runtime}
                onChange={(e) => setRuntime(e.target.value as "auto" | "onnx" | "pytorch")}
                className="w-full rounded-sm border border-[#323238] bg-[#111113] px-2.5 py-1.5 font-mono text-[11px] text-zinc-100 outline-none focus:border-amber-600"
              >
                <option value="auto">Auto (Prefer ONNX Runtime)</option>
                <option value="onnx">ONNX Runtime (No PyTorch)</option>
                <option value="pytorch">PyTorch Eager</option>
              </select>
            )}
          </div>

          <label className="flex cursor-pointer items-center justify-between rounded-sm border border-[#222225] bg-[#111113] px-2.5 py-2 text-xs text-zinc-300">
            <span>Auto-Vectorize CAD Features</span>
            <input
              type="checkbox"
              checked={runVectorization}
              onChange={(e) => setRunVectorization(e.target.checked)}
              className="accent-amber-600"
            />
          </label>

          <div className="flex gap-1.5">
            <button
              onClick={handleRunInference}
              disabled={!activePointCloud || inference.running || revectorizing}
              className="flex flex-1 items-center justify-center gap-2 rounded-sm bg-amber-600 px-3 py-2 font-mono text-xs font-semibold text-black transition-colors hover:bg-amber-500 disabled:opacity-50"
            >
              <Play className="h-3.5 w-3.5 fill-current" />
              {inference.running ? "Running..." : "Run Inference"}
            </button>
            <button
              onClick={handleRevectorize}
              disabled={!activePointCloud || inference.running || revectorizing}
              title="Re-run CAD feature vectorizers in <1s from current point labels without re-running GPU inference"
              className="flex items-center justify-center gap-1.5 rounded-sm border border-[#2c2c32] bg-[#16161a] px-2.5 py-2 font-mono text-[11px] font-medium text-cyan-300 transition-colors hover:border-cyan-500/50 hover:bg-cyan-950/30 disabled:opacity-50"
            >
              {revectorizing ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
              ) : (
                <RefreshCw className="h-3.5 w-3.5" />
              )}
              <span>Re-Vectorize (&lt;1s)</span>
            </button>
          </div>

          {/* Progress */}
          <div className="rounded-sm border border-[#222225] bg-[#111113] p-2.5">
            <div className="mb-1.5 flex items-center justify-between font-mono text-[11px]">
              <span className="flex items-center gap-1.5 text-zinc-300">
                <Cpu className="h-3.5 w-3.5 text-amber-500" />
                <span className="truncate">{inference.stage}</span>
              </span>
              <span className="tabular-nums text-amber-400">
                {Math.round(inference.progress * 100)}%
              </span>
            </div>
            <div className="h-1.5 w-full overflow-hidden rounded-sm bg-black">
              <div
                className="h-full bg-amber-600 transition-all duration-300"
                style={{ width: `${Math.round(inference.progress * 100)}%` }}
              />
            </div>
          </div>

          {/* Terminal Stream */}
          <div className="flex flex-1 flex-col overflow-hidden rounded-sm border border-[#222225] bg-black">
            <div className="border-b border-[#222225] bg-[#111113] px-2.5 py-1 font-mono text-[10px] uppercase tracking-wider text-zinc-500">
              Pipeline Log
            </div>
            <div className="flex-1 space-y-1 overflow-y-auto p-2.5 font-mono text-[11px] leading-relaxed text-zinc-300">
              {inference.logs.length === 0 ? (
                <div className="text-zinc-600">Idle. Select a trained checkpoint or run inference.</div>
              ) : (
                inference.logs.map((l, idx) => (
                  <div key={idx} className="break-words">
                    <span className="text-amber-600">&gt; </span>
                    {l}
                  </div>
                ))
              )}
            </div>
          </div>
        </div>
        );
      })()}

      {/* Tab 2: CAD Features, HITL Review & Export */}
      {tab === "features" && (() => {
        const selectedGeom = geometries.find((g) => g.id === selectedGeometryId) || null;
        const selectedVerts = selectedGeom?.geometry.vertices || [];
        const vIdx =
          selectedVertexIndex !== null && selectedVertexIndex < selectedVerts.length
            ? selectedVertexIndex
            : 0;
        const activeVert = selectedVerts[vIdx];
        const hitlMetrics = (selectedGeom?.attributes?.hitl || {}) as {
          mean_vertex_shift_m?: number;
          center_shift_m?: number;
        };
        const selectedFit = selectedGeom?.attributes?.fit;
        const selectedGrade = fitGradeStyle(selectedFit?.quality_grade);
        const unitShort = UNIT_META[displayUnit].short;

        return (
          <div className="flex flex-1 flex-col overflow-hidden">
            {/* HITL Summary & CAD->Training Label Sync */}
            <div className="space-y-2 border-b border-[#222225] bg-[#111113] p-2.5">
              <div className="flex items-center justify-between font-mono text-[10px] font-semibold uppercase tracking-wider text-zinc-400">
                <span>HITL Tracking</span>
                <label className="flex cursor-pointer items-center gap-1 font-normal normal-case text-zinc-300">
                  <input
                    type="checkbox"
                    checked={showAiGhost}
                    onChange={(e) => setShowAiGhost(e.target.checked)}
                    className="accent-amber-600"
                  />
                  AI Ghost
                </label>
              </div>
              <div className="grid grid-cols-4 gap-1 text-center font-mono text-[10px] tabular-nums">
                <div className="rounded-sm border border-[#222225] bg-[#0a0a0a] py-1">
                  <div className="text-zinc-500">Wait</div>
                  <div className="font-bold text-zinc-200">{hitlSummary?.unreviewed ?? 0}</div>
                </div>
                <div className="rounded-sm border border-[#222225] bg-[#0a0a0a] py-1">
                  <div className="text-zinc-500">Edit</div>
                  <div className="font-bold text-amber-400">{hitlSummary?.corrected ?? 0}</div>
                </div>
                <div className="rounded-sm border border-[#222225] bg-[#0a0a0a] py-1">
                  <div className="text-zinc-500">OK</div>
                  <div className="font-bold text-emerald-400">{hitlSummary?.approved ?? 0}</div>
                </div>
                <div className="rounded-sm border border-[#222225] bg-[#0a0a0a] py-1">
                  <div className="text-zinc-500">Δ Avg</div>
                  <div className="truncate px-0.5 font-bold text-zinc-200">
                    {formatError(hitlSummary?.mean_shift_m ?? 0, displayUnit)}
                  </div>
                </div>
              </div>

              <button
                onClick={() => void syncCadToLabels()}
                disabled={!activePointCloud || syncingLabels || geometries.length === 0}
                className="flex w-full items-center justify-center gap-1.5 rounded-sm border border-[#323238] bg-[#18181b] py-1.5 font-mono text-[11px] font-semibold text-zinc-100 hover:border-amber-600/60 hover:text-amber-400 disabled:opacity-40"
              >
                <RefreshCw className={cn("h-3 w-3", syncingLabels && "animate-spin")} />
                {syncingLabels ? "Projecting CAD..." : "Sync CAD → Training Labels"}
              </button>
              {lastSyncResult && (
                <div className="font-mono text-[10px] text-emerald-400">
                  Synced {lastSyncResult.geometries_synced} features →{" "}
                  {formatNumber(lastSyncResult.updated_points)} point labels updated.
                </div>
              )}
            </div>

            {/* Selected Feature Precision Editor */}
            {selectedGeom && (
              <div className="max-h-[48%] space-y-2 overflow-y-auto border-b border-[#222225] bg-[#0d0d0f] p-2.5 text-xs">
                <div className="flex items-center justify-between gap-2">
                  <span className="truncate font-semibold text-zinc-100">{selectedGeom.label}</span>
                  <div className="flex items-center gap-1">
                    <button
                      onClick={() => focusOnGeometry(selectedGeom)}
                      title="Focus camera (F)"
                      className="rounded-sm border border-[#2e2e33] bg-[#141416] p-1 text-zinc-300 hover:border-amber-600 hover:text-amber-400"
                    >
                      <Crosshair className="h-3 w-3" />
                    </button>
                    <button
                      onClick={() => openProfileForGeometry(selectedGeom)}
                      title="Open 2D Elevation Profile"
                      className="rounded-sm border border-[#2e2e33] bg-[#141416] p-1 text-amber-400 hover:border-amber-600"
                    >
                      <Activity className="h-3 w-3" />
                    </button>
                    <span
                      className={cn(
                        "rounded-sm px-1.5 py-0.5 font-mono text-[9px] uppercase",
                        selectedGeom.review_status === "approved"
                          ? "bg-emerald-500/15 text-emerald-400"
                          : selectedGeom.review_status === "corrected"
                          ? "bg-amber-600/20 text-amber-400"
                          : "bg-[#18181b] text-zinc-400"
                      )}
                    >
                      {selectedGeom.review_status}
                    </span>
                  </div>
                </div>

                <div className="flex items-center gap-1.5">
                  <select
                    value={selectedGeom.class_id}
                    onChange={(e) =>
                      void updateGeometry(selectedGeom.id, { class_id: Number(e.target.value) })
                    }
                    className="flex-1 rounded-sm border border-[#323238] bg-[#111113] px-2 py-1 font-mono text-[11px] text-zinc-200"
                  >
                    {CLASS_DEFINITIONS.map((c) => (
                      <option key={c.id} value={c.id}>
                        {c.name}
                      </option>
                    ))}
                  </select>
                  <button
                    onClick={() => void approveGeometry(selectedGeom.id)}
                    title="Approve feature"
                    className="flex items-center gap-1 rounded-sm border border-emerald-600/50 bg-emerald-600/15 px-2 py-1 font-mono text-[10px] text-emerald-300 hover:bg-emerald-600/25"
                  >
                    <CheckCircle2 className="h-3 w-3" /> OK
                  </button>
                  {selectedGeom.review_status === "corrected" && (
                    <button
                      onClick={() => void revertGeometry(selectedGeom.id)}
                      title="Revert to original AI geometry"
                      className="flex items-center gap-1 rounded-sm border border-rose-500/50 bg-rose-500/15 px-2 py-1 text-[10px] text-rose-300 hover:bg-rose-500/25"
                    >
                      <RotateCcw className="h-3 w-3" />
                    </button>
                  )}
                </div>

                {selectedGeom.edit_count > 0 && (
                  <div className="font-mono text-[10px] text-amber-400">
                    Edits: {selectedGeom.edit_count} • Mean shift:{" "}
                    {formatError(
                      (hitlMetrics.mean_vertex_shift_m ?? hitlMetrics.center_shift_m) || 0,
                      displayUnit
                    )}
                  </div>
                )}

                {selectedFit && (
                  <div className="space-y-1.5 rounded-sm border border-[#222225] bg-[#111113] p-2 font-mono text-[10px] tabular-nums">
                    <div className="flex items-center justify-between">
                      <span className="text-[9px] uppercase tracking-wider text-zinc-400">
                        Fit Accuracy ({selectedFit.fit_model.replace(/_/g, " ")})
                      </span>
                      <span className={cn("rounded-sm border px-1.5 py-0.5 text-[9px] font-semibold", selectedGrade.badgeClass)}>
                        {selectedGrade.label}
                      </span>
                    </div>
                    <div className="grid grid-cols-3 gap-1">
                      <div className="rounded-sm bg-[#0a0a0a] px-1.5 py-1">
                        <div className="text-[9px] text-zinc-500">RMSE 3D</div>
                        <div className={cn("font-semibold", selectedGrade.textClass)}>
                          ±{formatError(selectedFit.rmse_3d_m, displayUnit)}
                        </div>
                      </div>
                      <div className="rounded-sm bg-[#0a0a0a] px-1.5 py-1">
                        <div className="text-[9px] text-zinc-500">RMSE XY</div>
                        <div className="text-zinc-200">{formatError(selectedFit.rmse_xy_m, displayUnit)}</div>
                      </div>
                      <div className="rounded-sm bg-[#0a0a0a] px-1.5 py-1">
                        <div className="text-[9px] text-zinc-500">RMSE Z</div>
                        <div className="text-zinc-200">{formatError(selectedFit.rmse_z_m, displayUnit)}</div>
                      </div>
                      <div className="rounded-sm bg-[#0a0a0a] px-1.5 py-1">
                        <div className="text-[9px] text-zinc-500">P95 Err</div>
                        <div className="text-zinc-200">{formatError(selectedFit.p95_err_m, displayUnit)}</div>
                      </div>
                      <div className="rounded-sm bg-[#0a0a0a] px-1.5 py-1">
                        <div className="text-[9px] text-zinc-500">Max Err</div>
                        <div className="text-zinc-200">{formatError(selectedFit.max_err_m, displayUnit)}</div>
                      </div>
                      <div className="rounded-sm bg-[#0a0a0a] px-1.5 py-1">
                        <div className="text-[9px] text-zinc-500">
                          {typeof selectedFit.r_squared === "number" ? "R²" : "Inliers"}
                        </div>
                        <div className="text-zinc-200">
                          {typeof selectedFit.r_squared === "number"
                            ? selectedFit.r_squared.toFixed(4)
                            : `${(selectedFit.inlier_ratio * 100).toFixed(0)}%`}
                        </div>
                      </div>
                    </div>
                    <div className="flex items-center justify-between text-[9px] text-zinc-500">
                      <span>
                        Inliers ≤ {formatError(selectedFit.inlier_tol_m, displayUnit)}:{" "}
                        <span className="text-zinc-300">{(selectedFit.inlier_ratio * 100).toFixed(1)}%</span>
                      </span>
                      <span>{formatNumber(selectedFit.support_points)} pts</span>
                    </div>

                    {selectedFit.segment_errors && selectedFit.segment_errors.length > 1 && (
                      <div className="max-h-24 space-y-0.5 overflow-y-auto border-t border-[#222225] pt-1">
                        {selectedFit.segment_errors.map((seg) => (
                          <button
                            key={seg.seg_index}
                            type="button"
                            onClick={() => setSelectedVertexIndex(seg.seg_index)}
                            className="flex w-full items-center justify-between rounded-sm px-1 py-0.5 text-left text-[9px] text-zinc-400 hover:bg-[#18181b] hover:text-zinc-200"
                          >
                            <span>
                              S{seg.seg_index + 1} ({formatLength(seg.length_m, displayUnit, 1)})
                            </span>
                            <span>
                              ±{formatError(seg.rmse_3d_m, displayUnit)} • max{" "}
                              {formatError(seg.max_err_m, displayUnit)}
                            </span>
                          </button>
                        ))}
                      </div>
                    )}
                  </div>
                )}

                {(selectedGeom.annotation_type === "polyline" ||
                  selectedGeom.annotation_type === "polygon") &&
                  selectedVerts.length > 0 && (
                    <div className="space-y-1.5">
                      <div className="flex flex-wrap gap-1">
                        {selectedVerts.map((_, i) => (
                          <button
                            key={i}
                            onClick={() => setSelectedVertexIndex(i)}
                            className={cn(
                              "rounded-sm px-1.5 py-0.5 font-mono text-[10px]",
                              vIdx === i
                                ? "bg-amber-600/25 text-amber-400 ring-1 ring-amber-600"
                                : "bg-[#18181b] text-zinc-400 hover:text-zinc-200"
                            )}
                          >
                            V{i}
                          </button>
                        ))}
                      </div>
                      {activeVert && (
                        <div className="grid grid-cols-3 gap-1 font-mono text-[10px] tabular-nums">
                          {(["X", "Y", "Z"] as const).map((axis, axIdx) => (
                            <label key={axis} className="space-y-0.5">
                              <span className="text-zinc-500">
                                {axis} ({unitShort})
                              </span>
                              <input
                                type="number"
                                step={displayUnit === "m" ? 0.05 : 0.1}
                                value={Number(formatCoord(activeVert[axIdx], displayUnit, 3))}
                                onChange={(e) => {
                                  const val = parseFloat(e.target.value);
                                  if (Number.isNaN(val)) return;
                                  const next: Vec3 = [...activeVert] as Vec3;
                                  next[axIdx] = Math.round(toMeters(val, displayUnit) * 10000) / 10000;
                                  moveGeometryVertexLocal(selectedGeom.id, vIdx, next);
                                }}
                                onBlur={() => void commitGeometryEdit(selectedGeom.id)}
                                className="w-full rounded-sm border border-[#323238] bg-[#111113] px-1.5 py-1 text-zinc-100"
                              />
                            </label>
                          ))}
                        </div>
                      )}
                      <div className="flex justify-between gap-1.5 pt-0.5">
                        <button
                          onClick={() => void syncCadToLabels([selectedGeom.id])}
                          className="flex-1 rounded-sm border border-[#323238] bg-[#141416] py-1 font-mono text-[10px] text-zinc-200 hover:border-amber-600/60 hover:text-amber-400"
                        >
                          Sync Feature
                        </button>
                        <button
                          onClick={() => void deleteGeometryVertex(selectedGeom.id, vIdx)}
                          disabled={
                            selectedVerts.length <=
                            (selectedGeom.annotation_type === "polygon" ? 3 : 2)
                          }
                          className="rounded-sm border border-[#323238] bg-[#141416] px-2 py-1 font-mono text-[10px] text-rose-400 hover:bg-[#1f1f23] disabled:opacity-40"
                        >
                          Del V{vIdx}
                        </button>
                      </div>
                    </div>
                  )}

                {selectedGeom.annotation_type === "obb" &&
                  selectedGeom.geometry.center &&
                  selectedGeom.geometry.size && (
                    <div className="space-y-1.5 font-mono text-[10px] tabular-nums">
                      <div className="grid grid-cols-3 gap-1">
                        {(["CX", "CY", "CZ"] as const).map((lbl, idx) => (
                          <label key={lbl} className="space-y-0.5">
                            <span className="text-zinc-500">
                              {lbl} ({unitShort})
                            </span>
                            <input
                              type="number"
                              step={displayUnit === "m" ? 0.05 : 0.1}
                              value={Number(formatCoord(selectedGeom.geometry.center![idx] || 0, displayUnit, 3))}
                              onChange={(e) => {
                                const val = parseFloat(e.target.value);
                                if (Number.isNaN(val)) return;
                                const nextC = [...selectedGeom.geometry.center!] as Vec3;
                                nextC[idx] = Math.round(toMeters(val, displayUnit) * 10000) / 10000;
                                moveGeometryObbLocal(selectedGeom.id, { center: nextC });
                              }}
                              onBlur={() => void commitGeometryEdit(selectedGeom.id)}
                              className="w-full rounded-sm border border-[#323238] bg-[#111113] px-1.5 py-1 text-zinc-100"
                            />
                          </label>
                        ))}
                      </div>
                      <div className="grid grid-cols-4 gap-1">
                        {(["L", "W", "H"] as const).map((lbl, idx) => (
                          <label key={lbl} className="space-y-0.5">
                            <span className="text-zinc-500">
                              {lbl} ({unitShort})
                            </span>
                            <input
                              type="number"
                              step={displayUnit === "m" ? 0.05 : 0.1}
                              value={Number(fromMeters(selectedGeom.geometry.size![idx] || 1, displayUnit).toFixed(2))}
                              onChange={(e) => {
                                const val = parseFloat(e.target.value);
                                if (Number.isNaN(val)) return;
                                const meters = Math.max(0.1, toMeters(val, displayUnit));
                                const nextS = [...selectedGeom.geometry.size!] as Vec3;
                                nextS[idx] = Math.round(meters * 1000) / 1000;
                                moveGeometryObbLocal(selectedGeom.id, { size: nextS });
                              }}
                              onBlur={() => void commitGeometryEdit(selectedGeom.id)}
                              className="w-full rounded-sm border border-[#323238] bg-[#111113] px-1.5 py-1 text-zinc-100"
                            />
                          </label>
                        ))}
                        <label className="space-y-0.5">
                          <span className="text-zinc-500">Yaw°</span>
                          <input
                            type="number"
                            step={2}
                            value={Math.round(((selectedGeom.geometry.yaw || 0) * 180) / Math.PI)}
                            onChange={(e) => {
                              const deg = parseFloat(e.target.value) || 0;
                              moveGeometryObbLocal(selectedGeom.id, {
                                yaw: (deg * Math.PI) / 180,
                              });
                            }}
                            onBlur={() => void commitGeometryEdit(selectedGeom.id)}
                            className="w-full rounded-sm border border-[#323238] bg-[#111113] px-1.5 py-1 text-zinc-100"
                          />
                        </label>
                      </div>
                    </div>
                  )}
              </div>
            )}

            {/* Category Filter & Isolate Bar */}
            <div className="flex flex-wrap items-center gap-1 border-b border-[#222225] px-2.5 py-1.5">
              {[
                { id: "all" as const, label: "All" },
                { id: 3, label: "Curb" },
                { id: 8, label: "Wire" },
                { id: 7, label: "Pole" },
                { id: 5, label: "Bldg" },
                { id: 9, label: "Sign" },
                { id: 10, label: "Veh" },
              ].map((cat) => (
                <button
                  key={String(cat.id)}
                  onClick={() => setCadCategoryFilter(cat.id)}
                  className={cn(
                    "rounded-sm px-1.5 py-0.5 font-mono text-[10px]",
                    cadCategoryFilter === cat.id
                      ? "bg-amber-600/20 text-amber-400 ring-1 ring-amber-600/50"
                      : "bg-[#141416] text-zinc-400 hover:text-zinc-200"
                  )}
                >
                  {cat.label}
                </button>
              ))}
              <button
                onClick={() => void evaluateAllFits()}
                disabled={evaluatingFits || geometries.length === 0}
                title="Recompute fit RMSE against point cloud for all CAD features"
                className="ml-auto rounded-sm bg-[#141416] px-1.5 py-0.5 font-mono text-[10px] text-zinc-300 hover:text-amber-400 disabled:opacity-35"
              >
                {evaluatingFits ? "..." : "Fit"}
              </button>
              <button
                onClick={() => setIsolateSelectedCad(!isolateSelectedCad)}
                disabled={!selectedGeometryId}
                title="Hide all other CAD features except selected"
                className={cn(
                  "rounded-sm px-1.5 py-0.5 font-mono text-[10px] disabled:opacity-35",
                  isolateSelectedCad
                    ? "bg-amber-600 font-semibold text-black"
                    : "bg-[#141416] text-zinc-400 hover:text-zinc-200"
                )}
              >
                Isolate
              </button>
            </div>

            {/* CAD Feature List */}
            <div className="flex-1 space-y-1 overflow-y-auto p-2">
              {geometries.length === 0 ? (
                <div className="rounded-sm border border-dashed border-[#222225] p-4 text-center text-xs text-zinc-500">
                  No vector features yet. Trace features or run a trained CNN.
                </div>
              ) : (
                geometries
                  .filter((g) => cadCategoryFilter === "all" || g.class_id === cadCategoryFilter)
                  .map((g) => {
                    const cls = CLASS_BY_ID[g.class_id];
                    const selected = selectedGeometryId === g.id;
                    const gFit = g.attributes?.fit;
                    const gGrade = fitGradeStyle(gFit?.quality_grade);
                    return (
                      <div
                        key={g.id}
                        onClick={() => selectGeometry(g.id)}
                        className={cn(
                          "flex cursor-pointer items-center justify-between rounded-sm border px-2 py-1.5 text-xs transition-colors",
                          selected
                            ? "border-amber-600/70 bg-amber-600/15"
                            : "border-[#1c1c1f] bg-[#111113] hover:border-[#323238]"
                        )}
                      >
                        <div className="min-w-0">
                          <div className="flex items-center gap-2">
                            <span
                              className="h-2 w-2 shrink-0 rounded-[1px]"
                              style={{ backgroundColor: cls?.hexColor || "#d97706" }}
                            />
                            <span className="truncate text-[11px] font-medium text-zinc-100">{g.label}</span>
                          </div>
                          <div className="mt-0.5 flex flex-wrap items-center gap-1.5 font-mono text-[10px] text-zinc-500">
                            <span>{g.annotation_type.toUpperCase()}</span>
                            <span>•</span>
                            <span
                              className={
                                g.review_status === "approved"
                                  ? "text-emerald-400"
                                  : g.review_status === "corrected"
                                  ? "text-amber-400"
                                  : "text-zinc-500"
                              }
                            >
                              {g.review_status}
                            </span>
                            {gFit && gFit.support_points > 0 && (
                              <>
                                <span>•</span>
                                <span className={cn("tabular-nums", gGrade.textClass)}>
                                  ±{formatError(gFit.rmse_3d_m, displayUnit)}
                                </span>
                              </>
                            )}
                          </div>
                        </div>
                        <div className="flex items-center gap-0.5">
                          <button
                            onClick={(e) => {
                              e.stopPropagation();
                              selectGeometry(g.id);
                              focusOnGeometry(g);
                            }}
                            title="Focus camera"
                            className="rounded-sm p-1 text-zinc-500 hover:bg-[#1f1f23] hover:text-zinc-100"
                          >
                            <Crosshair className="h-3.5 w-3.5" />
                          </button>
                          <button
                            onClick={(e) => {
                              e.stopPropagation();
                              selectGeometry(g.id);
                              openProfileForGeometry(g);
                            }}
                            title="2D Elevation Profile"
                            className="rounded-sm p-1 text-zinc-500 hover:bg-[#1f1f23] hover:text-amber-400"
                          >
                            <Activity className="h-3.5 w-3.5" />
                          </button>
                          <button
                            onClick={(e) => {
                              e.stopPropagation();
                              void deleteGeometry(g.id);
                            }}
                            className="rounded-sm p-1 text-zinc-500 hover:bg-[#1f1f23] hover:text-rose-400"
                          >
                            <Trash2 className="h-3.5 w-3.5" />
                          </button>
                        </div>
                      </div>
                    );
                  })
              )}
            </div>

            <div className="space-y-1.5 border-t border-[#222225] p-2.5">
              <div className="flex items-center justify-between font-mono text-[10px] font-semibold uppercase tracking-wider text-zinc-500">
                <span>Exports</span>
                <span className="text-amber-500">{UNIT_META[displayUnit].label}</span>
              </div>
              <div className="grid grid-cols-2 gap-1.5">
                <button
                  onClick={() =>
                    activePointCloud &&
                    void api.downloadExport(
                      activePointCloud.id,
                      "dxf",
                      activeAnnotatorId,
                      fnameBase,
                      displayUnit
                    )
                  }
                  className="flex items-center justify-center gap-1.5 rounded-sm bg-amber-600 py-1.5 font-mono text-[11px] font-semibold text-black hover:bg-amber-500"
                >
                  <Download className="h-3.5 w-3.5" /> DXF ({unitShort})
                </button>
                <button
                  onClick={() =>
                    activePointCloud &&
                    void api.downloadExport(
                      activePointCloud.id,
                      "geojson",
                      activeAnnotatorId,
                      fnameBase,
                      displayUnit
                    )
                  }
                  className="flex items-center justify-center gap-1.5 rounded-sm border border-[#323238] bg-[#141416] py-1.5 font-mono text-[11px] text-zinc-200 hover:bg-[#1f1f23]"
                >
                  <Download className="h-3.5 w-3.5" /> GeoJSON
                </button>
                <button
                  onClick={() =>
                    activePointCloud &&
                    void api.downloadExport(
                      activePointCloud.id,
                      "las",
                      activeAnnotatorId,
                      fnameBase,
                      displayUnit
                    )
                  }
                  className="flex items-center justify-center gap-1.5 rounded-sm border border-[#323238] bg-[#141416] py-1.5 font-mono text-[11px] text-zinc-200 hover:bg-[#1f1f23]"
                >
                  <Download className="h-3.5 w-3.5" /> LAS 1.4
                </button>
                <button
                  onClick={() =>
                    activePointCloud &&
                    void api.downloadExport(
                      activePointCloud.id,
                      "hitl-corrections",
                      activeAnnotatorId,
                      fnameBase
                    )
                  }
                  className="flex items-center justify-center gap-1.5 rounded-sm border border-[#323238] bg-[#141416] py-1.5 font-mono text-[11px] text-amber-400 hover:bg-[#1f1f23]"
                >
                  <Download className="h-3.5 w-3.5" /> HITL JSON
                </button>
              </div>
            </div>
          </div>
        );
      })()}

      {/* Tab 3: Multi-Annotator Consensus */}
      {tab === "consensus" && (
        <div className="flex flex-1 flex-col gap-3 overflow-y-auto p-3">
          <div>
            <label className="mb-1 flex items-center gap-1.5 font-mono text-[10px] font-semibold uppercase tracking-wider text-zinc-400">
              <Users className="h-3.5 w-3.5 text-amber-500" /> Active Annotator Layer
            </label>
            <select
              value={activeAnnotatorId}
              onChange={(e) => void setActiveAnnotator(e.target.value)}
              className="w-full rounded-sm border border-[#323238] bg-[#111113] px-2.5 py-1.5 font-mono text-[11px] text-zinc-100 outline-none focus:border-amber-600"
            >
              {annotators.map((a) => (
                <option key={a.id} value={a.id}>
                  {a.name} ({a.role})
                </option>
              ))}
              <option value="ai">Model Predictions Layer</option>
            </select>
          </div>

          {consensus && (
            <div className="space-y-3">
              <div className="grid grid-cols-2 gap-1.5">
                <div className="rounded-sm border border-[#222225] bg-[#111113] p-2.5">
                  <div className="font-mono text-[10px] uppercase text-zinc-500">Cohen&apos;s Kappa</div>
                  <div className="mt-0.5 font-mono text-base font-bold tabular-nums text-zinc-100">
                    {consensus.cohens_kappa.toFixed(3)}
                  </div>
                </div>
                <div className="rounded-sm border border-[#222225] bg-[#111113] p-2.5">
                  <div className="font-mono text-[10px] uppercase text-zinc-500">Agreement</div>
                  <div className="mt-0.5 font-mono text-base font-bold tabular-nums text-emerald-400">
                    {(consensus.agreement_rate * 100).toFixed(1)}%
                  </div>
                </div>
              </div>

              <div className="rounded-sm border border-[#222225] bg-[#111113] p-2.5 text-xs">
                <div className="flex justify-between font-mono text-[11px] text-zinc-400">
                  <span>Conflicts:</span>
                  <span className="tabular-nums text-rose-400">
                    {formatNumber(consensus.disagreement_count)} pts
                  </span>
                </div>
                <button
                  onClick={() => setColorMode("consensus")}
                  className="mt-2 w-full rounded-sm border border-[#323238] bg-[#18181b] py-1.5 font-mono text-[11px] font-medium text-rose-300 hover:border-rose-500/50"
                >
                  Show Disagreements in 3D
                </button>
              </div>

              <div className="space-y-1.5">
                <div className="font-mono text-[10px] font-semibold uppercase tracking-wider text-zinc-500">
                  Per-Class Agreement IoU
                </div>
                {Object.entries(consensus.per_class_iou).map(([name, iou]) => (
                  <div key={name} className="space-y-0.5 font-mono text-[10px]">
                    <div className="flex justify-between">
                      <span className="text-zinc-300">{name}</span>
                      <span className="tabular-nums text-amber-400">{(iou * 100).toFixed(1)}%</span>
                    </div>
                    <div className="h-1 overflow-hidden rounded-sm bg-[#18181b]">
                      <div
                        className="h-full bg-amber-600"
                        style={{ width: `${Math.round(iou * 100)}%` }}
                      />
                    </div>
                  </div>
                ))}
              </div>

              <div className="space-y-1.5 border-t border-[#222225] pt-2.5">
                <div className="font-mono text-[10px] font-semibold uppercase tracking-wider text-zinc-500">
                  Resolve Conflicts
                </div>
                <div className="grid grid-cols-2 gap-1.5">
                  <button
                    onClick={() => void resolveConsensus("accept_a")}
                    className="rounded-sm border border-[#323238] bg-[#141416] py-1.5 font-mono text-[10px] text-zinc-200 hover:border-amber-600/60"
                  >
                    Accept Primary
                  </button>
                  <button
                    onClick={() => void resolveConsensus("accept_b")}
                    className="rounded-sm border border-[#323238] bg-[#141416] py-1.5 font-mono text-[10px] text-zinc-200 hover:border-amber-600/60"
                  >
                    Accept Secondary
                  </button>
                </div>
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
