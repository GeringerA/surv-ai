"use client";

import React, { useEffect, useState } from "react";
import dynamic from "next/dynamic";
import { FolderOpen, Plus, RefreshCw, Upload, X } from "lucide-react";

import { ClassPalette } from "@/components/labeling/ClassPalette";
import { LassoOverlay } from "@/components/labeling/LassoOverlay";
import { FloatingToolbar } from "@/components/viewer/FloatingToolbar";
import { InspectHud } from "@/components/viewer/InspectHud";
import { LimitBoxHud } from "@/components/viewer/LimitBoxHud";
import { ProfileSliceDrawer } from "@/components/viewer/ProfileSliceDrawer";
import { RightInspector } from "@/components/viewer/RightInspector";
import { ViewportStatusBar } from "@/components/viewer/ViewportStatusBar";
import { api, LocalLasInspectDTO } from "@/lib/api";
import { CLASS_DEFINITIONS } from "@/lib/classes";
import { focusOnGeometry } from "@/lib/geometryUtils";
import { formatLength, SurveyUnit, UNIT_META } from "@/lib/units";
import { formatNumber } from "@/lib/utils";
import { useLabelStore } from "@/stores/labelStore";
import { useViewerStore } from "@/stores/viewerStore";

const ViewerCanvas = dynamic(() => import("@/components/canvas/ViewerCanvas"), {
  ssr: false,
  loading: () => (
    <div className="flex h-full w-full items-center justify-center bg-black font-mono text-xs text-zinc-400">
      Initializing WebGL2 Engine...
    </div>
  ),
});

export default function StudioPage() {
  const loadInitialWorkspace = useViewerStore((s) => s.loadInitialWorkspace);
  const pointClouds = useViewerStore((s) => s.pointClouds);
  const activePointCloud = useViewerStore((s) => s.activePointCloud);
  const activeProjectId = useViewerStore((s) => s.activeProjectId);
  const selectPointCloud = useViewerStore((s) => s.selectPointCloud);
  const loadingCloud = useViewerStore((s) => s.loadingCloud);
  const displayUnit = useViewerStore((s) => s.displayUnit);
  const setDisplayUnit = useViewerStore((s) => s.setDisplayUnit);

  const loadAnnotators = useLabelStore((s) => s.loadAnnotators);
  const loadGeometries = useLabelStore((s) => s.loadGeometries);
  const loadConsensus = useLabelStore((s) => s.loadConsensus);
  const loadHitlSummary = useLabelStore((s) => s.loadHitlSummary);
  const activeAnnotatorId = useLabelStore((s) => s.activeAnnotatorId);

  const [uploading, setUploading] = useState(false);
  const [uploadUnit, setUploadUnit] = useState<"auto" | SurveyUnit>("auto");

  const [localModalOpen, setLocalModalOpen] = useState(false);
  const [localPath, setLocalPath] = useState("");
  const [localName, setLocalName] = useState("");
  const [localUnit, setLocalUnit] = useState<"auto" | SurveyUnit>("auto");
  const [localBudget, setLocalBudget] = useState<number>(1_500_000);
  const [localInspect, setLocalInspect] = useState<LocalLasInspectDTO | null>(null);
  const [localBusy, setLocalBusy] = useState(false);
  const [localError, setLocalError] = useState<string | null>(null);

  useEffect(() => {
    void loadAnnotators();
    void loadInitialWorkspace();
  }, [loadAnnotators, loadInitialWorkspace]);

  useEffect(() => {
    if (activePointCloud) {
      void loadGeometries(activePointCloud.id);
      void loadConsensus(activePointCloud.id);
      void loadHitlSummary(activePointCloud.id);
    }
  }, [activePointCloud, loadGeometries, loadConsensus, loadHitlSummary]);

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (
        e.target instanceof HTMLInputElement ||
        e.target instanceof HTMLTextAreaElement ||
        e.target instanceof HTMLSelectElement
      ) {
        return;
      }
      const key = e.key.toLowerCase();
      if ((e.ctrlKey || e.metaKey) && key === "z") {
        e.preventDefault();
        if (e.shiftKey) useLabelStore.getState().redo();
        else useLabelStore.getState().undo();
        return;
      }
      if ((e.ctrlKey || e.metaKey) && key === "s") {
        e.preventDefault();
        void useLabelStore.getState().saveLabels();
        return;
      }

      if (e.key === "F8") {
        e.preventDefault();
        useViewerStore.getState().toggleOrthoMode();
        return;
      }
      if (e.key === "F3") {
        e.preventDefault();
        useViewerStore.getState().toggleOsnapEnabled();
        return;
      }
      if (key === "v") useViewerStore.getState().setActiveTool("orbit");
      else if (key === "e") useViewerStore.getState().setActiveTool("cad_edit");
      else if (key === "f") {
        if (e.shiftKey) {
          useViewerStore.getState().toggleFlattenToGround();
        } else {
          const lState = useLabelStore.getState();
          const g = lState.geometries.find((item) => item.id === lState.selectedGeometryId);
          if (g) focusOnGeometry(g);
        }
      } else if (key === "m") useViewerStore.getState().setActiveTool("measure");
      else if (key === "b") useViewerStore.getState().setActiveTool("paint");
      else if (key === "l") useViewerStore.getState().setActiveTool("lasso");
      else if (key === "x") {
        if (e.shiftKey) useViewerStore.getState().clearLimitBox();
        else useViewerStore.getState().setActiveTool("limit_box");
      }
      else if (key === "o") useViewerStore.getState().setActiveTool("obb");
      else if (key === "p") useViewerStore.getState().setActiveTool("polyline");
      else if (key === "g") useViewerStore.getState().setActiveTool("polygon");
      else if (key === "enter") {
        const tool = useViewerStore.getState().activeTool;
        if (tool === "polyline" || tool === "polygon") {
          void useLabelStore.getState().commitDraftGeometry(tool);
        }
      } else if (key === "escape") {
        useLabelStore.getState().clearDraftVertices();
        useLabelStore.getState().selectGeometry(null);
        useViewerStore.getState().clearMeasurePoints();
        useViewerStore.getState().setActiveTool("orbit");
      } else {
        const matched = CLASS_DEFINITIONS.find((c) => c.shortcut === key);
        if (matched) useLabelStore.getState().setActiveClass(matched.id);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, []);

  const handleUploadLas = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file || !activeProjectId) return;
    setUploading(true);
    try {
      const pc = await api.uploadPointCloud(activeProjectId, file, uploadUnit);
      await loadInitialWorkspace(pc.id);
    } catch (err) {
      alert(`LAS upload failed: ${String(err)}`);
    } finally {
      setUploading(false);
    }
  };

  const handleGenerateSample = async () => {
    if (!activeProjectId) return;
    setUploading(true);
    try {
      const seed = Math.floor(Math.random() * 900) + 100;
      const pc = await api.generateSamplePointCloud(activeProjectId, {
        name: `Corridor Tile #${seed}`,
        num_points: 90000,
        seed,
      });
      await loadInitialWorkspace(pc.id);
    } finally {
      setUploading(false);
    }
  };

  const handleInspectLocal = async () => {
    if (!localPath.trim()) return;
    setLocalBusy(true);
    setLocalError(null);
    try {
      const info = await api.inspectLocalLas(localPath.trim());
      setLocalInspect(info);
      if (!localName.trim()) {
        setLocalName(info.filename.replace(/\.(las|laz)$/i, ""));
      }
    } catch (err) {
      setLocalError(String(err));
      setLocalInspect(null);
    } finally {
      setLocalBusy(false);
    }
  };

  const handleImportLocal = async () => {
    if (!activeProjectId || !localPath.trim()) return;
    setLocalBusy(true);
    setLocalError(null);
    try {
      const pc = await api.importLocalLas(activeProjectId, {
        file_path: localPath.trim(),
        name: localName.trim() || undefined,
        source_unit: localUnit,
        max_points: localBudget,
      });
      setLocalModalOpen(false);
      setLocalInspect(null);
      await loadInitialWorkspace(pc.id);
    } catch (err) {
      setLocalError(String(err));
    } finally {
      setLocalBusy(false);
    }
  };

  return (
    <div className="flex h-full w-full flex-col overflow-hidden bg-black">
      {/* Top Studio Header */}
      <div className="flex h-10 shrink-0 items-center justify-between border-b border-[#222225] bg-[#0a0a0a] px-3">
        <div className="flex items-center gap-3">
          <span className="font-mono text-xs font-bold tracking-wider text-zinc-100">
            SURV.AI <span className="text-amber-500">{"//"}</span> STUDIO
          </span>
          <select
            value={activePointCloud?.id || ""}
            onChange={(e) => void selectPointCloud(e.target.value, activeAnnotatorId)}
            className="rounded-sm border border-[#323238] bg-[#111113] px-2.5 py-1 font-mono text-[11px] text-zinc-200 outline-none focus:border-amber-600"
          >
            {pointClouds.map((pc) => (
              <option key={pc.id} value={pc.id}>
                {pc.name} ({pc.filename})
              </option>
            ))}
          </select>

          {/* Surveying Unit Selector */}
          <div className="flex items-center gap-1.5">
            <div
              className="flex items-center rounded-sm border border-[#323238] bg-[#111113] p-0.5 font-mono text-[10px]"
              title="Display & CAD Export Linear Unit"
            >
              {(["m", "us_ft", "intl_ft"] as SurveyUnit[]).map((u) => (
                <button
                  key={u}
                  type="button"
                  onClick={() => setDisplayUnit(u)}
                  title={UNIT_META[u].tooltip}
                  className={`rounded-sm px-2 py-0.5 transition-colors ${
                    displayUnit === u
                      ? "bg-amber-600 font-semibold text-black"
                      : "text-zinc-400 hover:text-zinc-100"
                  }`}
                >
                  {UNIT_META[u].short}
                </button>
              ))}
            </div>
            {activePointCloud?.source_unit && (
              <span
                className="hidden rounded-sm border border-[#222225] bg-[#111113] px-1.5 py-0.5 font-mono text-[9px] text-zinc-500 xl:inline"
                title={UNIT_META[activePointCloud.source_unit]?.tooltip || ""}
              >
                src: {UNIT_META[activePointCloud.source_unit]?.short || activePointCloud.source_unit}
              </span>
            )}
          </div>
          {loadingCloud && (
            <span className="flex items-center gap-1 font-mono text-[11px] text-amber-400">
              <RefreshCw className="h-3 w-3 animate-spin" /> Loading binary stream...
            </span>
          )}
        </div>

        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={() => {
              setLocalError(null);
              setLocalModalOpen(true);
            }}
            disabled={uploading || !activeProjectId}
            title="Import a large multi-GB local .LAS/.LAZ scan directly from disk without HTTP file copying"
            className="flex items-center gap-1.5 rounded-sm border border-amber-600/60 bg-amber-600/15 px-2.5 py-1 text-[11px] font-medium text-amber-400 hover:bg-amber-600/25 disabled:opacity-50"
          >
            <FolderOpen className="h-3.5 w-3.5" />
            <span>Open Local .LAZ</span>
          </button>

          <div className="flex items-center">
            <select
              value={uploadUnit}
              onChange={(e) => setUploadUnit(e.target.value as "auto" | SurveyUnit)}
              title="Source linear unit of uploaded LAS/LAZ file"
              className="rounded-l-sm border border-r-0 border-[#323238] bg-[#111113] px-1.5 py-1 font-mono text-[10px] text-zinc-300 outline-none focus:border-amber-600"
            >
              <option value="auto">LAS: Auto</option>
              <option value="m">LAS: m</option>
              <option value="us_ft">LAS: sft</option>
              <option value="intl_ft">LAS: ft</option>
            </select>
            <label className="flex cursor-pointer items-center gap-1.5 rounded-r-sm border border-[#323238] bg-[#141416] px-2.5 py-1 text-[11px] font-medium text-zinc-200 hover:border-amber-600/60">
              <Upload className="h-3.5 w-3.5 text-amber-500" />
              <span>{uploading ? "Processing..." : "Upload .LAS/.LAZ"}</span>
              <input
                type="file"
                accept=".las,.laz"
                onChange={handleUploadLas}
                className="hidden"
                disabled={uploading}
              />
            </label>
          </div>
          <button
            onClick={handleGenerateSample}
            disabled={uploading}
            className="flex items-center gap-1 rounded-sm border border-[#323238] bg-[#141416] px-2.5 py-1 text-[11px] font-medium text-zinc-200 hover:border-amber-600/60 disabled:opacity-50"
          >
            <Plus className="h-3.5 w-3.5 text-zinc-400" /> New Synthetic Tile
          </button>
        </div>
      </div>

      {/* Docked CAD Tool Ribbon */}
      <FloatingToolbar />

      {/* Main 3-Column Viewport + Docks */}
      <div className="relative flex flex-1 overflow-hidden">
        <ClassPalette />

        <div className="relative flex-1 overflow-hidden bg-black">
          <ViewerCanvas />
          <LassoOverlay />
          <LimitBoxHud />
          <InspectHud />
          <ProfileSliceDrawer />
        </div>

        <RightInspector />
      </div>

      <ViewportStatusBar />

      {/* Direct Local Large .LAS/.LAZ Import Modal */}
      {localModalOpen && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/80 p-4">
          <div className="w-full max-w-lg rounded-sm border border-[#323238] bg-[#0a0a0a] p-4 text-xs text-zinc-200">
            <div className="flex items-center justify-between border-b border-[#222225] pb-2.5">
              <div className="flex items-center gap-2 font-mono text-xs font-bold text-zinc-100">
                <FolderOpen className="h-4 w-4 text-amber-500" />
                OPEN LOCAL .LAS / .LAZ SCAN
              </div>
              <button
                type="button"
                onClick={() => setLocalModalOpen(false)}
                className="rounded-sm p-1 text-zinc-400 hover:bg-[#141416] hover:text-zinc-100"
              >
                <X className="h-4 w-4" />
              </button>
            </div>

            <div className="mt-3 space-y-3">
              <div>
                <label className="mb-1 block font-mono text-[10px] uppercase tracking-wider text-zinc-400">
                  Local Windows File Path (Shift+Right Click &gt; Copy as path)
                </label>
                <div className="flex gap-1.5">
                  <input
                    type="text"
                    placeholder="C:\Scans\gx1_corridor.laz"
                    value={localPath}
                    onChange={(e) => setLocalPath(e.target.value)}
                    className="flex-1 rounded-sm border border-[#323238] bg-[#111113] px-2.5 py-1.5 font-mono text-[11px] text-zinc-100 outline-none focus:border-amber-600"
                  />
                  <button
                    type="button"
                    onClick={() => void handleInspectLocal()}
                    disabled={localBusy || !localPath.trim()}
                    className="rounded-sm border border-[#323238] bg-[#141416] px-3 py-1.5 font-mono text-[11px] font-medium text-zinc-200 hover:border-amber-600/60 hover:text-amber-400 disabled:opacity-40"
                  >
                    Inspect Header
                  </button>
                </div>
              </div>

              {localInspect && (
                <div className="grid grid-cols-2 gap-1.5 rounded-sm border border-[#222225] bg-[#111113] p-2.5 font-mono text-[10px] tabular-nums">
                  <div className="flex justify-between">
                    <span className="text-zinc-500">Size</span>
                    <span className="text-zinc-100">
                      {localInspect.file_size_mb >= 1024
                        ? `${(localInspect.file_size_mb / 1024).toFixed(2)} GB`
                        : `${localInspect.file_size_mb.toFixed(1)} MB`}
                    </span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-zinc-500">Raw Points</span>
                    <span className="text-amber-400">{formatNumber(localInspect.raw_point_count)}</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-zinc-500">CRS Unit</span>
                    <span className="text-emerald-400">
                      {UNIT_META[localInspect.detected_unit]?.label || localInspect.detected_unit}
                    </span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-zinc-500">LAS Ver / PF</span>
                    <span className="text-zinc-200">
                      v{localInspect.version} • PF {localInspect.point_format_id}
                    </span>
                  </div>
                  <div className="col-span-2 flex justify-between border-t border-[#222225] pt-1">
                    <span className="text-zinc-500">Span (X × Y × Z)</span>
                    <span className="text-zinc-200">
                      {formatLength(localInspect.extent_m[0], displayUnit, 1)} ×{" "}
                      {formatLength(localInspect.extent_m[1], displayUnit, 1)} ×{" "}
                      {formatLength(localInspect.extent_m[2], displayUnit, 1)}
                    </span>
                  </div>
                </div>
              )}

              <div className="grid grid-cols-3 gap-2">
                <label className="space-y-1">
                  <span className="block font-mono text-[10px] uppercase text-zinc-400">Scan Name</span>
                  <input
                    type="text"
                    placeholder="Auto from file"
                    value={localName}
                    onChange={(e) => setLocalName(e.target.value)}
                    className="w-full rounded-sm border border-[#323238] bg-[#111113] px-2 py-1.5 font-mono text-[11px] text-zinc-100 outline-none focus:border-amber-600"
                  />
                </label>

                <label className="space-y-1">
                  <span className="block font-mono text-[10px] uppercase text-zinc-400">Source Unit</span>
                  <select
                    value={localUnit}
                    onChange={(e) => setLocalUnit(e.target.value as "auto" | SurveyUnit)}
                    className="w-full rounded-sm border border-[#323238] bg-[#111113] px-2 py-1.5 font-mono text-[11px] text-zinc-100 outline-none focus:border-amber-600"
                  >
                    <option value="auto">Auto (VLR)</option>
                    <option value="m">Meters (m)</option>
                    <option value="us_ft">US Survey Ft (sft)</option>
                    <option value="intl_ft">Intl Foot (ft)</option>
                  </select>
                </label>

                <label className="space-y-1">
                  <span className="block font-mono text-[10px] uppercase text-zinc-400">Viewport Budget</span>
                  <select
                    value={localBudget}
                    onChange={(e) => setLocalBudget(Number(e.target.value))}
                    className="w-full rounded-sm border border-[#323238] bg-[#111113] px-2 py-1.5 font-mono text-[11px] text-zinc-100 outline-none focus:border-amber-600"
                  >
                    <option value={500_000}>500K pts (Fast)</option>
                    <option value={1_500_000}>1.5M pts (Recommended)</option>
                    <option value={2_500_000}>2.5M pts (RTX 4090)</option>
                  </select>
                </label>
              </div>

              {localError && (
                <div className="rounded-sm border border-rose-500/50 bg-rose-500/10 p-2 font-mono text-[10px] text-rose-300">
                  {localError}
                </div>
              )}

              <div className="flex items-center justify-end gap-2 border-t border-[#222225] pt-3">
                <button
                  type="button"
                  onClick={() => setLocalModalOpen(false)}
                  className="rounded-sm border border-[#323238] bg-[#141416] px-3 py-1.5 font-mono text-[11px] text-zinc-300 hover:bg-[#1f1f23]"
                >
                  Cancel
                </button>
                <button
                  type="button"
                  onClick={() => void handleImportLocal()}
                  disabled={localBusy || !localPath.trim()}
                  className="flex items-center gap-1.5 rounded-sm bg-amber-600 px-4 py-1.5 font-mono text-[11px] font-semibold text-black hover:bg-amber-500 disabled:opacity-50"
                >
                  {localBusy ? "Streaming LAZ..." : "Import Scan"}
                </button>
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
