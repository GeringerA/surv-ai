"use client";

import React from "react";
import {
  Activity, ArrowDownToLine, BoxSelect, Check, Crop, Lasso, Loader2, Map as MapIcon,
  MousePointer2, Move, MoveRight, Paintbrush, Pentagon, Redo2, Rows3, Ruler, Save, Spline, Tag, Triangle, Undo2, Wand2, X,
} from "lucide-react";
import { useShallow } from "zustand/react/shallow";

import { PillGroup } from "@/components/ui/Mini";
import { openProfileForGeometry } from "@/lib/geometryUtils";
import { cn } from "@/lib/utils";
import { useCollabStore } from "@/stores/collabStore";
import { useDemoCadStore } from "@/stores/demoCadStore";
import { useLabelStore } from "@/stores/labelStore";
import { ActiveTool, CameraPreset, CloudDisplayMode, useViewerStore } from "@/stores/viewerStore";

const READ_ONLY_TOOLS = new Set<ActiveTool>(["orbit", "measure"]);

const TOOLS: { id: ActiveTool; label: string; shortcut: string; Icon: React.ComponentType<{ className?: string }> }[] = [
  { id: "orbit", label: "Select", shortcut: "V", Icon: MousePointer2 },
  { id: "cad_edit", label: "Edit CAD", shortcut: "E", Icon: Move },
  { id: "measure", label: "Measure", shortcut: "M", Icon: Ruler },
  { id: "paint", label: "Brush", shortcut: "B", Icon: Paintbrush },
  { id: "lasso", label: "Lasso", shortcut: "L", Icon: Lasso },
  { id: "magic", label: "Magic", shortcut: "K", Icon: Wand2 },
  { id: "obb", label: "Box", shortcut: "O", Icon: BoxSelect },
  { id: "polyline", label: "Polyline", shortcut: "P", Icon: Spline },
  { id: "polygon", label: "Polygon", shortcut: "G", Icon: Pentagon },
  { id: "line_extend", label: "Extend", shortcut: "T", Icon: MoveRight },
  { id: "multiline_extend", label: "Multi-Extend", shortcut: "U", Icon: Rows3 },
];

const PRESETS: { id: CameraPreset; label: string }[] = [
  { id: "iso", label: "ISO" },
  { id: "top", label: "TOP" },
  { id: "front", label: "FRONT" },
  { id: "side", label: "SIDE" },
];

const CLOUD_MODES: { id: CloudDisplayMode; label: string; tip: string }[] = [
  { id: "full", label: "CLOUD", tip: "Point cloud: 100% full intensity" },
  { id: "dimmed", label: "FADE", tip: "Point cloud: Faded to 30% behind CAD vectors" },
  { id: "hidden", label: "OFF", tip: "Point cloud hidden (CAD vectors only)" },
];

const btnCls = (active: boolean, activeCls = "border-amber-600/60 bg-amber-600/20 text-amber-400") =>
  cn(
    "flex h-6.5 items-center gap-1 rounded-sm border px-2 font-mono text-[10px] font-semibold transition-colors disabled:opacity-35",
    active ? activeCls : "border-[#222225] bg-[#111113] text-zinc-300 hover:border-amber-600/50 hover:text-amber-400"
  );

export function FloatingToolbar() {
  const v = useViewerStore(useShallow((s) => ({
    activeTool: s.activeTool, setActiveTool: s.setActiveTool, cloudDisplayMode: s.cloudDisplayMode, setCloudDisplayMode: s.setCloudDisplayMode,
    cameraProjection: s.cameraProjection, toggleCameraProjection: s.toggleCameraProjection, surveyPlanMode: s.surveyPlanMode,
    toggleSurveyPlanMode: s.toggleSurveyPlanMode, flattenToGround: s.flattenToGround, toggleFlattenToGround: s.toggleFlattenToGround,
    limitBox: s.limitBox, surfaceMesh: s.surfaceMesh, meshVisible: s.meshVisible, meshWireframe: s.meshWireframe, meshLoading: s.meshLoading,
    toggleMeshVisible: s.toggleMeshVisible, toggleMeshWireframe: s.toggleMeshWireframe, clearSurfaceMesh: s.clearSurfaceMesh,
    showFeatureLabels: s.showFeatureLabels, setShowFeatureLabels: s.setShowFeatureLabels, showBoundingBoxes: s.showBoundingBoxes,
    toggleShowBoundingBoxes: s.toggleShowBoundingBoxes, profileSlice: s.profileSlice, closeProfileSlice: s.closeProfileSlice,
    triggerCameraPreset: s.triggerCameraPreset, clearMeasurePoints: s.clearMeasurePoints,
  })));
  const l = useLabelStore(useShallow((s) => ({
    selectedGeomId: s.selectedGeometryId, geometries: s.geometries, undoCount: s.undoStack.length, redoCount: s.redoStack.length,
    dirtyCount: s.dirtyIndices.size, savingLabels: s.savingLabels, draftCount: s.draftVertices.length, draftRedoCount: s.draftRedoStack.length,
    undo: s.undo, redo: s.redo, saveLabels: s.saveLabels, commitDraftGeometry: s.commitDraftGeometry, clearDraftVertices: s.clearDraftVertices,
  })));
  const d = useDemoCadStore(useShallow((s) => ({
    demoMode: s.demoMode, demoTileId: s.demoTileId, switchDemoTile: s.switchDemoTile,
    cadLineScale: s.cadLineScale, setCadLineScale: s.setCadLineScale,
  })));
  const canEdit = useCollabStore((s) => s.can("edit_geometry"));

  const nextLineScale = d.cadLineScale < 1.3 ? 1.45 : d.cadLineScale < 1.8 ? 2.0 : 1.0;
  const lineScaleLabel = d.cadLineScale < 1.15 ? "1x" : d.cadLineScale < 1.7 ? "1.4x" : "2x";

  const selectedGeom = l.geometries.find((g) => g.id === l.selectedGeomId) || null;
  const isDrawing = v.activeTool === "polyline" || v.activeTool === "polygon";
  const minVerts = v.activeTool === "polygon" ? 3 : 2;

  return (
    <div className="no-scrollbar flex min-h-10 shrink-0 flex-nowrap items-center justify-between gap-x-2 gap-y-1 overflow-x-auto border-b border-[#222225] bg-[#0a0a0a] px-2.5 py-1 sm:flex-wrap sm:px-3">
      <div className="flex shrink-0 items-center gap-1">
        {TOOLS.map(({ id, label, shortcut, Icon }) => {
          const lockedByRole = !canEdit && !READ_ONLY_TOOLS.has(id);
          return (
          <button
            key={id}
            onClick={() => {
              if (lockedByRole) {
                useLabelStore.getState().showHistoryToast("Read-only role (Viewer) — switch role to edit");
                return;
              }
              v.setActiveTool(id);
              if (id === "measure") v.clearMeasurePoints();
              if (id === "line_extend" || id === "multiline_extend") {
                useLabelStore.getState().initExtendFromSelection(id === "multiline_extend");
              }
            }}
            title={lockedByRole ? `${label} (read-only role)` : `${label} [${shortcut}]`}
            className={cn(
              "flex h-7 items-center gap-1.5 rounded-sm px-2 text-xs font-medium transition-colors",
              lockedByRole ? "cursor-not-allowed opacity-35 text-zinc-500" : v.activeTool === id ? "bg-[#EB5E28] text-white" : "text-zinc-400 hover:bg-[#18181b] hover:text-zinc-100"
            )}
          >
            <Icon className="h-3.5 w-3.5" />
            <span className="hidden xl:inline">{label}</span>
          </button>
          );
        })}

        <div className="mx-1.5 h-4 w-px bg-[#222225]" />
        <button onClick={() => void l.undo()} disabled={l.undoCount === 0 && !(isDrawing && l.draftCount > 0)} title="Undo (Ctrl+Z)" className="flex h-7 w-7 items-center justify-center rounded-sm text-zinc-400 hover:bg-[#18181b] hover:text-zinc-100 disabled:opacity-30">
          <Undo2 className="h-3.5 w-3.5" />
        </button>
        <button onClick={() => void l.redo()} disabled={l.redoCount === 0 && !(isDrawing && l.draftRedoCount > 0)} title="Redo (Ctrl+Y / Ctrl+Shift+Z)" className="flex h-7 w-7 items-center justify-center rounded-sm text-zinc-400 hover:bg-[#18181b] hover:text-zinc-100 disabled:opacity-30">
          <Redo2 className="h-3.5 w-3.5" />
        </button>

        {isDrawing && l.draftCount > 0 && (
          <div className="ml-2 flex items-center gap-1 rounded-sm border border-amber-600/50 bg-amber-600/10 px-2 py-0.5 text-xs">
            <span className="font-mono text-[10px] text-amber-400">{l.draftCount} pts</span>
            {l.draftCount >= minVerts && (
              <button
                onClick={() => void l.commitDraftGeometry(v.activeTool === "polygon" ? "polygon" : "polyline")}
                className="flex items-center gap-1 rounded bg-amber-600 px-1.5 py-0.5 text-[10px] font-semibold text-black hover:bg-amber-500"
              >
                <Check className="h-3 w-3" /> Finish
              </button>
            )}
            <button onClick={l.clearDraftVertices} className="text-zinc-400 hover:text-zinc-100">
              <X className="h-3 w-3" />
            </button>
          </div>
        )}
      </div>

      <div className="flex shrink-0 items-center gap-2">
        <div className="hidden items-center gap-0.5 rounded-sm border border-[#222225] bg-[#111113] p-0.5 md:flex">
          {PRESETS.map((p) => (
            <button key={p.id} onClick={() => v.triggerCameraPreset(p.id)} className="h-5.5 rounded-sm px-1.5 font-mono text-[10px] font-semibold text-zinc-400 hover:bg-[#18181b] hover:text-zinc-100">
              {p.label}
            </button>
          ))}
          <button
            onClick={v.toggleCameraProjection}
            title="Toggle Orthographic (Parallel) vs Perspective projection"
            className={cn(
              "h-5.5 rounded-sm px-1.5 font-mono text-[10px] font-semibold",
              v.cameraProjection === "orthographic" ? "bg-amber-600/20 text-amber-400" : "text-zinc-400 hover:bg-[#18181b] hover:text-zinc-100"
            )}
          >
            {v.cameraProjection === "orthographic" ? "PARALLEL" : "PERSP"}
          </button>
        </div>

        <PillGroup items={CLOUD_MODES} value={v.cloudDisplayMode} onChange={v.setCloudDisplayMode} />

        <button onClick={v.toggleSurveyPlanMode} title="Overhead 2D CAD Survey Plan" className={btnCls(v.surveyPlanMode, "border-amber-600 bg-amber-600 text-black")}>
          <MapIcon className="h-3 w-3" /> <span className="hidden 2xl:inline">Survey Plan</span>
        </button>
        <button onClick={v.toggleFlattenToGround} title="Flatten point cloud onto ground plane (Shift+F)" className={btnCls(v.flattenToGround, "border-amber-600 bg-amber-600 text-black")}>
          <ArrowDownToLine className="h-3 w-3" /> <span className="hidden 2xl:inline">Flatten</span>
        </button>
        <button
          onClick={() => v.setActiveTool(v.activeTool === "limit_box" ? "orbit" : "limit_box")}
          title="Drag a 3D Limit Box region (X)"
          className={btnCls(
            v.activeTool === "limit_box" || Boolean(v.limitBox?.enabled),
            v.activeTool === "limit_box" ? "border-amber-600 bg-amber-600 text-black" : "border-cyan-500/70 bg-cyan-500/20 text-cyan-300"
          )}
        >
          <Crop className="h-3 w-3" /> <span className="hidden 2xl:inline">Limit Box</span>
        </button>

        <div className="flex items-center gap-0.5">
          <button onClick={() => void v.toggleMeshVisible()} disabled={v.meshLoading} className={btnCls(Boolean(v.meshVisible && v.surfaceMesh), "border-emerald-500/70 bg-emerald-500/20 text-emerald-300")}>
            {v.meshLoading ? <Loader2 className="h-3 w-3 animate-spin" /> : <Triangle className="h-3 w-3" />}
            <span className="hidden 2xl:inline">{v.meshLoading ? "Meshing..." : "Mesh"}</span>
          </button>
          {v.surfaceMesh && v.meshVisible && (
            <>
              <button onClick={v.toggleMeshWireframe} className={btnCls(v.meshWireframe, "border-amber-600 bg-amber-600/25 text-amber-300")}>
                Wire
              </button>
              <button
                onClick={v.clearSurfaceMesh}
                title={`${v.surfaceMesh.mode === "open3d_3d" ? "Open3D 3D Mesh" : "Survey TIN"} • ${v.surfaceMesh.triangleCount.toLocaleString()} tris — Click to clear`}
                className="flex h-6.5 items-center gap-1 rounded-sm border border-[#222225] bg-[#111113] px-1.5 font-mono text-[9px] text-zinc-400 hover:border-rose-500/50 hover:text-rose-300"
              >
                {v.surfaceMesh.mode === "open3d_3d" ? "3D" : "TIN"} {Math.max(1, Math.round(v.surfaceMesh.triangleCount / 1000))}K <X className="h-2.5 w-2.5" />
              </button>
            </>
          )}
        </div>

        <button onClick={v.toggleShowBoundingBoxes} className={btnCls(v.showBoundingBoxes, "border-pink-500/60 bg-pink-500/15 text-pink-300")}>
          <BoxSelect className="h-3 w-3" /> <span className="hidden 2xl:inline">Boxes</span>
        </button>
        <button onClick={() => v.setShowFeatureLabels(!v.showFeatureLabels)} className={btnCls(v.showFeatureLabels)}>
          <Tag className="h-3 w-3" /> <span className="hidden 2xl:inline">Labels</span>
        </button>
        <button
          onClick={() => d.setCadLineScale(nextLineScale)}
          title="Cycle CAD breakline thickness (1x / 1.4x / 2x)"
          className={btnCls(d.cadLineScale > 1.3, "border-cyan-500/60 bg-cyan-500/15 text-cyan-300")}
        >
          <span>CAD {lineScaleLabel}</span>
        </button>
        {d.demoMode && (
          <div className="flex items-center gap-1 rounded-sm border border-emerald-500/40 bg-emerald-500/10 px-1.5 py-0.5 font-mono text-[9px]">
            <span className="hidden font-semibold text-emerald-300 xl:inline">STATIC DEMO</span>
            {(["x_nw_02", "v_w_03"] as const).map((tid) => (
              <button
                key={tid}
                onClick={() => void d.switchDemoTile(tid)}
                className={cn(
                  "rounded-sm px-1.5 py-0.5 font-semibold uppercase transition-colors",
                  d.demoTileId === tid ? "bg-emerald-500 text-black" : "text-zinc-300 hover:text-white"
                )}
              >
                {tid}
              </button>
            ))}
          </div>
        )}
        <button
          onClick={() => (v.profileSlice?.open ? v.closeProfileSlice() : selectedGeom && openProfileForGeometry(selectedGeom))}
          disabled={!selectedGeom && !v.profileSlice?.open}
          className={btnCls(Boolean(v.profileSlice?.open))}
        >
          <Activity className="h-3 w-3" /> <span className="hidden lg:inline">Profile</span>
        </button>
        <button
          onClick={() => void l.saveLabels()}
          disabled={l.dirtyCount === 0 || l.savingLabels}
          className={cn(
            "flex h-6.5 items-center gap-1.5 rounded-sm border px-2.5 font-mono text-[11px] font-semibold transition-colors",
            l.dirtyCount > 0 ? "border-amber-600 bg-amber-600 text-black hover:bg-amber-500" : "border-[#222225] bg-[#111113] text-zinc-500"
          )}
        >
          <Save className="h-3 w-3" />
          <span>{l.savingLabels ? "Saving..." : l.dirtyCount > 0 ? `Save (${l.dirtyCount})` : "Saved"}</span>
        </button>
      </div>
    </div>
  );
}
