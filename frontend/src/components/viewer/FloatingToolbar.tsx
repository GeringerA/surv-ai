"use client";

import React from "react";
import {
  Activity,
  ArrowDownToLine,
  BoxSelect,
  Check,
  Crop,
  Lasso,
  Loader2,
  Map as MapIcon,
  MousePointer2,
  Move,
  Paintbrush,
  Pentagon,
  Redo2,
  Ruler,
  Save,
  Spline,
  Tag,
  Triangle,
  Undo2,
  X,
} from "lucide-react";

import { openProfileForGeometry } from "@/lib/geometryUtils";
import { cn } from "@/lib/utils";
import { useLabelStore } from "@/stores/labelStore";
import { ActiveTool, CameraPreset, CloudDisplayMode, useViewerStore } from "@/stores/viewerStore";

const TOOLS: { id: ActiveTool; label: string; shortcut: string; icon: React.ComponentType<{ className?: string }> }[] = [
  { id: "orbit", label: "Select", shortcut: "V", icon: MousePointer2 },
  { id: "cad_edit", label: "Edit CAD", shortcut: "E", icon: Move },
  { id: "measure", label: "Measure", shortcut: "M", icon: Ruler },
  { id: "paint", label: "Brush", shortcut: "B", icon: Paintbrush },
  { id: "lasso", label: "Lasso", shortcut: "L", icon: Lasso },
  { id: "obb", label: "Box", shortcut: "O", icon: BoxSelect },
  { id: "polyline", label: "Polyline", shortcut: "P", icon: Spline },
  { id: "polygon", label: "Polygon", shortcut: "G", icon: Pentagon },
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

export function FloatingToolbar() {
  const activeTool = useViewerStore((s) => s.activeTool);
  const setActiveTool = useViewerStore((s) => s.setActiveTool);
  const cloudDisplayMode = useViewerStore((s) => s.cloudDisplayMode);
  const setCloudDisplayMode = useViewerStore((s) => s.setCloudDisplayMode);
  const cameraProjection = useViewerStore((s) => s.cameraProjection);
  const toggleCameraProjection = useViewerStore((s) => s.toggleCameraProjection);
  const surveyPlanMode = useViewerStore((s) => s.surveyPlanMode);
  const toggleSurveyPlanMode = useViewerStore((s) => s.toggleSurveyPlanMode);
  const flattenToGround = useViewerStore((s) => s.flattenToGround);
  const toggleFlattenToGround = useViewerStore((s) => s.toggleFlattenToGround);
  const limitBox = useViewerStore((s) => s.limitBox);
  const surfaceMesh = useViewerStore((s) => s.surfaceMesh);
  const meshVisible = useViewerStore((s) => s.meshVisible);
  const meshWireframe = useViewerStore((s) => s.meshWireframe);
  const meshLoading = useViewerStore((s) => s.meshLoading);
  const toggleMeshVisible = useViewerStore((s) => s.toggleMeshVisible);
  const toggleMeshWireframe = useViewerStore((s) => s.toggleMeshWireframe);
  const clearSurfaceMesh = useViewerStore((s) => s.clearSurfaceMesh);
  const showFeatureLabels = useViewerStore((s) => s.showFeatureLabels);
  const setShowFeatureLabels = useViewerStore((s) => s.setShowFeatureLabels);
  const profileSlice = useViewerStore((s) => s.profileSlice);
  const closeProfileSlice = useViewerStore((s) => s.closeProfileSlice);
  const triggerCameraPreset = useViewerStore((s) => s.triggerCameraPreset);
  const clearMeasurePoints = useViewerStore((s) => s.clearMeasurePoints);

  const selectedGeomId = useLabelStore((s) => s.selectedGeometryId);
  const geometries = useLabelStore((s) => s.geometries);
  const selectedGeom = geometries.find((g) => g.id === selectedGeomId) || null;

  const undoCount = useLabelStore((s) => s.undoStack.length);
  const redoCount = useLabelStore((s) => s.redoStack.length);
  const dirtyCount = useLabelStore((s) => s.dirtyIndices.size);
  const savingLabels = useLabelStore((s) => s.savingLabels);
  const draftCount = useLabelStore((s) => s.draftVertices.length);
  const undo = useLabelStore((s) => s.undo);
  const redo = useLabelStore((s) => s.redo);
  const saveLabels = useLabelStore((s) => s.saveLabels);
  const commitDraftGeometry = useLabelStore((s) => s.commitDraftGeometry);
  const clearDraftVertices = useLabelStore((s) => s.clearDraftVertices);

  return (
    <div className="flex h-9 w-full shrink-0 items-center justify-between border-b border-[#222225] bg-[#0a0a0a] px-2.5 text-xs">
      {/* Left: CAD & Labeling Tools */}
      <div className="flex items-center gap-1">
        {TOOLS.map((t) => {
          const Icon = t.icon;
          const active = activeTool === t.id;
          return (
            <button
              key={t.id}
              onClick={() => {
                setActiveTool(t.id);
                if (t.id !== "measure") clearMeasurePoints();
              }}
              title={`${t.label} (${t.shortcut})`}
              className={cn(
                "flex h-6.5 items-center gap-1 rounded-sm border px-2 font-mono text-[11px] transition-colors",
                active
                  ? "border-amber-600/70 bg-amber-600/20 text-amber-400"
                  : "border-transparent text-zinc-400 hover:border-[#2e2e33] hover:bg-[#141416] hover:text-zinc-100"
              )}
            >
              <Icon className="h-3.5 w-3.5" />
              <span className="hidden xl:inline">{t.label}</span>
            </button>
          );
        })}

        <div className="mx-1 h-4 w-px bg-[#222225]" />

        <button
          onClick={undo}
          disabled={undoCount === 0}
          title="Undo (Ctrl+Z)"
          className="flex h-6.5 w-6.5 items-center justify-center rounded-sm text-zinc-400 hover:bg-[#141416] hover:text-zinc-100 disabled:opacity-30"
        >
          <Undo2 className="h-3.5 w-3.5" />
        </button>
        <button
          onClick={redo}
          disabled={redoCount === 0}
          title="Redo (Ctrl+Shift+Z)"
          className="flex h-6.5 w-6.5 items-center justify-center rounded-sm text-zinc-400 hover:bg-[#141416] hover:text-zinc-100 disabled:opacity-30"
        >
          <Redo2 className="h-3.5 w-3.5" />
        </button>

        {(activeTool === "polyline" || activeTool === "polygon") && draftCount > 0 && (
          <div className="ml-2 flex items-center gap-1 border-l border-[#222225] pl-2">
            <span className="font-mono text-[11px] text-amber-400">{draftCount} pts</span>
            <button
              onClick={() => void commitDraftGeometry(activeTool)}
              className="flex h-6 items-center gap-1 rounded-sm border border-amber-600/60 bg-amber-600/20 px-2 font-mono text-[10px] font-medium text-amber-300 hover:bg-amber-600/30"
            >
              <Check className="h-3 w-3" /> Finish
            </button>
            <button
              onClick={clearDraftVertices}
              className="flex h-6 items-center rounded-sm border border-[#2e2e33] bg-[#141416] px-1.5 text-zinc-300 hover:bg-[#1f1f23]"
            >
              <X className="h-3 w-3" />
            </button>
          </div>
        )}
      </div>

      {/* Right: Camera Presets, Visibility, Profile, Save */}
      <div className="flex items-center gap-1.5">
        <div className="hidden items-center rounded-sm border border-[#222225] bg-black p-0.5 md:flex">
          {PRESETS.map((p) => (
            <button
              key={p.id}
              onClick={() => triggerCameraPreset(p.id)}
              className="h-5.5 rounded-sm px-1.5 font-mono text-[10px] font-semibold text-zinc-400 hover:bg-[#18181b] hover:text-zinc-100"
            >
              {p.label}
            </button>
          ))}
          <div className="mx-0.5 h-3.5 w-px bg-[#222225]" />
          <button
            onClick={toggleCameraProjection}
            title="Toggle Parallel (Orthographic) vs Perspective projection"
            className={cn(
              "h-5.5 rounded-sm px-1.5 font-mono text-[10px] font-semibold transition-colors",
              cameraProjection === "orthographic"
                ? "bg-amber-600/20 text-amber-400"
                : "text-zinc-400 hover:bg-[#18181b] hover:text-zinc-100"
            )}
          >
            {cameraProjection === "orthographic" ? "PARALLEL" : "PERSP"}
          </button>
        </div>

        <div className="flex items-center rounded-sm border border-[#222225] bg-black p-0.5">
          {CLOUD_MODES.map((m) => (
            <button
              key={m.id}
              onClick={() => setCloudDisplayMode(m.id)}
              title={m.tip}
              className={cn(
                "h-5.5 rounded-sm px-2 font-mono text-[10px] font-semibold transition-colors",
                cloudDisplayMode === m.id
                  ? "bg-amber-600/20 text-amber-400"
                  : "text-zinc-500 hover:text-zinc-200"
              )}
            >
              {m.label}
            </button>
          ))}
        </div>

        <button
          onClick={toggleSurveyPlanMode}
          title="Overhead 2D CAD Survey Plan (Orthographic Top View + Point Cloud Off)"
          className={cn(
            "flex h-6.5 items-center gap-1 rounded-sm border px-2 font-mono text-[10px] font-semibold transition-colors",
            surveyPlanMode
              ? "border-amber-600 bg-amber-600 text-black"
              : "border-[#222225] bg-[#111113] text-zinc-300 hover:border-amber-600/50 hover:text-amber-400"
          )}
        >
          <MapIcon className="h-3 w-3" />
          <span className="hidden lg:inline">Survey Plan</span>
        </button>

        <button
          onClick={toggleFlattenToGround}
          title="Flatten point cloud onto ground plane for flat top-down view (Shift+F)"
          className={cn(
            "flex h-6.5 items-center gap-1 rounded-sm border px-2 font-mono text-[10px] font-semibold transition-colors",
            flattenToGround
              ? "border-amber-600 bg-amber-600 text-black"
              : "border-[#222225] bg-[#111113] text-zinc-300 hover:border-amber-600/50 hover:text-amber-400"
          )}
        >
          <ArrowDownToLine className="h-3 w-3" />
          <span className="hidden lg:inline">Flatten</span>
        </button>

        <button
          onClick={() => setActiveTool(activeTool === "limit_box" ? "orbit" : "limit_box")}
          title="Drag a 3D Limit Box region to isolate/reveal point cloud inside it (X)"
          className={cn(
            "flex h-6.5 items-center gap-1 rounded-sm border px-2 font-mono text-[10px] font-semibold transition-colors",
            activeTool === "limit_box"
              ? "border-amber-600 bg-amber-600 text-black"
              : limitBox?.enabled
              ? "border-cyan-500/70 bg-cyan-500/20 text-cyan-300 hover:bg-cyan-500/30"
              : "border-[#222225] bg-[#111113] text-zinc-300 hover:border-cyan-500/50 hover:text-cyan-300"
          )}
        >
          <Crop className="h-3 w-3" />
          <span className="hidden lg:inline">Limit Box</span>
        </button>

        <div className="flex items-center gap-0.5">
          <button
            onClick={() => void toggleMeshVisible()}
            disabled={meshLoading}
            title="Build / toggle 2.5D Survey Surface TIN Mesh (road, curbs, ground)"
            className={cn(
              "flex h-6.5 items-center gap-1 rounded-sm border px-2 font-mono text-[10px] font-semibold transition-colors disabled:opacity-50",
              meshVisible && surfaceMesh
                ? "border-emerald-500/70 bg-emerald-500/20 text-emerald-300 hover:bg-emerald-500/30"
                : "border-[#222225] bg-[#111113] text-zinc-300 hover:border-emerald-500/50 hover:text-emerald-300"
            )}
          >
            {meshLoading ? (
              <Loader2 className="h-3 w-3 animate-spin" />
            ) : (
              <Triangle className="h-3 w-3" />
            )}
            <span className="hidden lg:inline">{meshLoading ? "Meshing..." : "Mesh"}</span>
          </button>

          {surfaceMesh && meshVisible && (
            <>
              <button
                onClick={toggleMeshWireframe}
                title="Toggle TIN / 3D mesh wireframe overlay"
                className={cn(
                  "h-6.5 rounded-sm border px-1.5 font-mono text-[10px] font-semibold transition-colors",
                  meshWireframe
                    ? "border-amber-600 bg-amber-600/25 text-amber-300"
                    : "border-[#222225] bg-[#111113] text-zinc-400 hover:text-zinc-200"
                )}
              >
                Wire
              </button>
              <button
                onClick={clearSurfaceMesh}
                title={`${surfaceMesh.mode === "open3d_3d" ? "Open3D 3D Mesh" : "Survey TIN"} • ${surfaceMesh.triangleCount.toLocaleString()} tris (${surfaceMesh.durationSec}s) — Click to clear mesh`}
                className="flex h-6.5 items-center gap-1 rounded-sm border border-[#222225] bg-[#111113] px-1.5 font-mono text-[9px] tabular-nums text-zinc-400 hover:border-rose-500/50 hover:text-rose-300"
              >
                <span>
                  {surfaceMesh.mode === "open3d_3d" ? "3D" : "TIN"}{" "}
                  {Math.max(1, Math.round(surfaceMesh.triangleCount / 1000))}K
                </span>
                <X className="h-2.5 w-2.5" />
              </button>
            </>
          )}
        </div>

        <button
          onClick={() => setShowFeatureLabels(!showFeatureLabels)}
          title="Toggle 3D CAD feature labels"
          className={cn(
            "flex h-6.5 items-center gap-1 rounded-sm border px-2 font-mono text-[10px] font-semibold transition-colors",
            showFeatureLabels
              ? "border-amber-600/60 bg-amber-600/20 text-amber-400"
              : "border-[#222225] bg-[#111113] text-zinc-400 hover:text-zinc-200"
          )}
        >
          <Tag className="h-3 w-3" />
          <span className="hidden lg:inline">Labels</span>
        </button>

        <button
          onClick={() => {
            if (profileSlice?.open) {
              closeProfileSlice();
            } else if (selectedGeom) {
              openProfileForGeometry(selectedGeom);
            }
          }}
          disabled={!selectedGeom && !profileSlice?.open}
          title="Toggle 2D Elevation Profile Slice"
          className={cn(
            "flex h-6.5 items-center gap-1 rounded-sm border px-2 font-mono text-[10px] font-semibold transition-colors disabled:opacity-30",
            profileSlice?.open
              ? "border-amber-600/60 bg-amber-600/20 text-amber-400"
              : "border-[#222225] bg-[#111113] text-zinc-400 hover:text-zinc-200"
          )}
        >
          <Activity className="h-3 w-3" />
          <span className="hidden lg:inline">Profile</span>
        </button>

        <button
          onClick={() => void saveLabels()}
          disabled={dirtyCount === 0 || savingLabels}
          className={cn(
            "flex h-6.5 items-center gap-1.5 rounded-sm border px-2.5 font-mono text-[11px] font-semibold transition-colors",
            dirtyCount > 0
              ? "border-amber-600 bg-amber-600 text-black hover:bg-amber-500"
              : "border-[#222225] bg-[#111113] text-zinc-500"
          )}
        >
          <Save className="h-3 w-3" />
          <span>{savingLabels ? "Saving..." : dirtyCount > 0 ? `Save (${dirtyCount})` : "Saved"}</span>
        </button>
      </div>
    </div>
  );
}
