"use client";

import React, { useState } from "react";
import { Box, Check, Eraser, Loader2, Pentagon, RotateCcw, Route, Sparkles, Tag, Trash2, Undo2, Wand2, X } from "lucide-react";
import { useShallow } from "zustand/react/shallow";

import { PillGroup, SmallBtn } from "@/components/ui/Mini";
import { api } from "@/lib/api";
import { findClassDef } from "@/lib/classes";
import { fitOBBFromIndices, fitPolygonFromIndices, fitPolylineFromIndices, MagicMode } from "@/lib/magicSelect";
import { formatLength } from "@/lib/units";
import { formatNumber } from "@/lib/utils";
import { useLabelStore } from "@/stores/labelStore";
import { useViewerStore } from "@/stores/viewerStore";

const MAGIC_MODES: { id: MagicMode; label: string; tip: string }[] = [
  { id: "auto", label: "Auto", tip: "Automatically detect object vs paint marking vs ground patch" },
  { id: "object", label: "Object", tip: "Grab contiguous 3D object above ground (signs, poles, hydrants, cars)" },
  { id: "paint", label: "Paint Mark", tip: "Flood-fill same-color planar stripe / pavement marking" },
  { id: "surface", label: "Surface", tip: "Planar normal-similarity region grow (walls, curbs, roof slopes)" },
];

export function MagicHud() {
  const s = useViewerStore(
    useShallow((st) => ({
      activeTool: st.activeTool,
      magicMode: st.magicMode,
      magicTolerance: st.magicTolerance,
      magicInfillEnabled: st.magicInfillEnabled,
      magicSelectedIndices: st.magicSelectedIndices,
      magicSelectionMeta: st.magicSelectionMeta,
      magicErasedCount: st.magicErasedCount,
      magicUndoStack: st.magicUndoStack,
      magicSaving: st.magicSaving,
      detailEnabled: st.detailEnabled,
      detailCloudData: st.detailCloudData,
      cloudData: st.cloudData,
      activePointCloud: st.activePointCloud,
      displayUnit: st.displayUnit,
      setMagicMode: st.setMagicMode,
      setMagicInfillEnabled: st.setMagicInfillEnabled,
      rerunMagicWithTolerance: st.rerunMagicWithTolerance,
      clearMagicSelection: st.clearMagicSelection,
      magicEraseSelected: st.magicEraseSelected,
      undoMagicErase: st.undoMagicErase,
      restoreAllMagicErased: st.restoreAllMagicErased,
      commitMagicToBackend: st.commitMagicToBackend,
    }))
  );
  const { classes, activeClass } = useLabelStore(
    useShallow((st) => ({ classes: st.classes, activeClass: st.activeClass }))
  );

  const [fittingKind, setFittingKind] = useState<string | null>(null);
  const [savedToast, setSavedToast] = useState<string | null>(null);

  if (s.activeTool !== "magic" && s.magicSelectedIndices.length === 0 && s.magicErasedCount === 0) return null;

  const activeCloud = s.detailEnabled && s.detailCloudData ? s.detailCloudData : s.cloudData;
  const activeDef = findClassDef(classes, activeClass) || classes[0];
  const notify = (msg: string) => {
    setSavedToast(msg);
    setTimeout(() => setSavedToast(null), 3500);
  };

  const handleLabelSelection = () => {
    if (!activeCloud || s.magicSelectedIndices.length === 0) return;
    const lState = useLabelStore.getState();
    if (!s.detailEnabled) {
      lState.applyPointLabels(s.magicSelectedIndices, activeClass, true);
      notify(`Labeled ${formatNumber(s.magicSelectedIndices.length)} pts → ${activeDef.name}`);
      return;
    }
    const mainIdx = useViewerStore.getState().spatialIndex;
    if (!mainIdx || !s.detailCloudData) return;
    const pos = s.detailCloudData.positions;
    const mapped = new Set<number>();
    for (const di of s.magicSelectedIndices) {
      const o = di * 3;
      for (const h of mainIdx.radiusQuery(pos[o], pos[o + 1], pos[o + 2], 0.25)) mapped.add(h);
    }
    if (mapped.size > 0) {
      lState.applyPointLabels(Array.from(mapped), activeClass, true);
      notify(`Labeled ${formatNumber(mapped.size)} main pts → ${activeDef.name}`);
    } else {
      notify("No matching overview pts nearby");
    }
  };

  const handleFitGeometry = async (kind: "obb" | "polygon" | "polyline") => {
    if (!activeCloud || !s.activePointCloud || s.magicSelectedIndices.length < 3 || fittingKind) return;
    setFittingKind(kind);
    try {
      const lState = useLabelStore.getState();
      const base = { annotator_id: lState.activeAnnotatorId, annotation_type: kind, class_id: activeClass, label: activeDef.name };
      const geom =
        kind === "obb"
          ? fitOBBFromIndices(s.magicSelectedIndices, activeCloud.positions)
          : {
              vertices:
                kind === "polygon"
                  ? fitPolygonFromIndices(s.magicSelectedIndices, activeCloud.positions)
                  : fitPolylineFromIndices(s.magicSelectedIndices, activeCloud.positions),
              feature_type: "magic_fit",
            };
      const created = await api.createGeometry(s.activePointCloud.id, { ...base, geometry: geom });
      await lState.loadGeometries(s.activePointCloud.id);
      lState.recordCreatedGeometry(created);
      lState.selectGeometry(created.id);
      notify(`Created ${kind.toUpperCase()} (${activeDef.name})`);
    } finally {
      setFittingKind(null);
    }
  };

  return (
    <div className="pointer-events-auto absolute bottom-11 left-1/2 z-30 flex -translate-x-1/2 flex-col gap-1.5 rounded-sm border border-fuchsia-500/45 bg-[#0a0a0d]/95 px-3 py-2 font-mono text-[11px] text-zinc-200 shadow-2xl">
      <div className="flex flex-wrap items-center gap-2">
        <div className="flex items-center gap-1.5 text-fuchsia-300">
          <Wand2 className="h-3.5 w-3.5" />
          <span className="text-[10px] font-bold tracking-wider">MAGIC GRAB / ERASER</span>
        </div>

        <PillGroup
          items={MAGIC_MODES}
          value={s.magicMode}
          onChange={s.setMagicMode}
          activeClass="bg-fuchsia-500/25 text-fuchsia-200 border border-fuchsia-500/50"
        />

        <label className="flex items-center gap-1.5 text-[10px] text-zinc-400" title="Region-growing tolerance (color, planarity & spacing gap)">
          TOL
          <input
            type="range"
            min={0.05}
            max={1.0}
            step={0.05}
            value={s.magicTolerance}
            onChange={(e) => s.rerunMagicWithTolerance(parseFloat(e.target.value))}
            className="w-20 accent-fuchsia-400"
          />
          <span className="w-7 text-right text-zinc-200 tabular-nums">{s.magicTolerance.toFixed(2)}</span>
        </label>

        <button
          type="button"
          onClick={() => s.setMagicInfillEnabled(!s.magicInfillEnabled)}
          title="Synthesize matching ground surface points where an object is erased"
          className={`flex items-center gap-1 rounded-sm border px-2 py-0.5 text-[10px] font-semibold transition-colors ${
            s.magicInfillEnabled ? "border-emerald-500/50 bg-emerald-500/15 text-emerald-300" : "border-[#25252b] bg-[#141418] text-zinc-500"
          }`}
        >
          <Sparkles className="h-3 w-3" /> Fill Ground
        </button>

        {s.magicSelectionMeta && (
          <div className="ml-auto flex items-center gap-2 text-[10px] tabular-nums">
            <span className="rounded-sm bg-fuchsia-500/15 px-1.5 py-0.5 font-semibold text-fuchsia-200">
              {formatNumber(s.magicSelectionMeta.count)} pts · {s.magicSelectionMeta.resolvedMode.toUpperCase()}
            </span>
            <span className="text-zinc-400">
              {formatLength(s.magicSelectionMeta.size[0], s.displayUnit, 1)} ×{" "}
              {formatLength(s.magicSelectionMeta.size[1], s.displayUnit, 1)} ×{" "}
              {formatLength(s.magicSelectionMeta.size[2], s.displayUnit, 1)}
            </span>
          </div>
        )}
      </div>

      <div className="flex flex-wrap items-center gap-1.5 border-t border-[#1e1e24] pt-1.5">
        {s.magicSelectedIndices.length === 0 ? (
          <span className="text-[10px] text-zinc-400">
            Click object or stripe to grab • <span className="text-zinc-200">Shift+Click</span> add •{" "}
            <span className="text-zinc-200">Alt+Click</span> subtract
          </span>
        ) : (
          <>
            <SmallBtn tone="rose" active onClick={s.magicEraseSelected} title="Magic Erase selection (+ Ground Infill if enabled) [Delete]">
              <Eraser className="h-3 w-3" /> Erase [Delete]
            </SmallBtn>
            <SmallBtn tone="amber" active onClick={handleLabelSelection} title={`Assign grabbed points to active class (${activeDef.name})`}>
              <Tag className="h-3 w-3" /> Label ({activeDef.name})
            </SmallBtn>
            <SmallBtn tone="cyan" onClick={() => void handleFitGeometry("obb")} disabled={Boolean(fittingKind)} title="Fit tight 3D Oriented Bounding Box">
              {fittingKind === "obb" ? <Loader2 className="h-3 w-3 animate-spin" /> : <Box className="h-3 w-3" />} +Box
            </SmallBtn>
            <SmallBtn tone="cyan" onClick={() => void handleFitGeometry("polygon")} disabled={Boolean(fittingKind)} title="Fit 2.5D polygon outline">
              {fittingKind === "polygon" ? <Loader2 className="h-3 w-3 animate-spin" /> : <Pentagon className="h-3 w-3" />} +Poly
            </SmallBtn>
            <SmallBtn tone="cyan" onClick={() => void handleFitGeometry("polyline")} disabled={Boolean(fittingKind)} title="Fit linear stripe / hairline centerline">
              {fittingKind === "polyline" ? <Loader2 className="h-3 w-3 animate-spin" /> : <Route className="h-3 w-3" />} +Line
            </SmallBtn>
            <SmallBtn onClick={s.clearMagicSelection} title="Clear selection (Esc)">
              <X className="h-3 w-3" />
            </SmallBtn>
          </>
        )}

        <div className="ml-auto flex items-center gap-1.5">
          {savedToast && <span className="text-[10px] text-emerald-400">{savedToast}</span>}
          {s.magicErasedCount > 0 && (
            <>
              <span className="text-[10px] text-amber-300 tabular-nums">{formatNumber(s.magicErasedCount)} erased</span>
              <SmallBtn onClick={s.undoMagicErase} disabled={s.magicUndoStack.length === 0} title="Undo magic erase (Ctrl+Z)">
                <Undo2 className="h-3 w-3" /> Undo
              </SmallBtn>
              <SmallBtn onClick={s.restoreAllMagicErased}>
                <RotateCcw className="h-3 w-3" /> Restore
              </SmallBtn>
              <SmallBtn
                tone="emerald"
                active
                disabled={s.magicSaving}
                onClick={async () => {
                  const ok = await s.commitMagicToBackend();
                  if (ok) notify("Saved clean cloud to tile!");
                }}
              >
                {s.magicSaving ? <Loader2 className="h-3 w-3 animate-spin" /> : <Check className="h-3 w-3" />} Save Clean Cloud
              </SmallBtn>
            </>
          )}
          {s.magicErasedCount === 0 && s.magicSelectedIndices.length > 0 && (
            <SmallBtn onClick={s.clearMagicSelection}>
              <Trash2 className="h-3 w-3" /> Clear
            </SmallBtn>
          )}
        </div>
      </div>
    </div>
  );
}
