"use client";

import React from "react";
import { Check, FastForward, Minimize2, Route, Sparkles, Undo2, X } from "lucide-react";
import { useShallow } from "zustand/react/shallow";

import { PillGroup, SmallBtn } from "@/components/ui/Mini";
import { computePolylineLength3D, TraceFeatureMode } from "@/lib/smartTrace";
import { formatLength } from "@/lib/units";
import { useLabelStore } from "@/stores/labelStore";
import { useViewerStore } from "@/stores/viewerStore";

const TRACE_MODES: { id: TraceFeatureMode; label: string; tip: string }[] = [
  { id: "manual", label: "Manual", tip: "Click raw 3D points without feature snapping" },
  { id: "curb_flowline", label: "Curb Flow", tip: "Snap to concave 90° bottom-of-curb gutter flowline across 3D cross-sections" },
  { id: "curb_top", label: "Top Curb", tip: "Snap to convex top-back-of-curb crest along vertical curb step" },
  { id: "pavement_edge", label: "Edge/Seam", tip: "Detect strongest RGB + intensity material seam (asphalt vs concrete/gravel)" },
  { id: "paint_stripe", label: "Stripe", tip: "Lock onto centerline of yellow/white road paint markings" },
  { id: "crack", label: "Crack", tip: "Track hairline dark low-intensity & micro-trough pavement cracks" },
];

const STEP_OPTIONS = [
  { id: 0.25, label: "0.25m" },
  { id: 0.55, label: "0.55m" },
  { id: 1.0, label: "1.0m" },
];

export function TraceHud() {
  const { activeTool, displayUnit } = useViewerStore(
    useShallow((s) => ({ activeTool: s.activeTool, displayUnit: s.displayUnit }))
  );
  const {
    traceMode,
    traceStepM,
    traceStatusMsg,
    draftVertices,
    setTraceMode,
    setTraceStepM,
    runAutoFollowDraft,
    popDraftVertex,
    smoothDraftVertices,
    simplifyDraftVertices,
    commitDraftGeometry,
    clearDraftVertices,
  } = useLabelStore(
    useShallow((s) => ({
      traceMode: s.traceMode,
      traceStepM: s.traceStepM,
      traceStatusMsg: s.traceStatusMsg,
      draftVertices: s.draftVertices,
      setTraceMode: s.setTraceMode,
      setTraceStepM: s.setTraceStepM,
      runAutoFollowDraft: s.runAutoFollowDraft,
      popDraftVertex: s.popDraftVertex,
      smoothDraftVertices: s.smoothDraftVertices,
      simplifyDraftVertices: s.simplifyDraftVertices,
      commitDraftGeometry: s.commitDraftGeometry,
      clearDraftVertices: s.clearDraftVertices,
    }))
  );

  if (activeTool !== "polyline" && activeTool !== "polygon") return null;

  const isPolygon = activeTool === "polygon";
  const canCommit = draftVertices.length >= (isPolygon ? 3 : 2);
  const snappedStep = STEP_OPTIONS.find((o) => Math.abs(traceStepM - o.id) < 0.05)?.id ?? 0.55;

  return (
    <div className="pointer-events-auto absolute bottom-11 left-1/2 z-30 flex -translate-x-1/2 flex-col gap-1.5 rounded-sm border border-cyan-500/45 bg-[#0a0a0d]/95 px-3 py-2 font-mono text-[11px] text-zinc-200 shadow-2xl">
      <div className="flex flex-wrap items-center gap-2">
        <div className="flex items-center gap-1.5 text-cyan-300">
          <Route className="h-3.5 w-3.5" />
          <span className="text-[10px] font-bold tracking-wider">
            {isPolygon ? "SMART POLYGON" : "SMART TRACE"}
          </span>
        </div>

        <PillGroup
          items={TRACE_MODES}
          value={traceMode}
          onChange={setTraceMode}
          activeClass="bg-cyan-500/25 text-cyan-200 border border-cyan-500/50"
        />

        {traceMode !== "manual" && (
          <div className="flex items-center gap-0.5 rounded-sm border border-[#25252b] bg-black p-0.5" title="Cross-section vertex sampling interval">
            <span className="px-1 text-[9px] text-zinc-500">STEP</span>
            <PillGroup items={STEP_OPTIONS} value={snappedStep} onChange={setTraceStepM} className="border-0 p-0" />
          </div>
        )}

        <div className="ml-auto flex items-center gap-2 text-[10px] tabular-nums">
          <span className="font-semibold text-amber-400">{draftVertices.length} pts</span>
          {draftVertices.length >= 2 && (
            <span className="text-zinc-400">{formatLength(computePolylineLength3D(draftVertices), displayUnit, 2)}</span>
          )}
        </div>
      </div>

      <div className="flex flex-wrap items-center gap-1.5 border-t border-[#1e1e24] pt-1.5">
        {draftVertices.length < 2 ? (
          <span className="text-[10px] text-zinc-400">
            {traceMode === "manual"
              ? "Click vertices directly on the cloud • Right-click or Enter to finish"
              : "Click 2 points along the curb/stripe/crack to set heading, then press Tab to Auto-Follow"}
          </span>
        ) : (
          <>
            {traceMode !== "manual" && (
              <SmallBtn tone="cyan" active onClick={runAutoFollowDraft} title="March forward automatically along detected feature cross-sections (Tab)">
                <FastForward className="h-3 w-3" /> Auto-Follow [Tab]
              </SmallBtn>
            )}
            <SmallBtn onClick={smoothDraftVertices} disabled={draftVertices.length < 3} title="Corner-preserving 3D smooth (keeps bends > 35° crisp)">
              <Sparkles className="h-3 w-3 text-cyan-400" /> Smooth
            </SmallBtn>
            <SmallBtn onClick={simplifyDraftVertices} disabled={draftVertices.length < 3} title="Ramer-Douglas-Peucker 3D vertex thinning">
              <Minimize2 className="h-3 w-3 text-amber-400" /> Simplify
            </SmallBtn>
          </>
        )}

        <div className="ml-auto flex items-center gap-1.5">
          {traceStatusMsg && <span className="text-[10px] text-emerald-400">{traceStatusMsg}</span>}
          <SmallBtn onClick={popDraftVertex} disabled={draftVertices.length === 0} title="Undo last trace step (Ctrl+Z / Backspace)">
            <Undo2 className="h-3 w-3" /> Undo
          </SmallBtn>
          <SmallBtn
            tone="emerald"
            active
            onClick={() => void commitDraftGeometry(activeTool)}
            disabled={!canCommit}
            title={`Commit CAD ${isPolygon ? "Polygon" : "Polyline"} (Enter / Double-click)`}
          >
            <Check className="h-3 w-3" /> Finish [Enter]
          </SmallBtn>
          <SmallBtn tone="rose" onClick={clearDraftVertices} disabled={draftVertices.length === 0} title="Cancel draft (Esc)">
            <X className="h-3 w-3" />
          </SmallBtn>
        </div>
      </div>
    </div>
  );
}
