"use client";

import React from "react";
import { ArrowLeftRight, Check, FastForward, Link2, MoveRight, Rows3, X } from "lucide-react";
import { useShallow } from "zustand/react/shallow";

import { PillGroup, SmallBtn } from "@/components/ui/Mini";
import { formatLength } from "@/lib/units";
import { useLabelStore } from "@/stores/labelStore";
import { useViewerStore } from "@/stores/viewerStore";

const STEP_VALS_M = [0.3048, 0.6096, 1.2192] as const;
const REACH_VALS_M = [4.572, 9.144, 18.288] as const;

const MODE_OPTIONS: { id: "line_extend" | "multiline_extend"; label: string; tip: string }[] = [
  { id: "line_extend", label: "Line [T]", tip: "Extend a single polyline along the 3D point cloud feature" },
  { id: "multiline_extend", label: "Multi [U]", tip: "Extend parallel curb, gutter & lane line bundles together" },
];

export function LineExtendHud() {
  const { activeTool, setActiveTool, displayUnit } = useViewerStore(
    useShallow((s) => ({
      activeTool: s.activeTool,
      setActiveTool: s.setActiveTool,
      displayUnit: s.displayUnit,
    }))
  );

  const {
    extendTargets,
    extendPreview,
    extendStepM,
    extendMaxDistM,
    extendLockSpacing,
    extendAutoGroup,
    initExtendFromSelection,
    removeExtendTarget,
    flipExtendEnds,
    clearExtendSession,
    setExtendStepM,
    setExtendMaxDistM,
    setExtendLockSpacing,
    setExtendAutoGroup,
    refreshExtendPreview,
    commitExtendPreview,
  } = useLabelStore(
    useShallow((s) => ({
      extendTargets: s.extendTargets,
      extendPreview: s.extendPreview,
      extendStepM: s.extendStepM,
      extendMaxDistM: s.extendMaxDistM,
      extendLockSpacing: s.extendLockSpacing,
      extendAutoGroup: s.extendAutoGroup,
      initExtendFromSelection: s.initExtendFromSelection,
      removeExtendTarget: s.removeExtendTarget,
      flipExtendEnds: s.flipExtendEnds,
      clearExtendSession: s.clearExtendSession,
      setExtendStepM: s.setExtendStepM,
      setExtendMaxDistM: s.setExtendMaxDistM,
      setExtendLockSpacing: s.setExtendLockSpacing,
      setExtendAutoGroup: s.setExtendAutoGroup,
      refreshExtendPreview: s.refreshExtendPreview,
      commitExtendPreview: s.commitExtendPreview,
    }))
  );

  if (activeTool !== "line_extend" && activeTool !== "multiline_extend") return null;

  const isMulti = activeTool === "multiline_extend";
  const stepOptions = STEP_VALS_M.map((m) => ({
    id: m,
    label: formatLength(m, displayUnit, displayUnit === "m" ? 2 : 1).replace(" ", ""),
  }));
  const reachOptions = REACH_VALS_M.map((m) => ({
    id: m,
    label: formatLength(m, displayUnit, displayUnit === "m" ? 1 : 0).replace(" ", ""),
  }));
  const snappedStep = STEP_VALS_M.reduce((best, cur) => (Math.abs(cur - extendStepM) < Math.abs(best - extendStepM) ? cur : best), STEP_VALS_M[1]);
  const snappedReach = REACH_VALS_M.reduce((best, cur) => (Math.abs(cur - extendMaxDistM) < Math.abs(best - extendMaxDistM) ? cur : best), REACH_VALS_M[1]);

  const validTracks = extendPreview?.tracks.filter((t) => t.added.length > 0) ?? [];
  const hasBridge = validTracks.some((t) => t.stopReason === "bridged");
  const canCommit = validTracks.length > 0;
  const visibleChips = extendTargets.slice(0, 3);
  const extraChipCount = Math.max(0, extendTargets.length - visibleChips.length);

  return (
    <div className="pointer-events-auto absolute bottom-2.5 left-1/2 z-30 flex w-[calc(100%-16px)] max-w-[780px] -translate-x-1/2 flex-col gap-1 rounded-sm border border-emerald-500/45 bg-[#0a0a0d]/95 px-2.5 py-1.5 font-mono text-[10px] text-zinc-200 shadow-2xl">
      <div className="flex flex-wrap items-center gap-1.5">
        <div className="flex items-center gap-1 text-emerald-300">
          {isMulti ? <Rows3 className="h-3.5 w-3.5" /> : <MoveRight className="h-3.5 w-3.5" />}
          <span className="hidden font-bold tracking-wider sm:inline">
            {isMulti ? "MULTI-EXTEND" : "LINE EXTEND"}
          </span>
        </div>

        <PillGroup
          items={MODE_OPTIONS}
          value={activeTool}
          onChange={(nextMode) => {
            setActiveTool(nextMode);
            initExtendFromSelection(nextMode === "multiline_extend");
          }}
          activeClass="bg-emerald-500/25 text-emerald-200 border border-emerald-500/50"
        />

        <div className="flex items-center gap-0.5 rounded-sm border border-[#25252b] bg-black p-0.5" title="Station sampling step along cloud feature">
          <span className="px-1 text-[9px] text-zinc-500">STEP</span>
          <PillGroup items={stepOptions} value={snappedStep} onChange={setExtendStepM} className="border-0 p-0" />
        </div>

        <div className="flex items-center gap-0.5 rounded-sm border border-[#25252b] bg-black p-0.5" title="Maximum auto-extend march reach">
          <span className="px-1 text-[9px] text-zinc-500">REACH</span>
          <PillGroup items={reachOptions} value={snappedReach} onChange={setExtendMaxDistM} className="border-0 p-0" />
        </div>

        {isMulti && (
          <div className="flex items-center gap-1">
            <SmallBtn
              tone="cyan"
              active={extendAutoGroup}
              onClick={() => setExtendAutoGroup(!extendAutoGroup)}
              title="Automatically bundle nearby parallel corridor lines (curb, flowline, EOP, stripes)"
            >
              Auto-Group
            </SmallBtn>
            <SmallBtn
              tone={extendLockSpacing ? "amber" : "cyan"}
              active
              onClick={() => setExtendLockSpacing(!extendLockSpacing)}
              title={
                extendLockSpacing
                  ? "Rigid Offset: maintain exact initial transverse spacing"
                  : "Cloud-Lock: snap each companion line onto cloud edges (±0.6 ft clamp)"
              }
            >
              {extendLockSpacing ? "Rigid" : "Cloud-Lock"}
            </SmallBtn>
          </div>
        )}

        <div className="ml-auto flex items-center gap-1.5 whitespace-nowrap text-[10px] tabular-nums">
          <span className="font-semibold text-emerald-300">
            {extendTargets.length} line{extendTargets.length === 1 ? "" : "s"}
          </span>
          {extendPreview && extendPreview.totalAddedLengthM > 0 && (
            <span className="text-amber-300">
              +{formatLength(extendPreview.totalAddedLengthM, displayUnit, 1)} • {extendPreview.stationCount} stns
            </span>
          )}
          {hasBridge && (
            <span className="inline-flex items-center gap-0.5 rounded-sm border border-emerald-500/60 bg-emerald-500/20 px-1 py-0.5 text-[9px] font-bold text-emerald-300">
              <Link2 className="h-2.5 w-2.5" /> BRIDGE
            </span>
          )}
        </div>
      </div>

      <div className="flex flex-wrap items-center gap-1.5 border-t border-[#1e1e24] pt-1">
        {extendTargets.length === 0 ? (
          <span className="text-[10px] text-zinc-400">
            Click any polyline endpoint to extend • Hover cloud to steer or press Tab/Enter • Shift+Click adds parallel lines
          </span>
        ) : (
          <div className="flex min-w-0 flex-wrap items-center gap-1">
            {visibleChips.map((t) => (
              <span
                key={t.geomId}
                className="inline-flex items-center gap-1 rounded-sm border border-emerald-500/35 bg-[#111318] px-1.5 py-0.5 text-[10px] text-zinc-200"
              >
                <span className="max-w-[110px] truncate">{t.label}</span>
                <span className="rounded bg-black px-1 text-[9px] uppercase text-cyan-300">{t.end === "start" ? "S" : "E"}</span>
                <button
                  type="button"
                  onClick={() => removeExtendTarget(t.geomId)}
                  className="text-zinc-500 hover:text-rose-400"
                  title="Remove from extend bundle"
                >
                  <X className="h-2.5 w-2.5" />
                </button>
              </span>
            ))}
            {extraChipCount > 0 && (
              <span className="rounded-sm border border-[#25252b] bg-[#111318] px-1.5 py-0.5 text-[9px] text-cyan-300">
                +{extraChipCount} more
              </span>
            )}
          </div>
        )}

        <div className="ml-auto flex flex-wrap items-center gap-1">
          {extendTargets.length > 0 && (
            <>
              <SmallBtn onClick={flipExtendEnds} title="Flip extension end start/end [R]">
                <ArrowLeftRight className="h-3 w-3 text-amber-400" /> Flip [R]
              </SmallBtn>
              <SmallBtn
                tone="cyan"
                active
                onClick={() => {
                  if (extendPreview && !extendPreview.guided && canCommit) {
                    void commitExtendPreview();
                  } else {
                    refreshExtendPreview(null);
                  }
                }}
                title="Auto-Extend & chain along 3D corridor [Tab]"
              >
                <FastForward className="h-3 w-3" /> Auto [Tab]
              </SmallBtn>
              <SmallBtn
                tone="emerald"
                active
                onClick={() => void commitExtendPreview()}
                disabled={!canCommit}
                title="Commit previewed extension [Enter]"
              >
                <Check className="h-3 w-3" /> Commit [Enter]
              </SmallBtn>
              <SmallBtn tone="rose" onClick={clearExtendSession} title="Clear extend targets [Esc]">
                <X className="h-3 w-3" />
              </SmallBtn>
            </>
          )}
        </div>
      </div>
    </div>
  );
}
