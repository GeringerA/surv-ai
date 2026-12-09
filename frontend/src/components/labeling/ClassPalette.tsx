"use client";

import React, { useMemo, useState } from "react";
import { Check, Eraser, Eye, EyeOff, Magnet, Paintbrush, Plus, RotateCcw, Route, SquareDashedBottom, Trash2, X } from "lucide-react";
import { useShallow } from "zustand/react/shallow";

import { findClassDef, MAX_CLASSES } from "@/lib/classes";
import { formatLength } from "@/lib/units";
import { cn, formatNumber } from "@/lib/utils";
import { useLabelStore } from "@/stores/labelStore";
import { useViewerStore } from "@/stores/viewerStore";

const PRESET_SWATCHES = ["#f97316", "#38bdf8", "#a855f7", "#84cc16", "#f43f5e", "#14b8a6", "#eab308", "#ec4899", "#fb7185", "#22d3ee"];

export function ClassPalette() {
  const v = useViewerStore(
    useShallow((s) => ({
      cloudData: s.cloudData,
      labelRevision: s.labelRevision,
      visibleClasses: s.visibleClasses,
      toggleClassVisibility: s.toggleClassVisibility,
      labelOverlayEnabled: s.labelOverlayEnabled,
      labelOverlayOpacity: s.labelOverlayOpacity,
      toggleLabelOverlay: s.toggleLabelOverlay,
      setLabelOverlayOpacity: s.setLabelOverlayOpacity,
      displayUnit: s.displayUnit,
    }))
  );
  const l = useLabelStore(
    useShallow((s) => ({
      classes: s.classes,
      createCustomClass: s.createCustomClass,
      deleteCustomClass: s.deleteCustomClass,
      activeClass: s.activeClass,
      setActiveClass: s.setActiveClass,
      brushRadius: s.brushRadius,
      setBrushRadius: s.setBrushRadius,
      brushMode: s.brushMode,
      setBrushMode: s.setBrushMode,
      snapToClass: s.snapToClass,
      setSnapToClass: s.setSnapToClass,
      orthoSnapEnabled: s.orthoSnapEnabled,
      setOrthoSnapEnabled: s.setOrthoSnapEnabled,
      autoTraceEnabled: s.autoTraceEnabled,
      setAutoTraceEnabled: s.setAutoTraceEnabled,
      clearAllLabels: s.clearAllLabels,
      savingLabels: s.savingLabels,
    }))
  );

  const [addOpen, setAddOpen] = useState(false);
  const [newName, setNewName] = useState("");
  const [newColor, setNewColor] = useState(PRESET_SWATCHES[0]);
  const [newCadLayer, setNewCadLayer] = useState("");
  const [addBusy, setAddBusy] = useState(false);
  const [addError, setAddError] = useState<string | null>(null);

  const counts = useMemo(() => {
    const out = new Int32Array(MAX_CLASSES);
    if (!v.cloudData) return out;
    const cls = v.cloudData.classification;
    for (let i = 0; i < cls.length; i++) if (cls[i] < out.length) out[cls[i]]++;
    return out;
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [v.cloudData, v.labelRevision]);

  const handleAddClass = async (e?: React.FormEvent) => {
    e?.preventDefault();
    const trimmed = newName.trim();
    if (!trimmed || addBusy) return;
    setAddBusy(true);
    setAddError(null);
    try {
      await l.createCustomClass({ name: trimmed, hex_color: newColor, cad_layer: newCadLayer.trim() || undefined });
      setNewName("");
      setNewCadLayer("");
      setAddOpen(false);
      setNewColor(PRESET_SWATCHES[(PRESET_SWATCHES.indexOf(newColor) + 1) % PRESET_SWATCHES.length]);
    } catch (err) {
      setAddError(err instanceof Error ? err.message : String(err));
    } finally {
      setAddBusy(false);
    }
  };

  const activeDef = findClassDef(l.classes, l.activeClass);
  const snapToggles = [
    { label: "KD-Tree Class Snap", Icon: Magnet, checked: l.snapToClass, onChange: l.setSnapToClass },
    { label: "90° Building Corners", Icon: SquareDashedBottom, checked: l.orthoSnapEnabled, onChange: l.setOrthoSnapEnabled },
    { label: "Auto-Trace Path", Icon: Route, checked: l.autoTraceEnabled, onChange: l.setAutoTraceEnabled },
  ];

  return (
    <div className="flex h-full w-64 shrink-0 flex-col border-r border-[#222225] bg-[#0a0a0a] text-zinc-200">
      <div className="flex items-center justify-between border-b border-[#222225] px-3 py-2">
        <span className="font-mono text-[10px] font-semibold uppercase tracking-wider text-zinc-400">
          Classes ({l.classes.length}/{MAX_CLASSES})
        </span>
        <div className="flex items-center gap-1">
          <button
            type="button"
            onClick={() => {
              setAddError(null);
              setAddOpen((o) => !o);
            }}
            disabled={l.classes.length >= MAX_CLASSES}
            title="Add a custom survey class (up to 32 total classes)"
            className={cn(
              "flex items-center gap-0.5 rounded-sm border px-1.5 py-0.5 font-mono text-[10px] font-semibold transition-colors disabled:opacity-40",
              addOpen ? "border-emerald-500/70 bg-emerald-500/20 text-emerald-300" : "border-emerald-500/40 bg-emerald-500/10 text-emerald-300 hover:bg-emerald-500/20"
            )}
          >
            <Plus className="h-2.5 w-2.5" /> Add
          </button>
          <button
            onClick={() => void l.clearAllLabels()}
            disabled={!v.cloudData || l.savingLabels}
            title="Reset all point labels to Unclassified (0) to label raw scan from scratch (Ctrl+Z undoes)"
            className="flex items-center gap-1 rounded-sm border border-[#2e2e33] bg-[#141416] px-1.5 py-0.5 font-mono text-[10px] text-zinc-300 hover:border-amber-600/60 hover:text-amber-400 disabled:opacity-40"
          >
            <RotateCcw className="h-2.5 w-2.5" /> Raw
          </button>
        </div>
      </div>

      {addOpen && (
        <form onSubmit={(e) => void handleAddClass(e)} className="space-y-2 border-b border-[#222225] bg-[#101014] p-2.5 text-[11px]">
          <div className="flex items-center justify-between font-mono text-[10px] font-semibold text-emerald-300">
            <span>NEW SURVEY CLASS</span>
            <button type="button" onClick={() => setAddOpen(false)} className="text-zinc-500 hover:text-zinc-200">
              <X className="h-3 w-3" />
            </button>
          </div>
          <input
            type="text"
            autoFocus
            placeholder="e.g. Paint Mark, Manhole..."
            value={newName}
            onChange={(e) => setNewName(e.target.value)}
            className="w-full rounded-sm border border-[#323238] bg-[#0a0a0d] px-2 py-1 text-[11px] text-zinc-100 outline-none focus:border-emerald-500"
          />
          <div className="flex items-center gap-1">
            {PRESET_SWATCHES.map((sw) => (
              <button
                key={sw}
                type="button"
                onClick={() => setNewColor(sw)}
                className={cn("h-4 w-4 rounded-[2px] border transition-transform", newColor === sw ? "scale-110 border-white ring-1 ring-white/60" : "border-white/20")}
                style={{ backgroundColor: sw }}
                title={sw}
              />
            ))}
            <input
              type="color"
              value={newColor}
              onChange={(e) => setNewColor(e.target.value)}
              className="ml-auto h-5 w-6 cursor-pointer rounded-sm border border-[#323238] bg-transparent p-0"
              title="Custom hex color"
            />
          </div>
          <input
            type="text"
            placeholder="CAD Layer (auto if blank)"
            value={newCadLayer}
            onChange={(e) => setNewCadLayer(e.target.value)}
            className="w-full rounded-sm border border-[#2a2a30] bg-[#0a0a0d] px-2 py-1 font-mono text-[10px] text-zinc-300 outline-none focus:border-emerald-500"
          />
          {addError && <div className="font-mono text-[10px] text-rose-400">{addError}</div>}
          <div className="flex gap-1.5">
            <button
              type="submit"
              disabled={!newName.trim() || addBusy}
              className="flex flex-1 items-center justify-center gap-1 rounded-sm bg-emerald-600 py-1 font-mono text-[10px] font-semibold text-black hover:bg-emerald-500 disabled:opacity-40"
            >
              <Check className="h-3 w-3" /> {addBusy ? "Saving..." : "Add Class"}
            </button>
            <button
              type="button"
              onClick={() => setAddOpen(false)}
              className="rounded-sm border border-[#323238] bg-[#141418] px-2.5 py-1 font-mono text-[10px] text-zinc-400 hover:text-zinc-200"
            >
              Cancel
            </button>
          </div>
        </form>
      )}

      <div className="flex-1 space-y-0.5 overflow-y-auto p-1.5">
        {l.classes.map((c) => {
          const selected = l.activeClass === c.id;
          const visible = v.visibleClasses[c.id] !== false;
          return (
            <div
              key={c.id}
              onClick={() => l.setActiveClass(c.id)}
              title={`${c.name} (${c.cadLayer})`}
              className={cn(
                "flex cursor-pointer items-center justify-between rounded-sm border px-2 py-1 text-xs transition-colors",
                selected ? "border-amber-600 bg-amber-600/10 text-zinc-100" : "border-transparent hover:bg-[#141416] text-zinc-300",
                !visible && "opacity-45"
              )}
            >
              <div className="flex min-w-0 items-center gap-2">
                <span className="h-2.5 w-2.5 shrink-0 rounded-[2px]" style={{ backgroundColor: c.hexColor }} />
                <span className="truncate font-medium">{c.name}</span>
              </div>
              <div className="flex shrink-0 items-center gap-1 font-mono text-[10px]">
                <span className="text-zinc-500 tabular-nums">{formatNumber(counts[c.id] || 0)}</span>
                <span className="w-3 text-center text-zinc-600">{c.shortcut}</span>
                {c.isCustom && (
                  <button
                    type="button"
                    onClick={(e) => {
                      e.stopPropagation();
                      void l.deleteCustomClass(c.id);
                    }}
                    title="Delete custom class"
                    className="rounded p-0.5 text-zinc-500 hover:text-rose-400"
                  >
                    <Trash2 className="h-2.5 w-2.5" />
                  </button>
                )}
                <button
                  onClick={(e) => {
                    e.stopPropagation();
                    v.toggleClassVisibility(c.id);
                  }}
                  title={visible ? "Hide class" : "Show class"}
                  className="rounded p-0.5 text-zinc-500 hover:text-zinc-200"
                >
                  {visible ? <Eye className="h-3 w-3" /> : <EyeOff className="h-3 w-3" />}
                </button>
              </div>
            </div>
          );
        })}
      </div>

      <div className="space-y-3 border-t border-[#222225] p-3">
        <div>
          <div className="mb-1 flex items-center justify-between text-[10px]">
            <span className="font-mono uppercase tracking-wider text-zinc-500">3D Brush Radius</span>
            <span className="font-mono text-zinc-200 tabular-nums">{formatLength(l.brushRadius, v.displayUnit, 1)}</span>
          </div>
          <input type="range" min={0.15} max={5.0} step={0.05} value={l.brushRadius} onChange={(e) => l.setBrushRadius(parseFloat(e.target.value))} className="w-full accent-amber-600" />
        </div>

        <div className="grid grid-cols-2 gap-1.5">
          {[
            { id: "paint" as const, label: "Paint", Icon: Paintbrush },
            { id: "erase" as const, label: "Erase", Icon: Eraser },
          ].map(({ id, label, Icon }) => (
            <button
              key={id}
              onClick={() => l.setBrushMode(id)}
              className={cn(
                "flex items-center justify-center gap-1.5 rounded-sm border py-1.5 text-xs font-medium",
                l.brushMode === id ? "border-amber-600 bg-amber-600/15 text-amber-400" : "border-[#222225] bg-[#111113] text-zinc-400"
              )}
            >
              <Icon className="h-3 w-3" /> {label}
            </button>
          ))}
        </div>

        <div className="space-y-1.5 border-t border-[#222225] pt-2.5">
          <div className="flex items-center justify-between text-[10px]">
            <span className="font-mono uppercase tracking-wider text-zinc-500">Label Tint on RGB</span>
            <button
              type="button"
              onClick={v.toggleLabelOverlay}
              title={`Instant visual feedback: tint brushed "${activeDef?.name || "Class"}" points right over RGB view`}
              className={cn(
                "rounded-sm border px-1.5 py-0.5 font-mono text-[9px] font-semibold",
                v.labelOverlayEnabled ? "border-amber-600/60 bg-amber-600/20 text-amber-300" : "border-[#2a2a30] bg-[#141418] text-zinc-500"
              )}
            >
              {v.labelOverlayEnabled ? `${Math.round(v.labelOverlayOpacity * 100)}%` : "OFF"}
            </button>
          </div>
          <input
            type="range"
            min={0}
            max={1}
            step={0.05}
            value={v.labelOverlayEnabled ? v.labelOverlayOpacity : 0}
            onChange={(e) => v.setLabelOverlayOpacity(parseFloat(e.target.value))}
            className="w-full accent-amber-600"
          />
        </div>

        <div className="space-y-1.5 border-t border-[#222225] pt-2.5 text-[11px] text-zinc-300">
          <div className="font-mono text-[10px] uppercase tracking-wider text-zinc-500">Snapping</div>
          {snapToggles.map(({ label, Icon, checked, onChange }) => (
            <label key={label} className="flex cursor-pointer items-center justify-between">
              <span className="flex items-center gap-1.5">
                <Icon className="h-3 w-3 text-amber-500" /> {label}
              </span>
              <input type="checkbox" checked={checked} onChange={(e) => onChange(e.target.checked)} className="accent-amber-600" />
            </label>
          ))}
        </div>
      </div>
    </div>
  );
}
