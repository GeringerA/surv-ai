"use client";

import React, { useEffect, useRef, useState } from "react";
import dynamic from "next/dynamic";
import Link from "next/link";
import { FolderOpen, Layers, PanelRight, Plus, RefreshCw, Upload, X } from "lucide-react";
import { useShallow } from "zustand/react/shallow";

import { SurvLogoMark } from "@/components/brand/SurvLogoMark";
import { ClassPalette } from "@/components/labeling/ClassPalette";
import { LassoOverlay } from "@/components/labeling/LassoOverlay";
import { PillGroup } from "@/components/ui/Mini";
import { CollabPresenceBar } from "@/components/viewer/CollabPresenceBar";
import { CollabViewportOverlay } from "@/components/viewer/CollabViewportOverlay";
import { WorkspaceSignupModal } from "@/components/viewer/WorkspaceSignupModal";
import { FloatingToolbar } from "@/components/viewer/FloatingToolbar";
import { InspectHud } from "@/components/viewer/InspectHud";
import { LimitBoxHud } from "@/components/viewer/LimitBoxHud";
import { MagicHud } from "@/components/viewer/MagicHud";
import { ProfileSliceDrawer } from "@/components/viewer/ProfileSliceDrawer";
import { RightInspector } from "@/components/viewer/RightInspector";
import { LineExtendHud } from "@/components/viewer/LineExtendHud";
import { TraceHud } from "@/components/viewer/TraceHud";
import { ViewportStatusBar } from "@/components/viewer/ViewportStatusBar";
import { api, LocalLasInspectDTO, shouldUseStaticDemoOnly } from "@/lib/api";
import { findClassDef } from "@/lib/classes";
import { focusOnGeometry } from "@/lib/geometryUtils";
import { formatLength, SURVEY_UNIT_ORDER, SurveyUnit, UNIT_META } from "@/lib/units";
import { formatNumber } from "@/lib/utils";
import { useCollabStore } from "@/stores/collabStore";
import { useLabelStore } from "@/stores/labelStore";
import { ActiveTool, useViewerStore } from "@/stores/viewerStore";

const ViewerCanvas = dynamic(() => import("@/components/canvas/ViewerCanvas"), {
  ssr: false,
  loading: () => (
    <div className="flex h-full w-full items-center justify-center bg-black font-mono text-xs text-zinc-400">
      Initializing WebGL2 Engine...
    </div>
  ),
});

const TOOL_KEYS: Record<string, ActiveTool> = {
  v: "orbit",
  e: "cad_edit",
  m: "measure",
  b: "paint",
  l: "lasso",
  k: "magic",
  o: "obb",
  p: "polyline",
  g: "polygon",
  t: "line_extend",
  u: "multiline_extend",
};

const UNIT_ITEMS: { id: SurveyUnit; label: string; tip: string }[] = SURVEY_UNIT_ORDER.map((u) => ({
  id: u,
  label: UNIT_META[u].short,
  tip: UNIT_META[u].tooltip,
}));

export default function StudioPage() {
  const v = useViewerStore(
    useShallow((s) => ({
      loadInitialWorkspace: s.loadInitialWorkspace,
      pointClouds: s.pointClouds,
      activePointCloud: s.activePointCloud,
      activeProjectId: s.activeProjectId,
      selectPointCloud: s.selectPointCloud,
      loadingCloud: s.loadingCloud,
      displayUnit: s.displayUnit,
      setDisplayUnit: s.setDisplayUnit,
      activeStrokeStats: s.activeStrokeStats,
    }))
  );
  const l = useLabelStore(
    useShallow((s) => ({
      loadClasses: s.loadClasses,
      loadAnnotators: s.loadAnnotators,
      loadGeometries: s.loadGeometries,
      loadConsensus: s.loadConsensus,
      loadHitlSummary: s.loadHitlSummary,
      activeAnnotatorId: s.activeAnnotatorId,
      classes: s.classes,
      historyToast: s.historyToast,
    }))
  );

  const ws = useCollabStore(
    useShallow((s) => ({
      workspaceName: s.workspaceName,
      hasSignedUp: s.hasSignedUp,
      welcomeBannerText: s.welcomeBannerText,
      currentUser: s.currentUser,
      openSignupModal: s.openSignupModal,
      dismissWelcomeBanner: s.dismissWelcomeBanner,
    }))
  );
  const [uploading, setUploading] = useState(false);
  const [uploadUnit, setUploadUnit] = useState<"auto" | SurveyUnit>("auto");
  const [localModalOpen, setLocalModalOpen] = useState(false);
  const [localPath, setLocalPath] = useState("");
  const [localName, setLocalName] = useState("");
  const [localUnit, setLocalUnit] = useState<"auto" | SurveyUnit>("auto");
  const [localBudget, setLocalBudget] = useState(1_500_000);
  const [localInspect, setLocalInspect] = useState<LocalLasInspectDTO | null>(null);
  const [localBusy, setLocalBusy] = useState(false);
  const [localError, setLocalError] = useState<string | null>(null);
  const [mobilePanel, setMobilePanel] = useState<"none" | "classes" | "inspector">("none");
  const [staticOnly, setStaticOnly] = useState(true);
  const localModalOpenRef = useRef(false);
  useEffect(() => { localModalOpenRef.current = localModalOpen; }, [localModalOpen]);
  useEffect(() => { setStaticOnly(shouldUseStaticDemoOnly()); }, []);

  useEffect(() => {
    void (async () => {
      await v.loadInitialWorkspace();
      const { demoMode } = (await import("@/stores/demoCadStore")).useDemoCadStore.getState();
      if (!demoMode) {
        void l.loadClasses();
        void l.loadAnnotators();
      }
      if (typeof window !== "undefined") {
        const signupParam = new URLSearchParams(window.location.search).get("signup");
        const cs = useCollabStore.getState();
        if (!cs.hasSignedUp && (signupParam === "1" || signupParam === "signup")) {
          cs.openSignupModal("signup");
        } else if (!cs.hasSignedUp && signupParam === "login") {
          cs.openSignupModal("login");
        }
      }
    })();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    if (!ws.welcomeBannerText) return;
    const t = window.setTimeout(() => ws.dismissWelcomeBanner(), 7000);
    return () => window.clearTimeout(t);
  }, [ws.welcomeBannerText, ws.dismissWelcomeBanner]);

  const pcId = v.activePointCloud?.id;
  useEffect(() => {
    if (!pcId) return;
    void (async () => {
      await l.loadGeometries(pcId);
      useCollabStore.getState().connectRoom(pcId, useLabelStore.getState().geometries);
    })();
    void l.loadConsensus(pcId);
    void l.loadHitlSummary(pcId);
    return () => {
      useCollabStore.getState().disconnectRoom();
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [pcId]);

  useEffect(() => {
    const NON_TEXT = new Set(["range", "checkbox", "radio", "button", "submit", "color", "file"]);
    const isTextInput = (el: EventTarget | null) =>
      el instanceof HTMLTextAreaElement || (el instanceof HTMLElement && el.isContentEditable) || (el instanceof HTMLInputElement && !NON_TEXT.has(el.type));

    const onKeyDown = (e: KeyboardEvent) => {
      const key = e.key.toLowerCase(), vs = useViewerStore.getState(), ls = useLabelStore.getState();

      if (e.key === "Escape") {
        if (localModalOpenRef.current) { e.preventDefault(); return setLocalModalOpen(false); }
        const textActive = isTextInput(e.target);
        if (e.target instanceof HTMLInputElement || e.target instanceof HTMLTextAreaElement || e.target instanceof HTMLSelectElement) e.target.blur();
        if (textActive) return;
        e.preventDefault();
        if (vs.profileSlice?.open) { vs.closeProfileSlice(); ls.showHistoryToast("Closed profile"); return; }
        if (ls.draftVertices.length > 0) { ls.clearDraftVertices(); ls.showHistoryToast("Cancelled draft"); return; }
        if (ls.extendTargets.length > 0) { ls.clearExtendSession(); ls.showHistoryToast("Cleared extend selection"); return; }
        if (vs.magicSelectedIndices.length > 0) { vs.clearMagicSelection(); ls.showHistoryToast("Cleared magic selection"); return; }
        if (vs.measurePoints.length > 0) { vs.clearMeasurePoints(); ls.showHistoryToast("Cleared measurement"); return; }
        if (ls.selectedGeometryId || vs.selectedClusterIds.length > 0) {
          ls.selectGeometry(null); vs.setSelectedClusterIds([]); ls.showHistoryToast("Cleared selection"); return;
        }
        if (vs.activeTool !== "orbit") { vs.setActiveTool("orbit"); ls.showHistoryToast("Select / Orbit"); }
        return;
      }

      if (isTextInput(e.target)) return;
      if ((e.ctrlKey || e.metaKey) && key === "z") { e.preventDefault(); return void (e.shiftKey ? ls.redo() : ls.undo()); }
      if ((e.ctrlKey || e.metaKey) && key === "y") { e.preventDefault(); return void ls.redo(); }
      if ((e.ctrlKey || e.metaKey) && key === "s") { e.preventDefault(); return void ls.saveLabels(); }
      if (e.target instanceof HTMLSelectElement || e.ctrlKey || e.metaKey || e.altKey) return;

      if (e.key === "F8") { e.preventDefault(); return vs.toggleOrthoMode(); }
      if (e.key === "F3") { e.preventDefault(); return vs.toggleOsnapEnabled(); }
      if (key in TOOL_KEYS) {
        const nextTool = TOOL_KEYS[key];
        if (nextTool !== "orbit" && nextTool !== "measure" && !useCollabStore.getState().can("edit_geometry")) {
          ls.showHistoryToast("Read-only role (Viewer) — switch role to edit");
          return;
        }
        vs.setActiveTool(nextTool);
        if (nextTool === "line_extend" || nextTool === "multiline_extend") {
          ls.initExtendFromSelection(nextTool === "multiline_extend");
        }
        return;
      }
      if (vs.activeTool === "line_extend" || vs.activeTool === "multiline_extend") {
        if (e.key === "Tab") {
          e.preventDefault();
          if (ls.extendPreview && !ls.extendPreview.guided && ls.extendPreview.tracks.some((tr) => tr.added.length > 0)) {
            return void ls.commitExtendPreview();
          }
          return ls.refreshExtendPreview(null);
        }
        if (key === "enter") {
          e.preventDefault();
          return void ls.commitExtendPreview();
        }
        if (key === "r") {
          e.preventDefault();
          return ls.flipExtendEnds();
        }
      }
      if (key === "x") return e.shiftKey ? vs.clearLimitBox() : vs.setActiveTool("limit_box");
      if (key === "f") {
        if (e.shiftKey) return vs.toggleFlattenToGround();
        const g = ls.geometries.find((item) => item.id === ls.selectedGeometryId);
        if (g) focusOnGeometry(g);
        return;
      }
      if (e.key === "Tab" && (vs.activeTool === "polyline" || vs.activeTool === "polygon") && ls.draftVertices.length >= 2 && ls.traceMode !== "manual") {
        e.preventDefault();
        return ls.runAutoFollowDraft();
      }
      if (key === "enter" && (vs.activeTool === "polyline" || vs.activeTool === "polygon")) return void ls.commitDraftGeometry(vs.activeTool);
      if (e.key === "Backspace" && (vs.activeTool === "polyline" || vs.activeTool === "polygon") && ls.draftVertices.length > 0) {
        e.preventDefault(); return ls.popDraftVertex();
      }
      if ((e.key === "Delete" || e.key === "Backspace") && vs.magicSelectedIndices.length > 0) {
        e.preventDefault(); return vs.magicEraseSelected();
      }
      if ((e.key === "Delete" || e.key === "Backspace") && ls.selectedGeometryId && ls.selectedVertexIndex !== null) {
        e.preventDefault(); return void ls.deleteGeometryVertex(ls.selectedGeometryId, ls.selectedVertexIndex);
      }
      if (key === "[") return ls.setBrushRadius(Math.max(0.1, Math.round((ls.brushRadius - 0.1) * 100) / 100));
      if (key === "]") return ls.setBrushRadius(Math.min(5.0, Math.round((ls.brushRadius + 0.1) * 100) / 100));
      const matched = ls.classes.find((c) => c.shortcut === key);
      if (matched) ls.setActiveClass(matched.id);
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, []);

  const handleUploadLas = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file || !v.activeProjectId) return;
    setUploading(true);
    try {
      const pc = await api.uploadPointCloud(v.activeProjectId, file, uploadUnit);
      await v.loadInitialWorkspace(pc.id);
    } catch (err) {
      alert(`LAS upload failed: ${String(err)}`);
    } finally {
      setUploading(false);
    }
  };

  const handleGenerateSample = async () => {
    if (!v.activeProjectId) return;
    setUploading(true);
    try {
      const seed = Math.floor(Math.random() * 900) + 100;
      const pc = await api.generateSamplePointCloud(v.activeProjectId, { name: `Corridor Tile #${seed}`, num_points: 90000, seed });
      await v.loadInitialWorkspace(pc.id);
    } finally {
      setUploading(false);
    }
  };

  const runLocalAction = async (fn: () => Promise<void>) => {
    setLocalBusy(true);
    setLocalError(null);
    try { await fn(); } catch (err) { setLocalError(String(err)); } finally { setLocalBusy(false); }
  };

  const strokeCls = v.activeStrokeStats ? findClassDef(l.classes, v.activeStrokeStats.classId) : undefined;

  return (
    <div className="flex h-full w-full flex-col overflow-hidden bg-[#0B0E13]">
      <div className="flex min-h-10 shrink-0 flex-wrap items-center justify-between gap-x-2 gap-y-1.5 border-b border-[#222225] bg-[#0a0a0a] px-2.5 py-1.5 sm:px-3 sm:py-1">
        <div className="flex min-w-0 items-center gap-2 sm:gap-3">
          <Link href="/" title="Back to surv.ai Home" className="flex shrink-0 items-center gap-1.5 font-mono text-xs font-bold tracking-tight text-zinc-100 hover:text-[#EB5E28]">
            <SurvLogoMark className="h-4 w-auto md:hidden" strokeWidth={11} />
            <span>surv.ai</span>
            <span className="text-[#EB5E28]">/</span>
            <span className="hidden max-w-[160px] truncate text-zinc-300 sm:inline">{ws.workspaceName}</span>
            {!ws.hasSignedUp && (
              <span className="hidden rounded-sm border border-[#323238] bg-[#141416] px-1.5 py-0.5 text-[9px] font-medium uppercase tracking-wider text-zinc-500 xl:inline">
                Guest
              </span>
            )}
          </Link>
          <select
            value={v.activePointCloud?.id || ""}
            onChange={(e) => void v.selectPointCloud(e.target.value, l.activeAnnotatorId)}
            className="max-w-[140px] truncate rounded-sm border border-[#323238] bg-[#111113] px-2 py-1 font-mono text-[11px] text-zinc-200 outline-none focus:border-[#EB5E28] sm:max-w-[260px] sm:px-2.5"
          >
            {v.pointClouds.map((pc) => (
              <option key={pc.id} value={pc.id}>{pc.name} ({pc.filename})</option>
            ))}
          </select>

          <div className="flex shrink-0 items-center gap-1.5">
            <PillGroup items={UNIT_ITEMS} value={v.displayUnit} onChange={v.setDisplayUnit} activeClass="bg-[#EB5E28] font-semibold text-white" />
            {v.activePointCloud?.source_unit && (
              <span className="hidden rounded-sm border border-[#222225] bg-[#111113] px-1.5 py-0.5 font-mono text-[9px] text-zinc-500 xl:inline" title={UNIT_META[v.activePointCloud.source_unit]?.tooltip || ""}>
                src: {UNIT_META[v.activePointCloud.source_unit]?.short || v.activePointCloud.source_unit}
              </span>
            )}
          </div>
          {v.loadingCloud && (
            <span className="flex items-center gap-1 font-mono text-[11px] text-[#EB5E28]">
              <RefreshCw className="h-3 w-3 animate-spin" /> <span className="hidden sm:inline">Loading binary stream...</span>
            </span>
          )}
        </div>

        <div className="flex items-center gap-1.5 sm:gap-2">
          <CollabPresenceBar />
          <div className="flex items-center gap-1.5 lg:hidden">
            <button
              type="button"
              onClick={() => setMobilePanel((p) => (p === "classes" ? "none" : "classes"))}
              className={`flex items-center gap-1 rounded-sm border px-2 py-1 font-mono text-[10px] font-semibold transition-colors ${
                mobilePanel === "classes"
                  ? "border-[#EB5E28] bg-[#EB5E28] text-white"
                  : "border-[#323238] bg-[#141416] text-zinc-200"
              }`}
            >
              <Layers className="h-3 w-3" /> <span>Classes</span>
            </button>
            <button
              type="button"
              onClick={() => setMobilePanel((p) => (p === "inspector" ? "none" : "inspector"))}
              className={`flex items-center gap-1 rounded-sm border px-2 py-1 font-mono text-[10px] font-semibold transition-colors ${
                mobilePanel === "inspector"
                  ? "border-[#EB5E28] bg-[#EB5E28] text-white"
                  : "border-[#323238] bg-[#141416] text-zinc-200"
              }`}
            >
              <PanelRight className="h-3 w-3" /> <span>Inspector</span>
            </button>
          </div>

          {staticOnly && (
            !ws.hasSignedUp ? (
              <button
                type="button"
                onClick={() => ws.openSignupModal("signup")}
                className="flex shrink-0 items-center gap-1.5 rounded-sm bg-[#EB5E28] px-2.5 py-1 font-mono text-[10px] font-semibold text-white transition-colors hover:bg-[#d9501d]"
              >
                <span>Create Workspace</span>
              </button>
            ) : (
              <a
                href={`mailto:adam@surv.ai?subject=${encodeURIComponent(`Process my scan — ${ws.workspaceName}`)}&body=${encodeURIComponent(`Workspace: ${ws.workspaceName}\nAccount: ${ws.currentUser.email}\nProject type (topo/DTM, property monuments, industrial, site, or corridor):\nSensor / format (LAS/LAZ/E57):\nUnits (ft, US ft, or m):\n`)}`}
                className="hidden shrink-0 items-center gap-1.5 rounded-sm border border-[#EB5E28]/60 bg-[#EB5E28]/15 px-2.5 py-1 font-mono text-[10px] font-semibold text-[#EB5E28] transition-colors hover:bg-[#EB5E28] hover:text-white sm:flex"
              >
                <Upload className="h-3 w-3" />
                <span>Upload Your Scan</span>
              </a>
            )
          )}

          {!staticOnly && (
            <div className="hidden items-center gap-2 md:flex">
              <button
                type="button"
                onClick={() => { setLocalError(null); setLocalModalOpen(true); }}
                disabled={uploading || !v.activeProjectId}
                title="Import a large multi-GB local .LAS/.LAZ scan directly from disk"
                className="flex items-center gap-1.5 rounded-sm border border-[#EB5E28]/60 bg-[#EB5E28]/15 px-2.5 py-1 text-[11px] font-medium text-[#EB5E28] hover:bg-[#EB5E28]/25 disabled:opacity-50"
              >
                <FolderOpen className="h-3.5 w-3.5" /> <span>Open Local .LAZ</span>
              </button>
              <div className="flex items-center">
                <select
                  value={uploadUnit}
                  onChange={(e) => setUploadUnit(e.target.value as "auto" | SurveyUnit)}
                  className="rounded-l-sm border border-r-0 border-[#323238] bg-[#111113] px-1.5 py-1 font-mono text-[10px] text-zinc-300 outline-none focus:border-[#EB5E28]"
                >
                  <option value="auto">LAS: Auto</option>
                  <option value="intl_ft">LAS: ft</option>
                  <option value="us_ft">LAS: US ft</option>
                  <option value="m">LAS: m</option>
                </select>
                <label className="flex cursor-pointer items-center gap-1.5 rounded-r-sm border border-[#323238] bg-[#141416] px-2.5 py-1 text-[11px] font-medium text-zinc-200 hover:border-[#EB5E28]/60">
                  <Upload className="h-3.5 w-3.5 text-[#EB5E28]" />
                  <span>{uploading ? "Processing..." : "Upload .LAS/.LAZ"}</span>
                  <input type="file" accept=".las,.laz" onChange={handleUploadLas} className="hidden" disabled={uploading} />
                </label>
              </div>
              <button onClick={handleGenerateSample} disabled={uploading} className="flex items-center gap-1 rounded-sm border border-[#323238] bg-[#141416] px-2.5 py-1 text-[11px] font-medium text-zinc-200 hover:border-[#EB5E28]/60 disabled:opacity-50">
                <Plus className="h-3.5 w-3.5 text-zinc-400" /> New Synthetic Tile
              </button>
            </div>
          )}
        </div>
      </div>

      <FloatingToolbar />

      {ws.welcomeBannerText && (
        <div className="z-30 flex flex-wrap items-center justify-between gap-2 border-b border-[#EB5E28]/40 bg-[#EB5E28]/12 px-3 py-1.5 font-mono text-[11px] text-zinc-100">
          <div className="flex items-center gap-2">
            <span className="inline-flex h-2 w-2 rounded-full bg-emerald-400" />
            <span>{ws.welcomeBannerText}</span>
          </div>
          <div className="flex items-center gap-3">
            <a
              href={`mailto:adam@surv.ai?subject=${encodeURIComponent(`Process my scan — ${ws.workspaceName}`)}&body=${encodeURIComponent(`Workspace: ${ws.workspaceName}\nAccount: ${ws.currentUser.email}\n`)}`}
              className="font-semibold text-[#EB5E28] underline underline-offset-2 hover:text-white"
            >
              Upload your own scan
            </a>
            <button
              type="button"
              onClick={ws.dismissWelcomeBanner}
              aria-label="Dismiss welcome banner"
              className="text-zinc-400 hover:text-white"
            >
              <X className="h-3.5 w-3.5" />
            </button>
          </div>
        </div>
      )}

      <div className="relative flex flex-1 overflow-hidden">
        <div className="hidden h-full lg:flex">
          <ClassPalette />
        </div>
        <div className="relative flex-1 overflow-hidden bg-[#0B0E13]">
          <ViewerCanvas />
          <CollabViewportOverlay />
          <LassoOverlay />
          <LimitBoxHud />
          <MagicHud />
          <TraceHud />
          <LineExtendHud />
          {l.historyToast && (
            <div className="pointer-events-none absolute top-3 left-1/2 z-30 -translate-x-1/2 rounded-sm border border-[#EB5E28]/50 bg-[#0a0a0d]/95 px-3 py-1 font-mono text-[11px] text-[#EB5E28] shadow-lg">
              {l.historyToast}
            </div>
          )}
          {v.activeStrokeStats && v.activeStrokeStats.count > 0 && (
            <div className="pointer-events-none absolute bottom-11 left-1/2 z-30 -translate-x-1/2 rounded-sm border border-[#EB5E28]/60 bg-[#0a0a0d]/95 px-3 py-1 font-mono text-[11px] text-zinc-100 shadow-lg">
              {v.activeStrokeStats.mode === "erase" ? "ERASED " : "LABELED "}
              <span className="font-semibold text-[#EB5E28]">+{formatNumber(v.activeStrokeStats.count)} pts</span> →{" "}
              <span className="font-semibold" style={{ color: strokeCls?.hexColor || "#EB5E28" }}>
                {strokeCls?.name || `Class ${v.activeStrokeStats.classId}`}
              </span>
              <span className="ml-2 text-[10px] text-zinc-500">Ctrl+Z to undo</span>
            </div>
          )}
          <InspectHud />
          <ProfileSliceDrawer />
        </div>
        <div className="hidden h-full lg:flex">
          <RightInspector />
        </div>

        {mobilePanel !== "none" && (
          <div className="absolute inset-0 z-40 flex lg:hidden">
            {mobilePanel === "inspector" && (
              <div className="flex-1 bg-black/60 backdrop-blur-xs" onClick={() => setMobilePanel("none")} />
            )}
            <div className="relative flex h-full max-w-[85vw] flex-col bg-[#0a0a0a] shadow-2xl">
              <div className="flex items-center justify-between border-b border-[#222225] px-3 py-2 font-mono text-[10px] font-bold uppercase tracking-wider text-zinc-300">
                <span>{mobilePanel === "classes" ? "Classes & Brush" : "Model & CAD Inspector"}</span>
                <button
                  type="button"
                  onClick={() => setMobilePanel("none")}
                  className="rounded-sm border border-[#323238] p-1 text-zinc-400 hover:text-white"
                >
                  <X className="h-3.5 w-3.5" />
                </button>
              </div>
              <div className="min-h-0 flex-1 overflow-hidden">
                {mobilePanel === "classes" ? <ClassPalette /> : <RightInspector />}
              </div>
            </div>
            {mobilePanel === "classes" && (
              <div className="flex-1 bg-black/60 backdrop-blur-xs" onClick={() => setMobilePanel("none")} />
            )}
          </div>
        )}
      </div>

      <ViewportStatusBar />

      {localModalOpen && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/80 p-4">
          <div className="w-full max-w-lg space-y-3 rounded-sm border border-[#323238] bg-[#0a0a0a] p-4 text-xs text-zinc-200">
            <div className="flex items-center justify-between border-b border-[#222225] pb-2.5">
              <div className="flex items-center gap-2 font-mono text-xs font-bold text-zinc-100">
                <FolderOpen className="h-4 w-4 text-amber-500" /> OPEN LOCAL .LAS / .LAZ SCAN
              </div>
              <button type="button" onClick={() => setLocalModalOpen(false)} className="rounded-sm p-1 text-zinc-400 hover:bg-[#141416] hover:text-zinc-100"><X className="h-4 w-4" /></button>
            </div>
            <div>
              <label className="mb-1 block font-mono text-[10px] uppercase tracking-wider text-zinc-400">Local Windows File Path (Shift+Right Click &gt; Copy as path)</label>
              <div className="flex gap-1.5">
                <input type="text" placeholder="C:\Scans\corridor.laz" value={localPath} onChange={(e) => setLocalPath(e.target.value)} className="flex-1 rounded-sm border border-[#323238] bg-[#111113] px-2.5 py-1.5 font-mono text-[11px] text-zinc-100 outline-none focus:border-amber-600" />
                <button
                  type="button" disabled={localBusy || !localPath.trim()}
                  onClick={() => void runLocalAction(async () => {
                    const info = await api.inspectLocalLas(localPath.trim());
                    setLocalInspect(info);
                    if (!localName.trim()) setLocalName(info.filename.replace(/\.(las|laz)$/i, ""));
                  })}
                  className="rounded-sm border border-[#323238] bg-[#141416] px-3 py-1.5 font-mono text-[11px] font-medium text-zinc-200 hover:border-amber-600/60 hover:text-amber-400 disabled:opacity-40"
                >Inspect Header</button>
              </div>
            </div>
            {localInspect && (
              <div className="grid grid-cols-2 gap-1.5 rounded-sm border border-[#222225] bg-[#111113] p-2.5 font-mono text-[10px] tabular-nums">
                <div className="flex justify-between"><span className="text-zinc-500">Size</span><span>{localInspect.file_size_mb >= 1024 ? `${(localInspect.file_size_mb / 1024).toFixed(2)} GB` : `${localInspect.file_size_mb.toFixed(1)} MB`}</span></div>
                <div className="flex justify-between"><span className="text-zinc-500">Raw Points</span><span className="text-amber-400">{formatNumber(localInspect.raw_point_count)}</span></div>
                <div className="flex justify-between"><span className="text-zinc-500">CRS Unit</span><span className="text-emerald-400">{UNIT_META[localInspect.detected_unit]?.label || localInspect.detected_unit}</span></div>
                <div className="flex justify-between"><span className="text-zinc-500">LAS Ver / PF</span><span>v{localInspect.version} • PF {localInspect.point_format_id}</span></div>
                <div className="col-span-2 flex justify-between border-t border-[#222225] pt-1">
                  <span className="text-zinc-500">Span (X × Y × Z)</span><span>{localInspect.extent_m.map((m) => formatLength(m, v.displayUnit, 1)).join(" × ")}</span>
                </div>
              </div>
            )}
            <div className="grid grid-cols-3 gap-2 font-mono text-[11px]">
              <label className="space-y-1"><span className="block text-[10px] uppercase text-zinc-400">Scan Name</span><input type="text" placeholder="Auto from file" value={localName} onChange={(e) => setLocalName(e.target.value)} className="w-full rounded-sm border border-[#323238] bg-[#111113] px-2 py-1.5 text-zinc-100 outline-none focus:border-amber-600" /></label>
              <label className="space-y-1"><span className="block text-[10px] uppercase text-zinc-400">Source Unit</span><select value={localUnit} onChange={(e) => setLocalUnit(e.target.value as "auto" | SurveyUnit)} className="w-full rounded-sm border border-[#323238] bg-[#111113] px-2 py-1.5 text-zinc-100 outline-none focus:border-amber-600"><option value="auto">Auto (VLR)</option><option value="intl_ft">Intl Foot (ft)</option><option value="us_ft">US Survey Ft (US ft)</option><option value="m">Meters (m)</option></select></label>
              <label className="space-y-1"><span className="block text-[10px] uppercase text-zinc-400">Viewport Budget</span><select value={localBudget} onChange={(e) => setLocalBudget(Number(e.target.value))} className="w-full rounded-sm border border-[#323238] bg-[#111113] px-2 py-1.5 text-zinc-100 outline-none focus:border-amber-600"><option value={500_000}>500K pts (Fast)</option><option value={1_500_000}>1.5M pts (Recommended)</option><option value={2_500_000}>2.5M pts (RTX 4090)</option></select></label>
            </div>
            {localError && <div className="rounded-sm border border-rose-500/50 bg-rose-500/10 p-2 font-mono text-[10px] text-rose-300">{localError}</div>}
            <div className="flex justify-end gap-2 border-t border-[#222225] pt-3 font-mono text-[11px]">
              <button type="button" onClick={() => setLocalModalOpen(false)} className="rounded-sm border border-[#323238] bg-[#141416] px-3 py-1.5 text-zinc-300 hover:bg-[#1f1f23]">Cancel</button>
              <button
                type="button" disabled={localBusy || !localPath.trim() || !v.activeProjectId}
                onClick={() => void runLocalAction(async () => {
                  const pc = await api.importLocalLas(v.activeProjectId!, { file_path: localPath.trim(), name: localName.trim() || undefined, source_unit: localUnit, max_points: localBudget });
                  setLocalModalOpen(false); setLocalInspect(null); await v.loadInitialWorkspace(pc.id);
                })}
                className="rounded-sm bg-amber-600 px-4 py-1.5 font-semibold text-black hover:bg-amber-500 disabled:opacity-50"
              >{localBusy ? "Streaming LAZ..." : "Import Scan"}</button>
            </div>
          </div>
        </div>
      )}

      <WorkspaceSignupModal />
    </div>
  );
}
