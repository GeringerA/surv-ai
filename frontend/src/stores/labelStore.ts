import { create } from "zustand";
import { api, AnnotatorDTO, ConsensusMetricsDTO, GeometricAnnotationDTO, HitlSummaryDTO } from "@/lib/api";
import { CLASS_DEFINITIONS, ClassDefinition, hexToRgbFloat } from "@/lib/classes";
import { snapPolylineCornersLocal } from "@/lib/demoLoader";
import {
  buildExtendedVertices,
  buildExtendTarget,
  computeMultiLineExtend,
  ExtendTarget,
  findParallelCorridorBundle,
  isExtendablePolyline,
  LineEnd,
  MultiLineExtendPreview,
} from "@/lib/lineExtend";
import { autoFollowFeature, computePolylineLength3D, simplifyPolyline3D, smoothPolyline3D, TraceFeatureMode } from "@/lib/smartTrace";
import { Vec3 } from "@/lib/spatial";
import { formatLength } from "@/lib/units";
import { useViewerStore } from "@/stores/viewerStore";

export interface LabelAction { indices: number[]; prevLabels: number[]; nextLabels: number[] }
export type UndoEntry =
  | ({ kind: "labels"; label: string } & LabelAction)
  | { kind: "geom_create"; label: string; geom: GeometricAnnotationDTO }
  | { kind: "geom_delete"; label: string; geom: GeometricAnnotationDTO }
  | { kind: "geom_update"; label: string; id: string; prev: GeometricAnnotationDTO; next: GeometricAnnotationDTO }
  | { kind: "geom_batch_update"; label: string; updates: { id: string; prev: GeometricAnnotationDTO; next: GeometricAnnotationDTO }[] }
  | { kind: "magic_erase"; label: string };

const TRACE_LABEL_META: Record<TraceFeatureMode, { ftype: string; title: string }> = {
  manual: { ftype: "polyline", title: "Traced Polyline" },
  curb_flowline: { ftype: "curb_flowline", title: "Curb Flowline" },
  curb_top: { ftype: "back_of_curb", title: "Top Back of Curb" },
  pavement_edge: { ftype: "edge_of_pavement", title: "Edge of Pavement" },
  paint_stripe: { ftype: "paint_stripe", title: "Paint Stripe" },
  crack: { ftype: "crack", title: "Crack Trace" },
};

interface LabelState {
  classes: ClassDefinition[];
  annotators: AnnotatorDTO[];
  activeAnnotatorId: string;
  activeClass: number;
  brushRadius: number;
  brushMode: "paint" | "erase";
  snapToClass: boolean;
  orthoSnapEnabled: boolean;
  autoTraceEnabled: boolean;
  traceMode: TraceFeatureMode;
  traceStepM: number;
  traceStatusMsg: string | null;

  extendTargets: ExtendTarget[];
  extendPreview: MultiLineExtendPreview | null;
  extendStepM: number;
  extendMaxDistM: number;
  extendLockSpacing: boolean;
  extendAutoGroup: boolean;
  extendStatusMsg: string | null;

  undoStack: UndoEntry[];
  redoStack: UndoEntry[];
  draftUndoStack: Vec3[][];
  draftRedoStack: Vec3[][];
  historyToast: string | null;
  dirtyIndices: Set<number>;
  savingLabels: boolean;
  geometries: GeometricAnnotationDTO[];
  selectedGeometryId: string | null;
  selectedVertexIndex: number | null;
  draftVertices: Vec3[];
  consensus: ConsensusMetricsDTO | null;
  hitlSummary: HitlSummaryDTO | null;
  syncingLabels: boolean;
  evaluatingFits: boolean;
  lastSyncResult: { updated_points: number; geometries_synced: number } | null;

  loadClasses: () => Promise<void>;
  createCustomClass: (body: { name: string; hex_color: string; cad_layer?: string; shortcut?: string }) => Promise<ClassDefinition | null>;
  deleteCustomClass: (classId: number) => Promise<void>;
  loadAnnotators: () => Promise<void>;
  setActiveAnnotator: (annotatorId: string) => Promise<void>;
  setActiveClass: (classId: number) => void;
  setBrushRadius: (r: number) => void;
  setBrushMode: (mode: "paint" | "erase") => void;
  setSnapToClass: (v: boolean) => void;
  setOrthoSnapEnabled: (v: boolean) => void;
  setAutoTraceEnabled: (v: boolean) => void;
  setTraceMode: (mode: TraceFeatureMode) => void;
  setTraceStepM: (stepM: number) => void;

  showHistoryToast: (msg: string) => void;
  resetHistory: () => void;
  recordMagicEraseAction: (count: number) => void;
  recordCreatedGeometry: (geom: GeometricAnnotationDTO) => void;
  restoreGeometryLocal: (geom: GeometricAnnotationDTO) => void;
  applyPointLabels: (indices: number[], targetClass: number, recordUndo?: boolean) => void;
  commitPendingAction: (action: LabelAction) => void;
  undo: () => Promise<void>;
  redo: () => Promise<void>;
  saveLabels: () => Promise<void>;
  clearAllLabels: () => Promise<void>;

  loadGeometries: (pointCloudId: string) => Promise<void>;
  evaluateAllFits: () => Promise<void>;
  addDraftVertex: (pt: Vec3) => void;
  setDraftVertices: (verts: Vec3[]) => void;
  appendDraftVertices: (verts: Vec3[]) => void;
  popDraftVertex: () => void;
  redoDraftVertex: () => void;
  clearDraftVertices: () => void;
  runAutoFollowDraft: () => void;
  smoothDraftVertices: () => void;
  simplifyDraftVertices: () => void;
  commitDraftGeometry: (type: "polyline" | "polygon") => Promise<void>;
  createOBBGeometry: (obb: { center: Vec3; size: Vec3; yaw: number }) => Promise<void>;
  selectGeometry: (id: string | null) => void;
  setSelectedVertexIndex: (idx: number | null) => void;
  deleteGeometry: (id: string) => Promise<void>;
  updateGeometry: (id: string, patch: { class_id?: number; label?: string; geometry?: Record<string, unknown>; review_status?: string }, prevOverride?: GeometricAnnotationDTO) => Promise<void>;
  moveGeometryVertexLocal: (geomId: string, vertexIdx: number, pt: Vec3) => void;
  moveGeometryObbLocal: (geomId: string, patch: { center?: Vec3; size?: Vec3; yaw?: number }) => void;
  commitGeometryEdit: (geomId: string, prevSnapshot?: GeometricAnnotationDTO) => Promise<void>;
  insertGeometryVertex: (geomId: string, insertAtIdx: number, pt: Vec3) => Promise<void>;
  deleteGeometryVertex: (geomId: string, vertexIdx: number) => Promise<void>;
  approveGeometry: (geomId: string) => Promise<void>;
  revertGeometry: (geomId: string) => Promise<void>;
  smoothSelectedGeometry: () => Promise<void>;
  simplifySelectedGeometry: () => Promise<void>;
  snapSelectedGeometryCorners: (deriveBoc?: boolean) => Promise<void>;
  initExtendFromSelection: (multi: boolean) => void;
  setExtendTargetFromClick: (geomId: string, end: LineEnd, multi: boolean, toggleMember?: boolean) => void;
  removeExtendTarget: (geomId: string) => void;
  flipExtendEnds: () => void;
  clearExtendSession: () => void;
  setExtendStepM: (stepM: number) => void;
  setExtendMaxDistM: (distM: number) => void;
  setExtendLockSpacing: (v: boolean) => void;
  setExtendAutoGroup: (v: boolean) => void;
  refreshExtendPreview: (guidePt?: Vec3 | null) => void;
  commitExtendPreview: () => Promise<void>;
  runGen8Extract: (includeAlta?: boolean) => Promise<void>;
  loadHitlSummary: (pointCloudId: string) => Promise<void>;
  syncCadToLabels: (geometryIds?: string[]) => Promise<void>;
  loadConsensus: (pointCloudId: string) => Promise<void>;
  resolveConsensus: (strategy: "majority" | "accept_a" | "accept_b") => Promise<void>;
}

const mapDtoClass = (c: { id: number; name: string; shortcut?: string; hex_color: string; cad_layer: string; is_custom: boolean }): ClassDefinition => ({
  id: c.id, name: c.name, shortcut: c.shortcut || "", hexColor: c.hex_color,
  rgbFloat: hexToRgbFloat(c.hex_color), cadLayer: c.cad_layer, isCustom: c.is_custom,
});

let _toastTimer: ReturnType<typeof setTimeout> | null = null;
const pushEntry = (s: LabelState, entry: UndoEntry) => ({ undoStack: [...s.undoStack.slice(-49), entry], redoStack: [] });
const isDemoCloud = (pcId?: string | null) => Boolean(pcId?.startsWith("demo-"));

function computeLocalHitlSummary(geoms: GeometricAnnotationDTO[]): HitlSummaryDTO {
  const shifts = geoms
    .filter((g) => g.review_status === "corrected")
    .map((g) => Number(g.attributes?.hitl?.mean_vertex_shift_m ?? 0));
  return {
    total: geoms.length,
    unreviewed: geoms.filter((g) => (g.review_status || "unreviewed") === "unreviewed").length,
    approved: geoms.filter((g) => g.review_status === "approved").length,
    corrected: geoms.filter((g) => g.review_status === "corrected").length,
    manual: geoms.filter((g) => g.source === "manual").length,
    total_edits: geoms.reduce((acc, g) => acc + Number(g.edit_count || 0), 0),
    mean_shift_m: shifts.length > 0 ? Number((shifts.reduce((a, b) => a + b, 0) / shifts.length).toFixed(4)) : 0,
  };
}

function applyLocalGeomPatch(
  geom: GeometricAnnotationDTO,
  patch: { class_id?: number; label?: string; geometry?: Record<string, unknown>; review_status?: string }
): GeometricAnnotationDTO {
  const orig = geom.original_geometry || geom.geometry;
  const nextGeom = patch.geometry ? (patch.geometry as GeometricAnnotationDTO["geometry"]) : geom.geometry;
  const ov = orig?.vertices || [];
  const nv = nextGeom?.vertices || [];
  let hitl = geom.attributes?.hitl;
  if (patch.geometry && ov.length > 0 && nv.length > 0) {
    const k = Math.min(ov.length, nv.length);
    let sum = 0;
    let mx = 0;
    for (let i = 0; i < k; i++) {
      const d = Math.hypot(nv[i][0] - ov[i][0], nv[i][1] - ov[i][1], nv[i][2] - ov[i][2]);
      sum += d;
      if (d > mx) mx = d;
    }
    hitl = { mean_vertex_shift_m: Number((sum / k).toFixed(4)), max_vertex_shift_m: Number(mx.toFixed(4)) };
  }
  return {
    ...geom,
    class_id: patch.class_id ?? geom.class_id,
    label: patch.label ?? geom.label,
    geometry: nextGeom,
    original_geometry: orig,
    edit_count: Number(geom.edit_count || 0) + (patch.geometry ? 1 : 0),
    review_status: (patch.review_status as GeometricAnnotationDTO["review_status"]) || (patch.geometry ? "corrected" : geom.review_status),
    attributes: { ...(geom.attributes || {}), ...(hitl ? { hitl } : {}) },
  };
}

async function applyHistory(dir: "undo" | "redo", get: () => LabelState, set: (fn: Partial<LabelState> | ((s: LabelState) => Partial<LabelState>)) => void) {
  const viewer = useViewerStore.getState();
  const isDrawing = viewer.activeTool === "polyline" || viewer.activeTool === "polygon";
  if (isDrawing) {
    if (dir === "undo" && get().draftVertices.length > 0) { get().popDraftVertex(); get().showHistoryToast("Undid trace step"); return; }
    if (dir === "redo" && get().draftRedoStack.length > 0) { get().redoDraftVertex(); get().showHistoryToast("Redid trace step"); return; }
  }

  const stack = dir === "undo" ? get().undoStack : get().redoStack;
  if (stack.length === 0) return;
  const entry = stack[stack.length - 1];
  set((s) => dir === "undo"
    ? { undoStack: s.undoStack.slice(0, -1), redoStack: [...s.redoStack.slice(-49), entry] }
    : { redoStack: s.redoStack.slice(0, -1), undoStack: [...s.undoStack.slice(-49), entry] });

  if (entry.kind === "labels") {
    const cls = viewer.cloudData?.classification;
    if (!cls) return;
    const src = dir === "undo" ? entry.prevLabels : entry.nextLabels;
    const dirty = new Set(get().dirtyIndices);
    for (let i = 0; i < entry.indices.length; i++) { cls[entry.indices[i]] = src[i]; dirty.add(entry.indices[i]); }
    set({ dirtyIndices: dirty });
    viewer.bumpLabelRevision();
  } else if (entry.kind === "magic_erase") {
    if (dir === "undo") viewer.undoMagicErase(); else viewer.redoMagicErase();
  } else if (entry.kind === "geom_create" || entry.kind === "geom_delete") {
    const pc = viewer.activePointCloud;
    const offline = isDemoCloud(pc?.id);
    const shouldCreate = (entry.kind === "geom_create" && dir === "redo") || (entry.kind === "geom_delete" && dir === "undo");
    if (shouldCreate && pc) {
      const g = entry.geom;
      const recreated = offline
        ? g
        : await api.createGeometry(pc.id, { annotator_id: get().activeAnnotatorId, annotation_type: g.annotation_type, class_id: g.class_id, label: g.label, geometry: g.geometry as Record<string, unknown> }).catch(() => g);
      entry.geom = recreated;
      set((s) => ({ geometries: [recreated, ...s.geometries.filter((x) => x.id !== recreated.id)], selectedGeometryId: recreated.id }));
    } else {
      const gid = entry.geom.id;
      if (!offline) await api.deleteGeometry(gid).catch(() => {});
      set((s) => ({ geometries: s.geometries.filter((x) => x.id !== gid), selectedGeometryId: s.selectedGeometryId === gid ? null : s.selectedGeometryId, selectedVertexIndex: s.selectedGeometryId === gid ? null : s.selectedVertexIndex }));
    }
    if (pc) await get().loadHitlSummary(pc.id);
  } else if (entry.kind === "geom_update") {
    const pc = viewer.activePointCloud;
    const target = dir === "undo" ? entry.prev : entry.next;
    const updated = isDemoCloud(pc?.id) || isDemoCloud(entry.id)
      ? target
      : await api.updateGeometry(entry.id, { annotator_id: get().activeAnnotatorId, class_id: target.class_id, label: target.label, geometry: target.geometry as Record<string, unknown>, review_status: target.review_status }).catch(() => target);
    set((s) => ({ geometries: s.geometries.map((g) => (g.id === entry.id ? updated : g)) }));
    if (pc) await get().loadHitlSummary(pc.id);
  } else if (entry.kind === "geom_batch_update") {
    const pc = viewer.activePointCloud;
    const offline = isDemoCloud(pc?.id);
    const nextById = new Map<string, GeometricAnnotationDTO>();
    for (const u of entry.updates) {
      const target = dir === "undo" ? u.prev : u.next;
      const updated = offline || isDemoCloud(u.id)
        ? target
        : await api.updateGeometry(u.id, { annotator_id: get().activeAnnotatorId, class_id: target.class_id, label: target.label, geometry: target.geometry as Record<string, unknown>, review_status: target.review_status }).catch(() => target);
      nextById.set(u.id, updated);
    }
    set((s) => ({
      geometries: s.geometries.map((g) => nextById.get(g.id) ?? g),
      extendTargets: [],
      extendPreview: null,
      extendStatusMsg: null,
    }));
    if (pc) await get().loadHitlSummary(pc.id);
  }
  get().showHistoryToast(`${dir === "undo" ? "Undid" : "Redid"}: ${entry.label}`);
}

export const useLabelStore = create<LabelState>((set, get) => ({
  classes: CLASS_DEFINITIONS, annotators: [], activeAnnotatorId: "lead-surveyor",
  activeClass: 3, brushRadius: 0.65, brushMode: "paint",
  snapToClass: true, orthoSnapEnabled: true, autoTraceEnabled: true,
  traceMode: "curb_flowline", traceStepM: 0.55, traceStatusMsg: null,
  extendTargets: [], extendPreview: null, extendStepM: 0.6096, extendMaxDistM: 9.144, extendLockSpacing: false, extendAutoGroup: true, extendStatusMsg: null,
  undoStack: [], redoStack: [], draftUndoStack: [], draftRedoStack: [], historyToast: null,
  dirtyIndices: new Set<number>(), savingLabels: false,
  geometries: [], selectedGeometryId: null, selectedVertexIndex: null, draftVertices: [],
  consensus: null, hitlSummary: null, syncingLabels: false, evaluatingFits: false, lastSyncResult: null,

  loadClasses: async () => {
    try { const mapped = (await api.listClasses()).map(mapDtoClass); set({ classes: mapped.length > 0 ? mapped : CLASS_DEFINITIONS }); }
    catch (err) { console.error("Failed loading classes", err); }
  },
  createCustomClass: async (body) => {
    const nextDef = mapDtoClass({ ...(await api.createClass(body)), is_custom: true });
    set((s) => ({ classes: [...s.classes.filter((c) => c.id !== nextDef.id), nextDef].sort((a, b) => a.id - b.id), activeClass: nextDef.id }));
    useViewerStore.setState((vs) => ({ visibleClasses: { ...vs.visibleClasses, [nextDef.id]: true } }));
    return nextDef;
  },
  deleteCustomClass: async (classId) => {
    await api.deleteClass(classId);
    set((s) => ({ classes: s.classes.filter((c) => c.id !== classId), activeClass: s.activeClass === classId ? 3 : s.activeClass }));
  },
  loadAnnotators: async () => {
    try { set({ annotators: await api.listAnnotators() }); }
    catch {
      if (get().annotators.length === 0) {
        set({ annotators: [{ id: "lead-surveyor", name: "Lead Surveyor", role: "surveyor", color: "#f59e0b", created_at: "2026-12-08T19:00:00Z" }] });
      }
    }
  },
  setActiveAnnotator: async (activeAnnotatorId) => {
    set({ activeAnnotatorId });
    get().resetHistory();
    await useViewerStore.getState().reloadPointCloudBinary(activeAnnotatorId);
  },

  setActiveClass: (activeClass) => set({ activeClass }), setBrushRadius: (brushRadius) => set({ brushRadius }),
  setBrushMode: (brushMode) => set({ brushMode }), setSnapToClass: (snapToClass) => set({ snapToClass }),
  setOrthoSnapEnabled: (orthoSnapEnabled) => set({ orthoSnapEnabled }),
  setAutoTraceEnabled: (autoTraceEnabled) => set((s) => ({ autoTraceEnabled, traceMode: !autoTraceEnabled ? "manual" : s.traceMode === "manual" ? "curb_flowline" : s.traceMode, traceStatusMsg: null })),
  setTraceMode: (traceMode) => set({ traceMode, autoTraceEnabled: traceMode !== "manual", traceStatusMsg: null }),
  setTraceStepM: (traceStepM) => set({ traceStepM: Math.max(0.15, Math.min(2.0, traceStepM)) }),

  showHistoryToast: (msg) => {
    if (_toastTimer) clearTimeout(_toastTimer);
    set({ historyToast: msg });
    _toastTimer = setTimeout(() => set({ historyToast: null }), 1800);
  },
  resetHistory: () => set({ undoStack: [], redoStack: [], dirtyIndices: new Set(), draftVertices: [], draftUndoStack: [], draftRedoStack: [], extendTargets: [], extendPreview: null, extendStatusMsg: null }),
  recordMagicEraseAction: (count) => set((s) => pushEntry(s, { kind: "magic_erase", label: `Magic Erase (${count} pts)` })),
  recordCreatedGeometry: (geom) => set((s) => pushEntry(s, { kind: "geom_create", label: geom.label, geom })),
  restoreGeometryLocal: (geom) => set((s) => ({ geometries: s.geometries.map((g) => (g.id === geom.id ? geom : g)) })),

  applyPointLabels: (indices, targetClass, recordUndo = true) => {
    const viewer = useViewerStore.getState(), cls = viewer.cloudData?.classification;
    if (!cls || indices.length === 0) return;
    const changedIdx: number[] = [], prevLabels: number[] = [], nextLabels: number[] = [], dirty = new Set(get().dirtyIndices);
    for (const idx of indices) if (cls[idx] !== targetClass) { changedIdx.push(idx); prevLabels.push(cls[idx]); nextLabels.push(targetClass); cls[idx] = targetClass; dirty.add(idx); }
    if (changedIdx.length === 0) return;
    if (recordUndo) set((s) => ({ ...pushEntry(s, { kind: "labels", label: `${targetClass === 0 ? "Erase" : "Label"} ${changedIdx.length} pts`, indices: changedIdx, prevLabels, nextLabels }), dirtyIndices: dirty }));
    else set({ dirtyIndices: dirty });
    viewer.bumpLabelRevision();
  },
  commitPendingAction: (action) => {
    if (action.indices.length > 0) set((s) => pushEntry(s, { kind: "labels", label: `Brush (${action.indices.length} pts)`, ...action }));
  },
  undo: () => applyHistory("undo", get, set),
  redo: () => applyHistory("redo", get, set),

  saveLabels: async () => {
    const pc = useViewerStore.getState().activePointCloud, cls = useViewerStore.getState().cloudData?.classification, dirty = Array.from(get().dirtyIndices);
    if (!pc || !cls || dirty.length === 0) return;
    set({ savingLabels: true });
    try {
      await api.saveLabelsDelta(pc.id, get().activeAnnotatorId, dirty, dirty.map((i) => cls[i]));
      set({ dirtyIndices: new Set(), savingLabels: false });
      await get().loadConsensus(pc.id);
    } catch (err) { console.error("Failed saving labels", err); set({ savingLabels: false }); }
  },
  clearAllLabels: async () => {
    const viewer = useViewerStore.getState(), pc = viewer.activePointCloud, cls = viewer.cloudData?.classification;
    if (!pc || !cls) return;
    const indices: number[] = [], prevLabels: number[] = [], nextLabels: number[] = [];
    for (let i = 0; i < cls.length; i++) if (cls[i] !== 0) { indices.push(i); prevLabels.push(cls[i]); nextLabels.push(0); cls[i] = 0; }
    if (indices.length > 0) {
      set((s) => ({ ...pushEntry(s, { kind: "labels", label: `Clear ${indices.length} labels`, indices, prevLabels, nextLabels }), dirtyIndices: new Set() }));
      viewer.bumpLabelRevision();
    }
    set({ savingLabels: true });
    try { await api.saveFullLabels(pc.id, get().activeAnnotatorId, Array.from(cls)); await get().loadConsensus(pc.id); }
    finally { set({ savingLabels: false }); }
  },

  loadGeometries: async (pointCloudId) => {
    if (isDemoCloud(pointCloudId)) return;
    try {
      const geometries = await api.listGeometries(pointCloudId);
      set({ geometries });
      if (geometries.some((g) => !g.attributes?.fit)) await get().evaluateAllFits();
    } catch (err) {
      console.error("Failed loading geometries", err);
    }
  },
  evaluateAllFits: async () => {
    const pc = useViewerStore.getState().activePointCloud;
    if (!pc) return;
    set({ evaluatingFits: true });
    try { set({ geometries: await api.evaluateGeometryFits(pc.id) }); }
    catch (err) { console.error("Failed evaluating geometry fits", err); }
    finally { set({ evaluatingFits: false }); }
  },

  addDraftVertex: (pt) => set((s) => ({ draftUndoStack: [...s.draftUndoStack.slice(-39), s.draftVertices], draftRedoStack: [], draftVertices: [...s.draftVertices, pt], traceStatusMsg: null })),
  setDraftVertices: (draftVertices) => set({ draftVertices }),
  appendDraftVertices: (verts) => set((s) => ({ draftUndoStack: [...s.draftUndoStack.slice(-39), s.draftVertices], draftRedoStack: [], draftVertices: [...s.draftVertices, ...verts], traceStatusMsg: null })),
  popDraftVertex: () => set((s) => {
    if (s.draftVertices.length === 0) return {};
    const prev = s.draftUndoStack.length > 0 ? s.draftUndoStack[s.draftUndoStack.length - 1] : s.draftVertices.slice(0, -1);
    return { draftVertices: prev, draftUndoStack: s.draftUndoStack.slice(0, -1), draftRedoStack: [...s.draftRedoStack.slice(-39), s.draftVertices], traceStatusMsg: null };
  }),
  redoDraftVertex: () => set((s) => {
    if (s.draftRedoStack.length === 0) return {};
    const next = s.draftRedoStack[s.draftRedoStack.length - 1];
    return { draftVertices: next, draftRedoStack: s.draftRedoStack.slice(0, -1), draftUndoStack: [...s.draftUndoStack.slice(-39), s.draftVertices], traceStatusMsg: null };
  }),
  clearDraftVertices: () => set({ draftVertices: [], draftUndoStack: [], draftRedoStack: [], traceStatusMsg: null }),

  runAutoFollowDraft: () => {
    const { draftVertices, traceMode, traceStepM } = get();
    if (draftVertices.length < 2 || traceMode === "manual") return;
    const vs = useViewerStore.getState();
    const useDet = Boolean(vs.limitBox?.enabled && vs.detailEnabled && vs.detailCloudData && vs.detailSpatialIndex);
    const cloud = useDet ? vs.detailCloudData : vs.cloudData, sIdx = useDet ? vs.detailSpatialIndex : vs.spatialIndex;
    if (!cloud || !sIdx) return;
    const res = autoFollowFeature(cloud, sIdx, draftVertices, traceMode, traceStepM, 22);
    if (res.added.length === 0) { set({ traceStatusMsg: "Feature ended — click next guide point" }); return; }
    const suffix = res.stopReason === "feature_ended" ? " (edge reached)" : res.stopReason === "loop_guard" ? " (loop closed)" : "";
    set((s) => ({ draftUndoStack: [...s.draftUndoStack.slice(-39), s.draftVertices], draftRedoStack: [], draftVertices: [...s.draftVertices, ...res.added], traceStatusMsg: `+${res.added.length} pts followed${suffix}` }));
  },
  smoothDraftVertices: () => {
    const verts = get().draftVertices;
    if (verts.length >= 3) set((s) => ({ draftUndoStack: [...s.draftUndoStack.slice(-39), verts], draftRedoStack: [], draftVertices: smoothPolyline3D(verts, 1), traceStatusMsg: "Corner-preserving smooth applied" }));
  },
  simplifyDraftVertices: () => {
    const verts = get().draftVertices;
    if (verts.length < 3) return;
    const simp = simplifyPolyline3D(verts, get().traceMode === "crack" ? 0.008 : 0.025);
    set((s) => ({ draftUndoStack: [...s.draftUndoStack.slice(-39), verts], draftRedoStack: [], draftVertices: simp, traceStatusMsg: `Simplified ${verts.length} → ${simp.length} pts` }));
  },

  commitDraftGeometry: async (type) => {
    const verts = get().draftVertices, pc = useViewerStore.getState().activePointCloud;
    if (!pc || verts.length < (type === "polygon" ? 3 : 2)) return;
    const clsId = get().activeClass, mode = get().traceMode, meta = TRACE_LABEL_META[mode];
    const ftype = type === "polygon" ? "building_footprint" : mode !== "manual" ? meta.ftype : clsId === 2 ? "edge_of_pavement" : clsId === 3 ? "curb_flowline" : clsId === 8 ? "wire" : "polyline";
    const payload = { annotator_id: get().activeAnnotatorId, annotation_type: type, class_id: clsId, label: `${type === "polygon" ? "Building Polygon" : meta.title} #${get().geometries.length + 1}`, geometry: { vertices: verts, feature_type: ftype } };
    const localGeom: GeometricAnnotationDTO = {
      id: `demo-manual-${Date.now()}`, point_cloud_id: pc.id, annotator_id: payload.annotator_id, annotation_type: type,
      class_id: clsId, instance_id: get().geometries.length + 1, label: payload.label, geometry: payload.geometry,
      attributes: { coordinate_frame: "Local SLAM (m)", provenance: "Surveyor Draft" }, confidence: 1.0, source: "manual",
      review_status: "approved", original_geometry: payload.geometry, edit_count: 0, created_at: new Date().toISOString(),
    };
    const created = isDemoCloud(pc.id) ? localGeom : await api.createGeometry(pc.id, payload).catch(() => localGeom);
    set((s) => ({ ...pushEntry(s, { kind: "geom_create", label: created.label, geom: created }), geometries: [created, ...s.geometries], draftVertices: [], draftUndoStack: [], draftRedoStack: [], traceStatusMsg: null, selectedGeometryId: created.id }));
    await get().loadHitlSummary(pc.id);
  },
  createOBBGeometry: async (obb) => {
    const pc = useViewerStore.getState().activePointCloud;
    if (!pc) return;
    const payload = { annotator_id: get().activeAnnotatorId, annotation_type: "obb" as const, class_id: get().activeClass, label: `3D Box #${get().geometries.length + 1}`, geometry: obb };
    const localGeom: GeometricAnnotationDTO = {
      id: `demo-obb-${Date.now()}`, point_cloud_id: pc.id, annotator_id: payload.annotator_id, annotation_type: "obb",
      class_id: payload.class_id, instance_id: get().geometries.length + 1, label: payload.label, geometry: obb,
      attributes: { coordinate_frame: "Local SLAM (m)", provenance: "Surveyor Draft" }, confidence: 1.0, source: "manual",
      review_status: "approved", original_geometry: obb, edit_count: 0, created_at: new Date().toISOString(),
    };
    const created = isDemoCloud(pc.id) ? localGeom : await api.createGeometry(pc.id, payload).catch(() => localGeom);
    set((s) => ({ ...pushEntry(s, { kind: "geom_create", label: created.label, geom: created }), geometries: [created, ...s.geometries], selectedGeometryId: created.id }));
    await get().loadHitlSummary(pc.id);
  },

  selectGeometry: (selectedGeometryId) => set({ selectedGeometryId, selectedVertexIndex: null }),
  setSelectedVertexIndex: (selectedVertexIndex) => set({ selectedVertexIndex }),
  deleteGeometry: async (id) => {
    const prev = get().geometries.find((g) => g.id === id);
    const pc = useViewerStore.getState().activePointCloud;
    if (!isDemoCloud(pc?.id) && !isDemoCloud(id)) await api.deleteGeometry(id).catch(() => {});
    set((s) => ({
      ...(prev ? pushEntry(s, { kind: "geom_delete", label: prev.label, geom: prev }) : {}),
      geometries: s.geometries.filter((g) => g.id !== id),
      selectedGeometryId: s.selectedGeometryId === id ? null : s.selectedGeometryId,
      selectedVertexIndex: s.selectedGeometryId === id ? null : s.selectedVertexIndex,
    }));
    if (pc) await get().loadHitlSummary(pc.id);
  },
  updateGeometry: async (id, patch, prevOverride) => {
    const prev = prevOverride ?? get().geometries.find((g) => g.id === id);
    const pc = useViewerStore.getState().activePointCloud;
    const localNext = prev ? applyLocalGeomPatch(prev, patch) : null;
    const updated = isDemoCloud(pc?.id) || isDemoCloud(id)
      ? localNext
      : await api.updateGeometry(id, { ...patch, annotator_id: get().activeAnnotatorId }).catch(() => localNext);
    if (!updated) return;
    set((s) => ({ ...(prev ? pushEntry(s, { kind: "geom_update", label: updated.label, id, prev, next: updated }) : {}), geometries: s.geometries.map((g) => (g.id === id ? updated : g)) }));
    if (pc) await get().loadHitlSummary(pc.id);
  },
  moveGeometryVertexLocal: (geomId, vertexIdx, pt) => set((s) => ({
    geometries: s.geometries.map((g) => (g.id === geomId && g.geometry.vertices ? { ...g, geometry: { ...g.geometry, vertices: g.geometry.vertices.map((v, i) => (i === vertexIdx ? pt : v)) } } : g)),
  })),
  moveGeometryObbLocal: (geomId, patch) => set((s) => ({ geometries: s.geometries.map((g) => (g.id === geomId ? { ...g, geometry: { ...g.geometry, ...patch } } : g)) })),
  commitGeometryEdit: async (geomId, prevSnapshot) => {
    const t = get().geometries.find((g) => g.id === geomId);
    if (t) await get().updateGeometry(geomId, { geometry: t.geometry as Record<string, unknown>, review_status: "corrected" }, prevSnapshot);
  },
  insertGeometryVertex: async (geomId, insertAtIdx, pt) => {
    const t = get().geometries.find((g) => g.id === geomId);
    if (!t?.geometry.vertices) return;
    const verts = [...t.geometry.vertices];
    verts.splice(insertAtIdx, 0, pt);
    await get().updateGeometry(geomId, { geometry: { ...t.geometry, vertices: verts }, review_status: "corrected" });
    set({ selectedVertexIndex: insertAtIdx });
  },
  deleteGeometryVertex: async (geomId, vertexIdx) => {
    const t = get().geometries.find((g) => g.id === geomId);
    if (!t?.geometry.vertices || t.geometry.vertices.length <= (t.annotation_type === "polygon" ? 3 : 2)) return;
    await get().updateGeometry(geomId, { geometry: { ...t.geometry, vertices: t.geometry.vertices.filter((_, i) => i !== vertexIdx) }, review_status: "corrected" });
    set({ selectedVertexIndex: null });
  },
  approveGeometry: async (geomId) => get().updateGeometry(geomId, { review_status: "approved" }),
  revertGeometry: async (geomId) => {
    const prev = get().geometries.find((g) => g.id === geomId);
    if (!prev) return;
    const pc = useViewerStore.getState().activePointCloud;
    const localReverted: GeometricAnnotationDTO = {
      ...prev,
      geometry: prev.original_geometry || prev.geometry,
      review_status: prev.source === "ai" ? "unreviewed" : "approved",
      attributes: { ...(prev.attributes || {}), hitl: undefined },
    };
    const updated = isDemoCloud(pc?.id) || isDemoCloud(geomId) ? localReverted : await api.revertGeometry(geomId).catch(() => localReverted);
    set((s) => ({ ...pushEntry(s, { kind: "geom_update", label: `Revert ${updated.label}`, id: geomId, prev, next: updated }), geometries: s.geometries.map((g) => (g.id === geomId ? updated : g)), selectedVertexIndex: null }));
    if (pc) await get().loadHitlSummary(pc.id);
  },
  smoothSelectedGeometry: async () => {
    const sel = get().geometries.find((g) => g.id === get().selectedGeometryId);
    if (!sel?.geometry.vertices || sel.geometry.vertices.length < 3) return;
    const smoothed = smoothPolyline3D(sel.geometry.vertices, 1);
    await get().updateGeometry(sel.id, { geometry: { ...sel.geometry, vertices: smoothed }, review_status: "corrected" });
    get().showHistoryToast(`Smoothed ${sel.label}`);
  },
  simplifySelectedGeometry: async () => {
    const sel = get().geometries.find((g) => g.id === get().selectedGeometryId);
    if (!sel?.geometry.vertices || sel.geometry.vertices.length < 3) return;
    const simplified = simplifyPolyline3D(sel.geometry.vertices, 0.025);
    await get().updateGeometry(sel.id, { geometry: { ...sel.geometry, vertices: simplified }, review_status: "corrected" });
    get().showHistoryToast(`Simplified ${sel.geometry.vertices.length} → ${simplified.length} pts`);
  },
  snapSelectedGeometryCorners: async (deriveBoc = false) => {
    const sel = get().geometries.find((g) => g.id === get().selectedGeometryId);
    const vs = useViewerStore.getState();
    const pc = vs.activePointCloud;
    if (!sel || sel.annotation_type !== "polyline" || !sel.geometry.vertices?.length) return;

    if (!isDemoCloud(pc?.id) && !isDemoCloud(sel.id)) {
      try {
        const res = await api.snapGeometryCorners(sel.id, deriveBoc);
        set((s) => ({
          ...pushEntry(s, { kind: "geom_update", label: `V3 Corner Snap (${res.snapped_stations} stns)`, id: sel.id, prev: sel, next: res.updated }),
          geometries: [...s.geometries.map((g) => (g.id === sel.id ? res.updated : g)), ...(res.derived_boc ? [res.derived_boc] : [])],
          selectedGeometryId: res.derived_boc ? res.derived_boc.id : s.selectedGeometryId,
        }));
        if (pc) await get().loadHitlSummary(pc.id);
        get().showHistoryToast(`V3 snapped ${res.snapped_stations} curb stations`);
        return;
      } catch {
        // fall through to local client V3 snapper
      }
    }

    if (!vs.cloudData) return;
    const ftype = String(sel.geometry.feature_type || sel.label || "top_of_curb");
    const res = snapPolylineCornersLocal(vs.cloudData.positions, sel.geometry.vertices, ftype, deriveBoc, vs.cloudData.classification);
    await get().updateGeometry(sel.id, { geometry: { ...sel.geometry, vertices: res.vertices }, review_status: "corrected" });
    if (res.bocVertices && pc) {
      const bocGeom: GeometricAnnotationDTO = {
        id: `demo-boc-${Date.now()}`,
        point_cloud_id: pc.id,
        annotator_id: get().activeAnnotatorId,
        annotation_type: "polyline",
        class_id: 3,
        instance_id: Number(sel.instance_id || 1) + 100,
        label: "Back of Curb (Coupled 0.49 ft / 15cm)",
        geometry: { vertices: res.bocVertices, feature_type: "back_of_curb" },
        attributes: { provenance: "Gen-8 V3 Coupled BOC", coordinate_frame: "Local SLAM", layer: "V-TOPO-CURB-BOC" },
        confidence: sel.confidence,
        source: sel.source,
        review_status: "corrected",
        original_geometry: { vertices: res.bocVertices, feature_type: "back_of_curb" },
        edit_count: 0,
        created_at: new Date().toISOString(),
      };
      set((s) => ({
        ...pushEntry(s, { kind: "geom_create", label: bocGeom.label, geom: bocGeom }),
        geometries: [bocGeom, ...s.geometries],
        selectedGeometryId: bocGeom.id,
      }));
      await get().loadHitlSummary(pc.id);
    }
    get().showHistoryToast(`V3 corner-locked ${res.snappedStations} stations`);
  },
  initExtendFromSelection: (multi) => {
    const { extendTargets, selectedGeometryId, geometries, extendAutoGroup } = get();
    if (extendTargets.length > 0) {
      let next = extendTargets;
      if (multi && next.length === 1 && extendAutoGroup) {
        next = findParallelCorridorBundle(next[0], geometries);
      } else if (!multi && next.length > 1) {
        const match = (selectedGeometryId && next.find((t) => t.geomId === selectedGeometryId)) || next[0];
        next = [match];
      }
      set({ extendTargets: next });
      get().refreshExtendPreview(null);
      return;
    }
    const sel = geometries.find((g) => g.id === selectedGeometryId);
    if (!sel || !isExtendablePolyline(sel)) return;
    const seed = buildExtendTarget(sel, "end");
    if (!seed) return;
    const targets = multi && extendAutoGroup ? findParallelCorridorBundle(seed, geometries) : [seed];
    set({ extendTargets: targets, extendStatusMsg: null });
    get().refreshExtendPreview(null);
  },
  setExtendTargetFromClick: (geomId, end, multi, toggleMember = false) => {
    const { geometries, extendTargets, extendAutoGroup } = get();
    const geom = geometries.find((g) => g.id === geomId);
    if (!geom || !isExtendablePolyline(geom)) return;

    if (multi && toggleMember && extendTargets.length > 0) {
      if (extendTargets.some((t) => t.geomId === geomId)) {
        const remaining = extendTargets.filter((t) => t.geomId !== geomId);
        set({ extendTargets: remaining, extendPreview: null, extendStatusMsg: remaining.length === 0 ? null : get().extendStatusMsg });
        if (remaining.length > 0) get().refreshExtendPreview(null);
        return;
      }
      const refT = extendTargets[0].tangent2D;
      const candA = buildExtendTarget(geom, end);
      const candB = buildExtendTarget(geom, end === "end" ? "start" : "end");
      const dotA = candA ? candA.tangent2D[0] * refT[0] + candA.tangent2D[1] * refT[1] : -1;
      const dotB = candB ? candB.tangent2D[0] * refT[0] + candB.tangent2D[1] * refT[1] : -1;
      const picked = dotB > dotA + 0.1 ? candB : candA;
      if (!picked) return;
      set({ extendTargets: [...extendTargets.slice(0, 5), picked], selectedGeometryId: geomId });
      get().refreshExtendPreview(null);
      return;
    }

    const seed = buildExtendTarget(geom, end);
    if (!seed) return;
    const targets = multi && extendAutoGroup ? findParallelCorridorBundle(seed, geometries) : [seed];
    set({ extendTargets: targets, selectedGeometryId: geomId, selectedVertexIndex: null });
    get().refreshExtendPreview(null);
  },
  removeExtendTarget: (geomId) => {
    const remaining = get().extendTargets.filter((t) => t.geomId !== geomId);
    set({ extendTargets: remaining, extendPreview: null, extendStatusMsg: remaining.length === 0 ? null : get().extendStatusMsg });
    if (remaining.length > 0) get().refreshExtendPreview(null);
  },
  flipExtendEnds: () => {
    const { extendTargets, geometries, extendAutoGroup } = get();
    if (extendTargets.length === 0) return;
    const flipped = extendTargets
      .map((t) => {
        const g = geometries.find((item) => item.id === t.geomId);
        return g ? buildExtendTarget(g, t.end === "end" ? "start" : "end") : null;
      })
      .filter((t): t is ExtendTarget => Boolean(t));
    const tool = useViewerStore.getState().activeTool;
    const next = tool === "multiline_extend" && flipped.length === 1 && extendAutoGroup ? findParallelCorridorBundle(flipped[0], geometries) : flipped;
    set({ extendTargets: next });
    get().refreshExtendPreview(null);
  },
  clearExtendSession: () => set({ extendTargets: [], extendPreview: null, extendStatusMsg: null }),
  setExtendStepM: (stepM) => {
    set({ extendStepM: Math.max(0.2, Math.min(2.5, stepM)) });
    if (get().extendTargets.length > 0) get().refreshExtendPreview(null);
  },
  setExtendMaxDistM: (distM) => {
    set({ extendMaxDistM: Math.max(1.5, Math.min(35, distM)) });
    if (get().extendTargets.length > 0) get().refreshExtendPreview(null);
  },
  setExtendLockSpacing: (extendLockSpacing) => {
    set({ extendLockSpacing });
    if (get().extendTargets.length > 0) get().refreshExtendPreview(null);
  },
  setExtendAutoGroup: (extendAutoGroup) => {
    const { extendTargets, geometries } = get();
    const tool = useViewerStore.getState().activeTool;
    let next = extendTargets;
    if (tool === "multiline_extend" && extendAutoGroup && extendTargets.length === 1) {
      next = findParallelCorridorBundle(extendTargets[0], geometries);
    }
    set({ extendAutoGroup, extendTargets: next });
    if (next.length > 0) get().refreshExtendPreview(null);
  },
  refreshExtendPreview: (guidePt = null) => {
    const { extendTargets, geometries, extendStepM, extendMaxDistM, extendLockSpacing } = get();
    if (extendTargets.length === 0) {
      set({ extendPreview: null, extendStatusMsg: null });
      return;
    }
    const vs = useViewerStore.getState();
    const useDet = Boolean(vs.limitBox?.enabled && vs.detailEnabled && vs.detailCloudData && vs.detailSpatialIndex);
    const cloud = useDet ? vs.detailCloudData : vs.cloudData;
    const sIdx = useDet ? vs.detailSpatialIndex : vs.spatialIndex;
    if (!cloud || !sIdx) {
      set({ extendPreview: null, extendStatusMsg: "Point cloud not loaded" });
      return;
    }
    const preview = computeMultiLineExtend(cloud, sIdx, extendTargets, geometries, {
      stepM: extendStepM,
      maxDistM: extendMaxDistM,
      guidePt,
      lockSpacing: extendLockSpacing,
    });
    if (!preview || preview.tracks.every((t) => t.added.length === 0)) {
      set({ extendPreview: preview, extendStatusMsg: "Feature ended — try Flip Ends [R] or click ahead" });
      return;
    }
    const hasBridge = preview.tracks.some((t) => t.stopReason === "bridged");
    const status = `${preview.tracks.length} line${preview.tracks.length > 1 ? "s" : ""} · +${formatLength(preview.totalAddedLengthM, vs.displayUnit, 1)}${hasBridge ? " • Bridge ready" : ""}`;
    set({ extendPreview: preview, extendStatusMsg: status });
  },
  commitExtendPreview: async () => {
    const { extendPreview, extendTargets, geometries, activeAnnotatorId } = get();
    const vs = useViewerStore.getState();
    const pc = vs.activePointCloud;
    if (!pc || !extendPreview) return;

    const validTracks = extendPreview.tracks.filter((t) => t.added.length > 0);
    if (validTracks.length === 0) {
      get().showHistoryToast("Nothing to extend at current heading");
      return;
    }

    const offline = isDemoCloud(pc.id);
    const batchUpdates: { id: string; prev: GeometricAnnotationDTO; next: GeometricAnnotationDTO }[] = [];
    const nextById = new Map<string, GeometricAnnotationDTO>();

    for (const tr of validTracks) {
      const prev = geometries.find((g) => g.id === tr.geomId);
      if (!prev?.geometry.vertices) continue;
      const nextVerts = buildExtendedVertices(prev.geometry.vertices, tr.end, tr.added);
      const nextLen = Number(computePolylineLength3D(nextVerts).toFixed(3));
      const patched = applyLocalGeomPatch(prev, {
        geometry: { ...prev.geometry, vertices: nextVerts },
        review_status: "corrected",
      });
      patched.attributes = { ...(patched.attributes || {}), length_m: nextLen };
      const updated = offline || isDemoCloud(prev.id)
        ? patched
        : await api.updateGeometry(prev.id, { annotator_id: activeAnnotatorId, geometry: patched.geometry as Record<string, unknown>, review_status: "corrected" }).catch(() => patched);
      batchUpdates.push({ id: prev.id, prev, next: updated });
      nextById.set(prev.id, updated);
    }

    if (batchUpdates.length === 0) return;

    const updatedGeoms = geometries.map((g) => nextById.get(g.id) ?? g);
    const nextTargets: ExtendTarget[] = [];
    for (const t of extendTargets) {
      const g = nextById.get(t.geomId) ?? updatedGeoms.find((item) => item.id === t.geomId);
      if (!g) continue;
      const refreshed = buildExtendTarget(g, t.end);
      if (refreshed) nextTargets.push(refreshed);
    }

    const toastLabel =
      batchUpdates.length === 1
        ? `Extended ${batchUpdates[0].next.label} (+${formatLength(extendPreview.totalAddedLengthM, vs.displayUnit, 1)})`
        : `Extended ${batchUpdates.length} lines (+${formatLength(extendPreview.totalAddedLengthM, vs.displayUnit, 1)})`;

    set((s) => ({
      ...pushEntry(s, { kind: "geom_batch_update", label: toastLabel, updates: batchUpdates }),
      geometries: updatedGeoms,
      extendTargets: nextTargets,
      extendPreview: null,
    }));

    await get().loadHitlSummary(pc.id);
    get().showHistoryToast(toastLabel);
    if (nextTargets.length > 0) get().refreshExtendPreview(null);
  },
  runGen8Extract: async (includeAlta = true) => {
    const pc = useViewerStore.getState().activePointCloud;
    if (!pc) return;
    if (isDemoCloud(pc.id)) {
      get().showHistoryToast("Static demo uses pre-baked Gen-8 V3 extraction");
      return;
    }
    try {
      const res = await api.gen8Extract(pc.id, includeAlta);
      set({ geometries: res.annotations, selectedGeometryId: res.annotations[0]?.id ?? null });
      await useViewerStore.getState().reloadPointCloudBinary(get().activeAnnotatorId);
      await get().loadHitlSummary(pc.id);
      get().showHistoryToast(`Gen-8 extracted ${res.feature_count} CAD features`);
    } catch (err) {
      get().showHistoryToast(err instanceof Error ? err.message : "Gen-8 extraction requires local backend");
    }
  },
  loadHitlSummary: async (pointCloudId) => {
    if (isDemoCloud(pointCloudId)) {
      set({ hitlSummary: computeLocalHitlSummary(get().geometries) });
      return;
    }
    try { set({ hitlSummary: await api.getHitlSummary(pointCloudId) }); }
    catch { set({ hitlSummary: computeLocalHitlSummary(get().geometries) }); }
  },
  syncCadToLabels: async (geometryIds) => {
    const pc = useViewerStore.getState().activePointCloud;
    if (!pc || isDemoCloud(pc.id)) {
      get().showHistoryToast("Static demo — point labels synced in memory");
      return;
    }
    set({ syncingLabels: true });
    try {
      const res = await api.syncCadToLabels(pc.id, { annotator_id: get().activeAnnotatorId, geometry_ids: geometryIds, tolerance_m: 0.55 });
      set({ lastSyncResult: { updated_points: res.updated_points, geometries_synced: res.geometries_synced }, syncingLabels: false });
      await useViewerStore.getState().reloadPointCloudBinary(get().activeAnnotatorId);
      await get().loadConsensus(pc.id);
    } catch (err) { console.error("Failed syncing CAD to labels", err); set({ syncingLabels: false }); }
  },
  loadConsensus: async (pointCloudId) => {
    if (isDemoCloud(pointCloudId)) { set({ consensus: null }); return; }
    try { set({ consensus: await api.getConsensus(pointCloudId) }); }
    catch { set({ consensus: null }); }
  },
  resolveConsensus: async (strategy) => {
    const pc = useViewerStore.getState().activePointCloud;
    if (!pc) return;
    await api.resolveConsensus(pc.id, { target_annotator_id: get().activeAnnotatorId, strategy });
    await useViewerStore.getState().reloadPointCloudBinary(get().activeAnnotatorId);
    await get().loadConsensus(pc.id);
  },
}));
