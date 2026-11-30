import { create } from "zustand";
import { api, AnnotatorDTO, ConsensusMetricsDTO, GeometricAnnotationDTO, HitlSummaryDTO } from "@/lib/api";
import { Vec3 } from "@/lib/spatial";
import { useViewerStore } from "@/stores/viewerStore";

export interface LabelAction {
  indices: number[];
  prevLabels: number[];
  nextLabels: number[];
}

interface LabelState {
  annotators: AnnotatorDTO[];
  activeAnnotatorId: string;

  activeClass: number;
  brushRadius: number;
  brushMode: "paint" | "erase";

  snapToClass: boolean;
  orthoSnapEnabled: boolean;
  autoTraceEnabled: boolean;

  undoStack: LabelAction[];
  redoStack: LabelAction[];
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

  // Actions
  loadAnnotators: () => Promise<void>;
  setActiveAnnotator: (annotatorId: string) => Promise<void>;
  setActiveClass: (classId: number) => void;
  setBrushRadius: (r: number) => void;
  setBrushMode: (mode: "paint" | "erase") => void;
  setSnapToClass: (v: boolean) => void;
  setOrthoSnapEnabled: (v: boolean) => void;
  setAutoTraceEnabled: (v: boolean) => void;

  applyPointLabels: (indices: number[], targetClass: number, recordUndo?: boolean) => void;
  commitPendingAction: (action: LabelAction) => void;
  undo: () => void;
  redo: () => void;
  saveLabels: () => Promise<void>;
  clearAllLabels: () => Promise<void>;

  loadGeometries: (pointCloudId: string) => Promise<void>;
  evaluateAllFits: () => Promise<void>;
  addDraftVertex: (pt: Vec3) => void;
  clearDraftVertices: () => void;
  commitDraftGeometry: (type: "polyline" | "polygon") => Promise<void>;
  createOBBGeometry: (obb: { center: Vec3; size: Vec3; yaw: number }) => Promise<void>;
  selectGeometry: (id: string | null) => void;
  setSelectedVertexIndex: (idx: number | null) => void;
  deleteGeometry: (id: string) => Promise<void>;
  updateGeometry: (
    id: string,
    patch: { class_id?: number; label?: string; geometry?: Record<string, unknown>; review_status?: string }
  ) => Promise<void>;
  moveGeometryVertexLocal: (geomId: string, vertexIdx: number, pt: Vec3) => void;
  moveGeometryObbLocal: (geomId: string, patch: { center?: Vec3; size?: Vec3; yaw?: number }) => void;
  commitGeometryEdit: (geomId: string) => Promise<void>;
  insertGeometryVertex: (geomId: string, insertAtIdx: number, pt: Vec3) => Promise<void>;
  deleteGeometryVertex: (geomId: string, vertexIdx: number) => Promise<void>;
  approveGeometry: (geomId: string) => Promise<void>;
  revertGeometry: (geomId: string) => Promise<void>;
  loadHitlSummary: (pointCloudId: string) => Promise<void>;
  syncCadToLabels: (geometryIds?: string[]) => Promise<void>;

  loadConsensus: (pointCloudId: string) => Promise<void>;
  resolveConsensus: (strategy: "majority" | "accept_a" | "accept_b") => Promise<void>;
}

export const useLabelStore = create<LabelState>((set, get) => ({
  annotators: [],
  activeAnnotatorId: "lead-surveyor",

  activeClass: 3, // Curb default
  brushRadius: 1.4,
  brushMode: "paint",

  snapToClass: true,
  orthoSnapEnabled: true,
  autoTraceEnabled: false,

  undoStack: [],
  redoStack: [],
  dirtyIndices: new Set<number>(),
  savingLabels: false,

  geometries: [],
  selectedGeometryId: null,
  selectedVertexIndex: null,
  draftVertices: [],
  consensus: null,
  hitlSummary: null,
  syncingLabels: false,
  evaluatingFits: false,
  lastSyncResult: null,

  loadAnnotators: async () => {
    const annotators = await api.listAnnotators();
    set({ annotators });
  },

  setActiveAnnotator: async (annotatorId: string) => {
    set({ activeAnnotatorId: annotatorId, undoStack: [], redoStack: [], dirtyIndices: new Set() });
    await useViewerStore.getState().reloadPointCloudBinary(annotatorId);
  },

  setActiveClass: (activeClass) => set({ activeClass }),
  setBrushRadius: (brushRadius) => set({ brushRadius }),
  setBrushMode: (brushMode) => set({ brushMode }),
  setSnapToClass: (snapToClass) => set({ snapToClass }),
  setOrthoSnapEnabled: (orthoSnapEnabled) => set({ orthoSnapEnabled }),
  setAutoTraceEnabled: (autoTraceEnabled) => set({ autoTraceEnabled }),

  applyPointLabels: (indices: number[], targetClass: number, recordUndo = true) => {
    const viewer = useViewerStore.getState();
    const cls = viewer.cloudData?.classification;
    if (!cls || indices.length === 0) return;

    const changedIdx: number[] = [];
    const prevLbl: number[] = [];
    const nextLbl: number[] = [];
    const dirty = new Set(get().dirtyIndices);

    for (let i = 0; i < indices.length; i++) {
      const idx = indices[i];
      if (cls[idx] !== targetClass) {
        changedIdx.push(idx);
        prevLbl.push(cls[idx]);
        nextLbl.push(targetClass);
        cls[idx] = targetClass;
        dirty.add(idx);
      }
    }

    if (changedIdx.length === 0) return;

    if (recordUndo) {
      set((s) => ({
        undoStack: [...s.undoStack.slice(-49), { indices: changedIdx, prevLabels: prevLbl, nextLabels: nextLbl }],
        redoStack: [],
        dirtyIndices: dirty,
      }));
    } else {
      set({ dirtyIndices: dirty });
    }
    viewer.bumpLabelRevision();
  },

  commitPendingAction: (action: LabelAction) => {
    if (action.indices.length === 0) return;
    set((s) => ({
      undoStack: [...s.undoStack.slice(-49), action],
      redoStack: [],
    }));
  },

  undo: () => {
    const stack = get().undoStack;
    if (stack.length === 0) return;
    const action = stack[stack.length - 1];
    const viewer = useViewerStore.getState();
    const cls = viewer.cloudData?.classification;
    if (!cls) return;

    const dirty = new Set(get().dirtyIndices);
    for (let i = 0; i < action.indices.length; i++) {
      cls[action.indices[i]] = action.prevLabels[i];
      dirty.add(action.indices[i]);
    }
    set((s) => ({
      undoStack: s.undoStack.slice(0, -1),
      redoStack: [...s.redoStack, action],
      dirtyIndices: dirty,
    }));
    viewer.bumpLabelRevision();
  },

  redo: () => {
    const stack = get().redoStack;
    if (stack.length === 0) return;
    const action = stack[stack.length - 1];
    const viewer = useViewerStore.getState();
    const cls = viewer.cloudData?.classification;
    if (!cls) return;

    const dirty = new Set(get().dirtyIndices);
    for (let i = 0; i < action.indices.length; i++) {
      cls[action.indices[i]] = action.nextLabels[i];
      dirty.add(action.indices[i]);
    }
    set((s) => ({
      redoStack: s.redoStack.slice(0, -1),
      undoStack: [...s.undoStack, action],
      dirtyIndices: dirty,
    }));
    viewer.bumpLabelRevision();
  },

  saveLabels: async () => {
    const viewer = useViewerStore.getState();
    const pc = viewer.activePointCloud;
    const cls = viewer.cloudData?.classification;
    const dirty = Array.from(get().dirtyIndices);
    if (!pc || !cls || dirty.length === 0) return;

    set({ savingLabels: true });
    try {
      const vals = dirty.map((idx) => cls[idx]);
      await api.saveLabelsDelta(pc.id, get().activeAnnotatorId, dirty, vals);
      set({ dirtyIndices: new Set(), savingLabels: false });
      await get().loadConsensus(pc.id);
    } catch (err) {
      console.error("Failed saving labels", err);
      set({ savingLabels: false });
    }
  },

  clearAllLabels: async () => {
    const viewer = useViewerStore.getState();
    const pc = viewer.activePointCloud;
    const cls = viewer.cloudData?.classification;
    if (!pc || !cls) return;

    const indices: number[] = [];
    const prevLabels: number[] = [];
    const nextLabels: number[] = [];
    for (let i = 0; i < cls.length; i++) {
      if (cls[i] !== 0) {
        indices.push(i);
        prevLabels.push(cls[i]);
        nextLabels.push(0);
        cls[i] = 0;
      }
    }
    if (indices.length > 0) {
      set((s) => ({
        undoStack: [...s.undoStack.slice(-49), { indices, prevLabels, nextLabels }],
        redoStack: [],
        dirtyIndices: new Set(),
      }));
      viewer.bumpLabelRevision();
    }
    set({ savingLabels: true });
    try {
      await api.saveFullLabels(pc.id, get().activeAnnotatorId, Array.from(cls));
      await get().loadConsensus(pc.id);
    } finally {
      set({ savingLabels: false });
    }
  },

  loadGeometries: async (pointCloudId: string) => {
    const geometries = await api.listGeometries(pointCloudId);
    set({ geometries });
    if (geometries.some((g) => !g.attributes?.fit)) {
      await get().evaluateAllFits();
    }
  },

  evaluateAllFits: async () => {
    const pc = useViewerStore.getState().activePointCloud;
    if (!pc) return;
    set({ evaluatingFits: true });
    try {
      const updated = await api.evaluateGeometryFits(pc.id);
      set({ geometries: updated });
    } catch (err) {
      console.error("Failed evaluating geometry fits", err);
    } finally {
      set({ evaluatingFits: false });
    }
  },

  addDraftVertex: (pt) => set((s) => ({ draftVertices: [...s.draftVertices, pt] })),
  clearDraftVertices: () => set({ draftVertices: [] }),

  commitDraftGeometry: async (type: "polyline" | "polygon") => {
    const verts = get().draftVertices;
    const pc = useViewerStore.getState().activePointCloud;
    if (!pc) return;
    if ((type === "polyline" && verts.length < 2) || (type === "polygon" && verts.length < 3)) {
      return;
    }
    const clsId = get().activeClass;
    const created = await api.createGeometry(pc.id, {
      annotator_id: get().activeAnnotatorId,
      annotation_type: type,
      class_id: clsId,
      label: `${type === "polygon" ? "Building Polygon" : "Traced Polyline"} #${get().geometries.length + 1}`,
      geometry: {
        vertices: verts,
        feature_type:
          type === "polygon"
            ? "building_footprint"
            : clsId === 2
            ? "edge_of_pavement"
            : clsId === 3
            ? "curb_flowline"
            : clsId === 8
            ? "wire"
            : "polyline",
      },
    });
    set((s) => ({
      geometries: [created, ...s.geometries],
      draftVertices: [],
      selectedGeometryId: created.id,
    }));
  },

  createOBBGeometry: async (obb) => {
    const pc = useViewerStore.getState().activePointCloud;
    if (!pc) return;
    const clsId = get().activeClass;
    const created = await api.createGeometry(pc.id, {
      annotator_id: get().activeAnnotatorId,
      annotation_type: "obb",
      class_id: clsId,
      label: `3D Box #${get().geometries.length + 1}`,
      geometry: obb,
    });
    set((s) => ({
      geometries: [created, ...s.geometries],
      selectedGeometryId: created.id,
    }));
  },

  selectGeometry: (selectedGeometryId) => set({ selectedGeometryId, selectedVertexIndex: null }),
  setSelectedVertexIndex: (selectedVertexIndex) => set({ selectedVertexIndex }),

  deleteGeometry: async (id: string) => {
    await api.deleteGeometry(id);
    set((s) => ({
      geometries: s.geometries.filter((g) => g.id !== id),
      selectedGeometryId: s.selectedGeometryId === id ? null : s.selectedGeometryId,
      selectedVertexIndex: s.selectedGeometryId === id ? null : s.selectedVertexIndex,
    }));
    const pc = useViewerStore.getState().activePointCloud;
    if (pc) await get().loadHitlSummary(pc.id);
  },

  updateGeometry: async (id, patch) => {
    const updated = await api.updateGeometry(id, {
      ...patch,
      annotator_id: get().activeAnnotatorId,
    });
    set((s) => ({
      geometries: s.geometries.map((g) => (g.id === id ? updated : g)),
    }));
    const pc = useViewerStore.getState().activePointCloud;
    if (pc) await get().loadHitlSummary(pc.id);
  },

  moveGeometryVertexLocal: (geomId, vertexIdx, pt) => {
    set((s) => ({
      geometries: s.geometries.map((g) => {
        if (g.id !== geomId || !g.geometry.vertices) return g;
        const nextVerts = g.geometry.vertices.map((v, i) => (i === vertexIdx ? pt : v));
        return {
          ...g,
          geometry: { ...g.geometry, vertices: nextVerts },
        };
      }),
    }));
  },

  moveGeometryObbLocal: (geomId, patch) => {
    set((s) => ({
      geometries: s.geometries.map((g) => {
        if (g.id !== geomId) return g;
        return {
          ...g,
          geometry: { ...g.geometry, ...patch },
        };
      }),
    }));
  },

  commitGeometryEdit: async (geomId) => {
    const target = get().geometries.find((g) => g.id === geomId);
    if (!target) return;
    await get().updateGeometry(geomId, {
      geometry: target.geometry as Record<string, unknown>,
      review_status: "corrected",
    });
  },

  insertGeometryVertex: async (geomId, insertAtIdx, pt) => {
    const target = get().geometries.find((g) => g.id === geomId);
    if (!target || !target.geometry.vertices) return;
    const verts = [...target.geometry.vertices];
    verts.splice(insertAtIdx, 0, pt);
    await get().updateGeometry(geomId, {
      geometry: { ...target.geometry, vertices: verts },
      review_status: "corrected",
    });
    set({ selectedVertexIndex: insertAtIdx });
  },

  deleteGeometryVertex: async (geomId, vertexIdx) => {
    const target = get().geometries.find((g) => g.id === geomId);
    if (!target || !target.geometry.vertices) return;
    const minVerts = target.annotation_type === "polygon" ? 3 : 2;
    if (target.geometry.vertices.length <= minVerts) return;
    const verts = target.geometry.vertices.filter((_, i) => i !== vertexIdx);
    await get().updateGeometry(geomId, {
      geometry: { ...target.geometry, vertices: verts },
      review_status: "corrected",
    });
    set({ selectedVertexIndex: null });
  },

  approveGeometry: async (geomId) => {
    await get().updateGeometry(geomId, { review_status: "approved" });
  },

  revertGeometry: async (geomId) => {
    const updated = await api.revertGeometry(geomId);
    set((s) => ({
      geometries: s.geometries.map((g) => (g.id === geomId ? updated : g)),
      selectedVertexIndex: null,
    }));
    const pc = useViewerStore.getState().activePointCloud;
    if (pc) await get().loadHitlSummary(pc.id);
  },

  loadHitlSummary: async (pointCloudId) => {
    const hitlSummary = await api.getHitlSummary(pointCloudId);
    set({ hitlSummary });
  },

  syncCadToLabels: async (geometryIds) => {
    const pc = useViewerStore.getState().activePointCloud;
    if (!pc) return;
    set({ syncingLabels: true });
    try {
      const res = await api.syncCadToLabels(pc.id, {
        annotator_id: get().activeAnnotatorId,
        geometry_ids: geometryIds,
        tolerance_m: 0.55,
      });
      set({
        lastSyncResult: {
          updated_points: res.updated_points,
          geometries_synced: res.geometries_synced,
        },
        syncingLabels: false,
      });
      await useViewerStore.getState().reloadPointCloudBinary(get().activeAnnotatorId);
      await get().loadConsensus(pc.id);
    } catch (err) {
      console.error("Failed syncing CAD to labels", err);
      set({ syncingLabels: false });
    }
  },

  loadConsensus: async (pointCloudId: string) => {
    const consensus = await api.getConsensus(pointCloudId);
    set({ consensus });
  },

  resolveConsensus: async (strategy) => {
    const pc = useViewerStore.getState().activePointCloud;
    if (!pc) return;
    await api.resolveConsensus(pc.id, {
      target_annotator_id: get().activeAnnotatorId,
      strategy,
    });
    await useViewerStore.getState().reloadPointCloudBinary(get().activeAnnotatorId);
    await get().loadConsensus(pc.id);
  },
}));
