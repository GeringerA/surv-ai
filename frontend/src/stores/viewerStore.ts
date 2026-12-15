import { create } from "zustand";
import { api, InterpMethod, ParsedClusterResult, ParsedPointCloud, ParsedSurfaceMesh, PointCloudDTO, ProjectDTO, shouldUseStaticDemoOnly } from "@/lib/api";
import { getCurrentCameraPivot } from "@/lib/cameraPerf";
import { MAX_CLASSES } from "@/lib/classes";
import { computeMagicSelection, MagicInfillPatch, MagicMode, ResolvedMagicMode, synthesizeGroundInfill } from "@/lib/magicSelect";
import { SpatialIndex, Vec3 } from "@/lib/spatial";
import { normalizeSurveyUnit, SurveyUnit } from "@/lib/units";

export type ColorMode = "rgb" | "elevation" | "intensity" | "classification" | "confidence" | "consensus" | "clusters" | "relief";
export type ActiveTool = "orbit" | "cad_edit" | "measure" | "paint" | "lasso" | "magic" | "limit_box" | "obb" | "polyline" | "polygon" | "line_extend" | "multiline_extend";
export type CloudDisplayMode = "full" | "dimmed" | "hidden";
export type CameraPreset = "iso" | "top" | "front" | "side";
export type CameraProjection = "perspective" | "orthographic";
export type NavMode = "orbit" | "walk";
export type CoordMode = "project" | "local";
export interface LimitBoxState { enabled: boolean; min: Vec3; max: Vec3; pointCount: number }
export interface ProfileSliceState { open: boolean; mode: "longitudinal" | "cross"; widthM: number; start: Vec3; end: Vec3; label: string; geomId?: string }
export interface InterpCloudMeta { method: InterpMethod | string; engine: string; originalCount: number; synthesizedCount: number; totalCount: number; factor: number; spacingBeforeMm: number; spacingAfterMm: number; durationSec: number }
export interface HoveredPointInfo { pos: Vec3; classId: number; intensity: number; confidence: number }
interface InferenceState { running: boolean; jobId: string | null; progress: number; stage: string; scanX: number | null; logs: string[] }
type StrokeStats = { count: number; mode: "paint" | "erase"; classId: number };
export type MagicStackItem = { erasedIndices: number[]; infillPatch: MagicInfillPatch | null };

interface ViewerState {
  projects: ProjectDTO[]; activeProjectId: string | null; pointClouds: PointCloudDTO[]; activePointCloud: PointCloudDTO | null;
  cloudData: ParsedPointCloud | null; spatialIndex: SpatialIndex | null; labelRevision: number; loadingCloud: boolean;
  colorMode: ColorMode; cloudDisplayMode: CloudDisplayMode; showAiGhost: boolean; pointSize: number; clipZRange: [number, number];
  visibleClasses: Record<number, boolean>; labelOverlayEnabled: boolean; labelOverlayOpacity: number; activeStrokeStats: StrokeStats | null; activeTool: ActiveTool;
  cameraPreset: { preset: CameraPreset; seq: number }; cameraFocusTarget: { center: Vec3; radius: number; seq: number } | null; cameraPivotTarget: { point: Vec3; zoomFactor?: number; seq: number } | null;
  detailCloudData: ParsedPointCloud | null; detailSpatialIndex: SpatialIndex | null; detailCloudMeta: { rawCount: number; returnedCount: number; fullDensity: boolean; durationSec: number } | null;
  detailLoading: boolean; detailError: string | null; detailEnabled: boolean;
  crispPointMode: boolean; hyperZoomSplat: boolean; cameraFov: number; crackContrast: number; showSynthesizedPoints: boolean;
  interpMethod: InterpMethod; interpFactor: 2 | 4 | 8; interpMaxGapM: number; interpEdgePreserve: number; interpLoading: boolean; interpError: string | null; interpMeta: InterpCloudMeta | null;
  showFeatureLabels: boolean; showBoundingBoxes: boolean; hoveredGeometryId: string | null; hoveredPointInfo: HoveredPointInfo | null;
  cadCategoryFilter: number | "all"; isolateSelectedCad: boolean; profileSlice: ProfileSliceState | null; limitBox: LimitBoxState | null;
  surfaceMesh: ParsedSurfaceMesh | null; meshVisible: boolean; meshWireframe: boolean; meshLoading: boolean; meshError: string | null; meshMode: "tin_25d" | "open3d_3d";
  clusterResult: ParsedClusterResult | null; clusterRevision: number; selectedClusterIds: number[]; clusterLoading: boolean; clusterError: string | null; savingLimitBoxTile: boolean;
  magicMode: MagicMode; magicTolerance: number; magicInfillEnabled: boolean; magicSelectedIndices: number[];
  magicSelectionMeta: { resolvedMode: ResolvedMagicMode; count: number; size: Vec3; center: Vec3 } | null;
  magicLastSeeds: number[]; magicErasedMask: Uint8Array | null; magicErasedCount: number; magicInfillPatches: MagicInfillPatch[];
  magicUndoStack: MagicStackItem[]; magicRedoStack: MagicStackItem[]; magicRevision: number; magicSaving: boolean;
  measurePoints: Vec3[]; cursorWorldPos: Vec3 | null; fps: number; displayUnit: SurveyUnit; cameraProjection: CameraProjection; navMode: NavMode;
  orthoMode: boolean; osnapEnabled: boolean; coordMode: CoordMode; surveyPlanMode: boolean; flattenToGround: boolean;
  prev3dView: { projection: CameraProjection; cloudMode: CloudDisplayMode } | null; inference: InferenceState;

  loadInitialWorkspace: (preferredPcId?: string) => Promise<void>;
  selectPointCloud: (pcId: string, annotatorId?: string) => Promise<void>;
  reloadPointCloudBinary: (annotatorId?: string) => Promise<void>;
  bumpLabelRevision: () => void; setColorMode: (mode: ColorMode) => void; setDisplayUnit: (unit: SurveyUnit) => void;
  setCameraProjection: (proj: CameraProjection) => void; toggleCameraProjection: () => void; setNavMode: (mode: NavMode) => void; toggleNavMode: () => void;
  toggleSurveyPlanMode: () => void; setFlattenToGround: (v: boolean) => void; toggleFlattenToGround: () => void;
  setOrthoMode: (v: boolean) => void; toggleOrthoMode: () => void; setOsnapEnabled: (v: boolean) => void; toggleOsnapEnabled: () => void; toggleCoordMode: () => void;
  setCloudDisplayMode: (mode: CloudDisplayMode) => void; setShowAiGhost: (show: boolean) => void; setPointSize: (size: number) => void;
  setClipZRange: (range: [number, number]) => void; toggleClassVisibility: (classId: number) => void; setActiveTool: (tool: ActiveTool) => void;
  triggerCameraPreset: (preset: CameraPreset) => void; focusOnBounds: (center: Vec3, radius?: number) => void; setOrbitPivot: (point: Vec3, zoomFactor?: number) => void;
  loadLimitBoxFullRes: (maxPoints?: number) => Promise<void>; toggleDetailEnabled: () => void; clearDetailCloud: () => void;
  toggleCrispPointMode: () => void; toggleHyperZoomSplat: () => void; setCameraFov: (fov: number) => void; streamHdAtPivot: (radiusM?: number) => void;
  setCrackContrast: (v: number) => void; toggleShowSynthesizedPoints: () => void;
  setInterpConfig: (patch: Partial<{ method: InterpMethod; factor: 2 | 4 | 8; maxGapM: number; edgePreserve: number }>) => void;
  runLimitBoxInterpolate: (opts?: { maxOutputPoints?: number }) => Promise<void>; resetLimitBoxToRaw: () => Promise<void>;
  setShowFeatureLabels: (show: boolean) => void; setShowBoundingBoxes: (show: boolean) => void; toggleShowBoundingBoxes: () => void;
  setHoveredGeometryId: (id: string | null) => void; setHoveredPointInfo: (info: HoveredPointInfo | null) => void;
  setCadCategoryFilter: (cat: number | "all") => void; setIsolateSelectedCad: (v: boolean) => void;
  setLimitBox: (box: LimitBoxState | null) => void; updateLimitBoxZ: (minZ: number, maxZ: number) => void; clearLimitBox: () => void; inspectLimitBox3D: () => void;
  generateSurfaceMesh: (opts?: { mode?: "tin_25d" | "open3d_3d"; useLimitBox?: boolean; resolutionM?: number }) => Promise<void>;
  toggleMeshVisible: () => Promise<void>; toggleMeshWireframe: () => void; clearSurfaceMesh: () => void;
  runPointCloudClustering: (opts: { algorithm: "dbscan" | "kmeans"; sensitivity: number; zWeight: number; colorWeight: number; intensityWeight: number; excludeGround: boolean; minClusterSize: number; useLimitBox: boolean; annotatorId?: string | null }) => Promise<void>;
  toggleClusterSelection: (clusterId: number, additive?: boolean) => void; setSelectedClusterIds: (ids: number[]) => void; clearClusterResult: () => void;
  assignSelectedClustersToClass: (targetClassId: number) => Promise<number>; saveLimitBoxAsTile: (customName?: string) => Promise<PointCloudDTO | null>;
  setMagicMode: (mode: MagicMode) => void; setMagicTolerance: (tol: number) => void; setMagicInfillEnabled: (enabled: boolean) => void;
  runMagicGrab: (seedIndices: number[], op?: "replace" | "add" | "subtract") => void; rerunMagicWithTolerance: (nextTol: number) => void;
  clearMagicSelection: () => void; magicEraseSelected: () => void; undoMagicErase: () => void; redoMagicErase: () => void; restoreAllMagicErased: () => void; commitMagicToBackend: () => Promise<boolean>;
  openProfileSlice: (slice: Omit<ProfileSliceState, "open" | "widthM" | "mode"> & { mode?: "longitudinal" | "cross"; widthM?: number }) => void;
  closeProfileSlice: () => void; setProfileSliceMode: (mode: "longitudinal" | "cross") => void; setProfileSliceWidth: (widthM: number) => void;
  addMeasurePoint: (pt: Vec3) => void; clearMeasurePoints: () => void; setCursorWorldPos: (pos: Vec3 | null) => void; setFps: (fps: number) => void;
  setLabelOverlayEnabled: (v: boolean) => void; toggleLabelOverlay: () => void; setLabelOverlayOpacity: (v: number) => void;
  setActiveStrokeStats: (stats: StrokeStats | null) => void; setInferenceState: (patch: Partial<InferenceState>) => void;
}

const defaultVisibility: Record<number, boolean> = Object.fromEntries(Array.from({ length: MAX_CLASSES }, (_, i) => [i, true]));
const MAGIC_RESET_STATE = { magicSelectedIndices: [] as number[], magicSelectionMeta: null as ViewerState["magicSelectionMeta"], magicLastSeeds: [] as number[], magicErasedMask: null as Uint8Array | null, magicErasedCount: 0, magicInfillPatches: [] as MagicInfillPatch[], magicUndoStack: [] as MagicStackItem[], magicRedoStack: [] as MagicStackItem[], magicRevision: 0, magicSaving: false };
const DETAIL_RESET_STATE = { detailCloudData: null as ParsedPointCloud | null, detailSpatialIndex: null as SpatialIndex | null, detailCloudMeta: null as ViewerState["detailCloudMeta"], detailLoading: false, detailError: null as string | null, interpLoading: false, interpError: null as string | null, interpMeta: null as InterpCloudMeta | null, showSynthesizedPoints: true, ...MAGIC_RESET_STATE };

let _detailRequestSeq = 0;

function getMagicTarget(state: ViewerState) {
  const det = Boolean(state.limitBox?.enabled && state.detailEnabled && state.detailCloudData && state.detailSpatialIndex && state.colorMode !== "clusters" && state.colorMode !== "consensus");
  return { cData: det ? state.detailCloudData : state.cloudData, sIdx: det ? state.detailSpatialIndex : state.spatialIndex };
}

export const useViewerStore = create<ViewerState>((set, get) => ({
  projects: [], activeProjectId: null, pointClouds: [], activePointCloud: null, cloudData: null, spatialIndex: null, labelRevision: 0, loadingCloud: false,
  colorMode: "rgb", cloudDisplayMode: "full", showAiGhost: true, pointSize: 2.4, clipZRange: [-50, 100], visibleClasses: defaultVisibility,
  labelOverlayEnabled: true, labelOverlayOpacity: 0.65, activeStrokeStats: null, activeTool: "orbit", cameraPreset: { preset: "iso", seq: 0 },
  cameraFocusTarget: null, cameraPivotTarget: null, detailEnabled: true, ...DETAIL_RESET_STATE,
  crispPointMode: true, hyperZoomSplat: false, cameraFov: 50, crackContrast: 0.0, interpMethod: "superres", interpFactor: 4, interpMaxGapM: 0.12, interpEdgePreserve: 0.75,
  showFeatureLabels: false, showBoundingBoxes: true, hoveredGeometryId: null, hoveredPointInfo: null, cadCategoryFilter: "all", isolateSelectedCad: false,
  profileSlice: null, limitBox: null, surfaceMesh: null, meshVisible: false, meshWireframe: false, meshLoading: false, meshError: null, meshMode: "tin_25d",
  clusterResult: null, clusterRevision: 0, selectedClusterIds: [], clusterLoading: false, clusterError: null, savingLimitBoxTile: false,
  magicMode: "auto", magicTolerance: 0.5, magicInfillEnabled: true, ...MAGIC_RESET_STATE,
  measurePoints: [], cursorWorldPos: null, fps: 60, displayUnit: "intl_ft", cameraProjection: "perspective", navMode: "orbit", orthoMode: false, osnapEnabled: true,
  coordMode: "project", surveyPlanMode: false, flattenToGround: false, prev3dView: null, inference: { running: false, jobId: null, progress: 0, stage: "Idle", scanX: null, logs: [] },

  loadInitialWorkspace: async (preferredPcId) => {
    const saved = typeof window !== "undefined" ? window.localStorage.getItem("survai_unit") : null;
    if (saved === "m" || saved === "us_ft" || saved === "intl_ft") set({ displayUnit: saved });
    const reqDemo = typeof window !== "undefined" ? new URLSearchParams(window.location.search).get("demo") : null;
    if (reqDemo === "co_intersection" || reqDemo === "x_nw_02" || reqDemo === "v_w_03" || shouldUseStaticDemoOnly()) {
      const pick = reqDemo === "v_w_03" || reqDemo === "x_nw_02" || reqDemo === "co_intersection" ? reqDemo : "co_intersection";
      await (await import("@/stores/demoCadStore")).useDemoCadStore.getState().switchDemoTile(pick);
      return;
    }
    try {
      const projects = await api.listProjects();
      if (projects.length === 0) {
        await (await import("@/stores/demoCadStore")).useDemoCadStore.getState().switchDemoTile("co_intersection");
        return;
      }
      const activeProjectId = projects[0].id, pointClouds = await api.listPointClouds(activeProjectId);
      set({ projects, activeProjectId, pointClouds });
      const target = (preferredPcId && pointClouds.find((p) => p.id === preferredPcId)) || pointClouds[0];
      if (target) await get().selectPointCloud(target.id, "lead-surveyor");
      else await (await import("@/stores/demoCadStore")).useDemoCadStore.getState().switchDemoTile("co_intersection");
    } catch {
      await (await import("@/stores/demoCadStore")).useDemoCadStore.getState().switchDemoTile("co_intersection");
    }
  },

  selectPointCloud: async (pcId, annotatorId = "lead-surveyor") => {
    set({ loadingCloud: true });
    try {
      const pc = get().pointClouds.find((p) => p.id === pcId) || null;
      const parsed = await api.fetchBinaryPointCloud(pcId, annotatorId, true);
      const spatialIndex = new SpatialIndex(parsed.positions, 1.25);
      void import("@/stores/labelStore").then((m) => m.useLabelStore.getState().resetHistory());
      const hasSaved = typeof window !== "undefined" && Boolean(window.localStorage.getItem("survai_unit"));
      const [bMin, bMax] = [spatialIndex.boundsMin, spatialIndex.boundsMax];
      set({
        activePointCloud: pc, cloudData: parsed, spatialIndex, colorMode: "rgb",
        displayUnit: get().displayUnit,
        clipZRange: [Math.floor(parsed.minZ - 1), Math.ceil(parsed.maxZ + 1)], limitBox: null, ...DETAIL_RESET_STATE, flattenToGround: false,
        surfaceMesh: null, meshVisible: false, meshError: null, clusterResult: null, selectedClusterIds: [], clusterError: null,
        labelRevision: get().labelRevision + 1, measurePoints: [], loadingCloud: false,
      });
      get().focusOnBounds([(bMin[0] + bMax[0]) * 0.5, (bMin[1] + bMax[1]) * 0.5, (bMin[2] + bMax[2]) * 0.5], Math.max(12, spatialIndex.diagonal * 0.38));
    } catch (err) {
      console.error("Failed loading point cloud", err);
      set({ loadingCloud: false });
    }
  },

  reloadPointCloudBinary: async (annotatorId = "lead-surveyor") => {
    const pc = get().activePointCloud;
    if (!pc) return;
    const parsed = await api.fetchBinaryPointCloud(pc.id, annotatorId, true);
    set({ cloudData: parsed, spatialIndex: get().spatialIndex || new SpatialIndex(parsed.positions, 1.25), labelRevision: get().labelRevision + 1 });
  },

  bumpLabelRevision: () => set((s) => ({ labelRevision: s.labelRevision + 1 })),
  setColorMode: (colorMode) => set({ colorMode }),
  setDisplayUnit: (displayUnit) => { if (typeof window !== "undefined") window.localStorage.setItem("survai_unit", displayUnit); set({ displayUnit }); },
  setCameraProjection: (cameraProjection) => set({ cameraProjection }),
  toggleCameraProjection: () => set((s) => ({ cameraProjection: s.cameraProjection === "perspective" ? "orthographic" : "perspective", surveyPlanMode: false })),
  setNavMode: (navMode) => set({ navMode }),
  toggleNavMode: () => set((s) => ({ navMode: s.navMode === "orbit" ? "walk" : "orbit" })),
  toggleSurveyPlanMode: () => set((s) => !s.surveyPlanMode
    ? { surveyPlanMode: true, flattenToGround: false, prev3dView: s.prev3dView || { projection: s.cameraProjection, cloudMode: s.cloudDisplayMode }, cameraProjection: "orthographic", cloudDisplayMode: "hidden", cameraPreset: { preset: "top", seq: s.cameraPreset.seq + 1 } }
    : { surveyPlanMode: false, prev3dView: null, cameraProjection: s.prev3dView?.projection || "perspective", cloudDisplayMode: s.prev3dView?.cloudMode || "full", cameraPreset: { preset: "iso", seq: s.cameraPreset.seq + 1 } }),
  setFlattenToGround: (flattenToGround) => set({ flattenToGround }),
  toggleFlattenToGround: () => set((s) => !s.flattenToGround
    ? { flattenToGround: true, surveyPlanMode: false, prev3dView: s.prev3dView || { projection: s.cameraProjection, cloudMode: s.cloudDisplayMode }, cameraProjection: "orthographic", cloudDisplayMode: s.cloudDisplayMode === "hidden" ? "full" : s.cloudDisplayMode, cameraPreset: { preset: "top", seq: s.cameraPreset.seq + 1 } }
    : { flattenToGround: false, prev3dView: null, cameraProjection: s.prev3dView?.projection || "perspective", cloudDisplayMode: s.prev3dView?.cloudMode || s.cloudDisplayMode }),
  setOrthoMode: (orthoMode) => set({ orthoMode }), toggleOrthoMode: () => set((s) => ({ orthoMode: !s.orthoMode })),
  setOsnapEnabled: (osnapEnabled) => set({ osnapEnabled }), toggleOsnapEnabled: () => set((s) => ({ osnapEnabled: !s.osnapEnabled })),
  toggleCoordMode: () => set((s) => ({ coordMode: s.coordMode === "project" ? "local" : "project" })),
  setCloudDisplayMode: (cloudDisplayMode) => set({ cloudDisplayMode }), setShowAiGhost: (showAiGhost) => set({ showAiGhost }),
  setPointSize: (pointSize) => set({ pointSize }), setClipZRange: (clipZRange) => set({ clipZRange }),
  toggleClassVisibility: (classId) => set((s) => ({ visibleClasses: { ...s.visibleClasses, [classId]: !s.visibleClasses[classId] } })),
  setActiveTool: (activeTool) => set({ activeTool }),
  triggerCameraPreset: (preset) => set((s) => ({ cameraPreset: { preset, seq: s.cameraPreset.seq + 1 }, surveyPlanMode: preset === "top" ? s.surveyPlanMode : false })),
  focusOnBounds: (center, radius = 6) => set((s) => ({ cameraFocusTarget: { center, radius, seq: (s.cameraFocusTarget?.seq || 0) + 1 } })),
  setOrbitPivot: (point, zoomFactor) => set((s) => ({ cameraPivotTarget: { point, zoomFactor, seq: (s.cameraPivotTarget?.seq || 0) + 1 } })),

  loadLimitBoxFullRes: async (maxPoints = 2_000_000) => {
    const { activePointCloud: pc, limitBox: lb } = get();
    if (!pc || !lb?.enabled) return;
    const reqId = ++_detailRequestSeq;
    set({ detailLoading: true, detailError: null, interpLoading: false, interpError: null, interpMeta: null, showSynthesizedPoints: true });
    try {
      const res = await api.fetchBinaryRoi(pc.id, { bounds_min: lb.min, bounds_max: lb.max, max_points: maxPoints });
      if (reqId !== _detailRequestSeq) return;
      set((s) => ({
        detailCloudData: res.cloud, detailSpatialIndex: new SpatialIndex(res.cloud.positions, 0.25, 200_000),
        detailCloudMeta: { rawCount: res.rawCount, returnedCount: res.returnedCount, fullDensity: res.fullDensity, durationSec: res.durationSec },
        detailLoading: false, detailError: null, detailEnabled: true, interpMeta: null, ...MAGIC_RESET_STATE,
        limitBox: s.limitBox ? { ...s.limitBox, pointCount: res.returnedCount } : s.limitBox,
      }));
    } catch (err) { if (reqId === _detailRequestSeq) set({ detailLoading: false, detailError: err instanceof Error ? err.message : String(err) }); }
  },
  toggleDetailEnabled: () => set((s) => ({ detailEnabled: !s.detailEnabled })),
  clearDetailCloud: () => { _detailRequestSeq += 1; set({ ...DETAIL_RESET_STATE }); },
  toggleCrispPointMode: () => set((s) => ({ crispPointMode: !s.crispPointMode, hyperZoomSplat: !s.crispPointMode ? false : s.hyperZoomSplat })),
  toggleHyperZoomSplat: () => set((s) => ({ hyperZoomSplat: !s.hyperZoomSplat, crispPointMode: !s.hyperZoomSplat ? false : s.crispPointMode })),
  setCameraFov: (fov) => set({ cameraFov: Math.max(3, Math.min(60, Math.round(fov * 10) / 10)) }),
  streamHdAtPivot: (radiusM = 5.0) => {
    const { activePointCloud: pc, cloudData: cData, spatialIndex: sIdx, cursorWorldPos, setLimitBox } = get();
    if (!pc || !cData) return;
    const pivot = getCurrentCameraPivot() ?? cursorWorldPos;
    const cx = pivot ? pivot[0] : sIdx ? (sIdx.boundsMin[0] + sIdx.boundsMax[0]) * 0.5 : 0;
    const cy = pivot ? pivot[1] : sIdx ? (sIdx.boundsMin[1] + sIdx.boundsMax[1]) * 0.5 : 0;
    const r = Math.max(1.5, Math.min(25, radiusM)), [minX, maxX, minY, maxY] = [cx - r, cx + r, cy - r, cy + r];
    let count = 0;
    for (let i = 0; i < cData.pointCount; i++) {
      const o = i * 3;
      if (cData.positions[o] >= minX && cData.positions[o] <= maxX && cData.positions[o + 1] >= minY && cData.positions[o + 1] <= maxY) count++;
    }
    setLimitBox({ enabled: true, min: [minX, minY, cData.minZ - 0.5], max: [maxX, maxY, cData.maxZ + 0.5], pointCount: count });
  },
  setCrackContrast: (crackContrast) => set({ crackContrast: Math.max(0, Math.min(1, crackContrast)) }),
  toggleShowSynthesizedPoints: () => set((s) => ({ showSynthesizedPoints: !s.showSynthesizedPoints })),
  setInterpConfig: (patch) => set((s) => ({ interpMethod: patch.method ?? s.interpMethod, interpFactor: patch.factor ?? s.interpFactor, interpMaxGapM: patch.maxGapM ?? s.interpMaxGapM, interpEdgePreserve: patch.edgePreserve ?? s.interpEdgePreserve })),
  runLimitBoxInterpolate: async (opts) => {
    const state = get(), { activePointCloud: pc, limitBox: lb } = state;
    if (!pc || !lb?.enabled || state.interpLoading) return;
    const reqId = ++_detailRequestSeq;
    set({ interpLoading: true, interpError: null });
    try {
      const res = await api.interpolateBinaryRoi(pc.id, { bounds_min: lb.min, bounds_max: lb.max, method: state.interpMethod, factor: state.interpFactor, max_gap_m: state.interpMaxGapM, edge_preserve: state.interpEdgePreserve, max_output_points: opts?.maxOutputPoints ?? 2_500_000 });
      if (reqId !== _detailRequestSeq) return;
      set((s) => ({
        detailCloudData: res.cloud, detailSpatialIndex: new SpatialIndex(res.cloud.positions, 0.25, 200_000), detailEnabled: true, showSynthesizedPoints: true, interpLoading: false, interpError: null,
        interpMeta: { method: res.method, engine: res.engine, originalCount: res.originalCount, synthesizedCount: res.synthesizedCount, totalCount: res.totalCount, factor: res.factor, spacingBeforeMm: res.spacingBeforeMm, spacingAfterMm: res.spacingAfterMm, durationSec: res.durationSec },
        ...MAGIC_RESET_STATE, limitBox: s.limitBox ? { ...s.limitBox, pointCount: res.totalCount } : s.limitBox,
      }));
    } catch (err) { if (reqId === _detailRequestSeq) set({ interpLoading: false, interpError: err instanceof Error ? err.message : String(err) }); }
  },
  resetLimitBoxToRaw: async () => {
    const { activePointCloud: pc, limitBox: lb, loadLimitBoxFullRes, clearDetailCloud } = get();
    if (!pc || !lb?.enabled) return;
    set({ interpMeta: null, interpError: null, interpLoading: false, showSynthesizedPoints: true });
    if ((pc.raw_point_count || pc.point_count) > pc.point_count) await loadLimitBoxFullRes(); else clearDetailCloud();
  },

  setShowFeatureLabels: (showFeatureLabels) => set({ showFeatureLabels }), setShowBoundingBoxes: (showBoundingBoxes) => set({ showBoundingBoxes }),
  toggleShowBoundingBoxes: () => set((s) => ({ showBoundingBoxes: !s.showBoundingBoxes })),
  setHoveredGeometryId: (hoveredGeometryId) => set({ hoveredGeometryId }), setHoveredPointInfo: (hoveredPointInfo) => set({ hoveredPointInfo }),
  setCadCategoryFilter: (cadCategoryFilter) => set({ cadCategoryFilter }), setIsolateSelectedCad: (isolateSelectedCad) => set({ isolateSelectedCad }),
  setLimitBox: (limitBox) => {
    _detailRequestSeq += 1;
    set({ limitBox, ...DETAIL_RESET_STATE, detailEnabled: true });
    if (!limitBox?.enabled) return;
    const pc = get().activePointCloud, area = Math.abs(limitBox.max[0] - limitBox.min[0]) * Math.abs(limitBox.max[1] - limitBox.min[1]);
    if (pc && (pc.raw_point_count || pc.point_count) > pc.point_count && area <= 3600) void get().loadLimitBoxFullRes();
  },
  updateLimitBoxZ: (minZ, maxZ) => set((s) => {
    if (!s.limitBox) return {};
    const lo = Math.min(minZ, maxZ - 0.1), hi = Math.max(maxZ, lo + 0.1);
    const nextMin: Vec3 = [s.limitBox.min[0], s.limitBox.min[1], lo], nextMax: Vec3 = [s.limitBox.max[0], s.limitBox.max[1], hi];
    let pointCount = s.limitBox.pointCount;
    if (s.cloudData) {
      const pos = s.cloudData.positions;
      pointCount = 0;
      for (let i = 0; i < pos.length; i += 3) if (pos[i] >= nextMin[0] && pos[i] <= nextMax[0] && pos[i + 1] >= nextMin[1] && pos[i + 1] <= nextMax[1] && pos[i + 2] >= lo && pos[i + 2] <= hi) pointCount++;
    }
    return { limitBox: { ...s.limitBox, min: nextMin, max: nextMax, pointCount } };
  }),
  clearLimitBox: () => { _detailRequestSeq += 1; set({ limitBox: null, ...DETAIL_RESET_STATE }); },
  inspectLimitBox3D: () => {
    const lb = get().limitBox;
    if (!lb?.enabled) return;
    set({ surveyPlanMode: false, prev3dView: null, cameraProjection: "perspective", cloudDisplayMode: "full", activeTool: "orbit" });
    get().focusOnBounds([(lb.min[0] + lb.max[0]) * 0.5, (lb.min[1] + lb.max[1]) * 0.5, (lb.min[2] + lb.max[2]) * 0.5], Math.max(1.5, Math.hypot(lb.max[0] - lb.min[0], lb.max[1] - lb.min[1], lb.max[2] - lb.min[2]) * 0.7));
  },

  generateSurfaceMesh: async (opts) => {
    const state = get();
    if (!state.activePointCloud || state.meshLoading) return;
    const mode = opts?.mode || "tin_25d", useLb = Boolean(opts?.useLimitBox && state.limitBox?.enabled);
    set({ meshLoading: true, meshError: null, meshMode: mode });
    try {
      const mesh = await api.buildPointCloudMesh(state.activePointCloud.id, { mode, resolution_m: opts?.resolutionM ?? 0.25, surface_only: mode === "tin_25d", exclude_vegetation: true, poisson_depth: useLb ? 9 : 8, max_triangles: 250_000, annotator_id: "ai", bounds_min: useLb ? state.limitBox?.min : undefined, bounds_max: useLb ? state.limitBox?.max : undefined });
      const cur = get();
      set({ surfaceMesh: mesh, meshVisible: true, meshLoading: false, meshError: null, cloudDisplayMode: mode === "open3d_3d" && useLb ? "hidden" : cur.cloudDisplayMode === "full" ? "dimmed" : cur.cloudDisplayMode });
    } catch (err) { set({ meshLoading: false, meshError: err instanceof Error ? err.message : String(err) }); }
  },
  toggleMeshVisible: async () => { const s = get(); if (!s.meshLoading) { if (s.surfaceMesh) set({ meshVisible: !s.meshVisible }); else await s.generateSurfaceMesh({ mode: "tin_25d" }); } },
  toggleMeshWireframe: () => set((s) => ({ meshWireframe: !s.meshWireframe })),
  clearSurfaceMesh: () => set((s) => ({ surfaceMesh: null, meshVisible: false, meshWireframe: false, meshError: null, cloudDisplayMode: s.cloudDisplayMode === "dimmed" ? "full" : s.cloudDisplayMode })),

  runPointCloudClustering: async (opts) => {
    const state = get();
    if (!state.activePointCloud || state.clusterLoading) return;
    const useLb = Boolean(opts.useLimitBox && state.limitBox?.enabled);
    set({ clusterLoading: true, clusterError: null });
    try {
      const res = await api.clusterPointCloud(state.activePointCloud.id, { algorithm: opts.algorithm, sensitivity: opts.sensitivity, z_weight: opts.zWeight, color_weight: opts.colorWeight, intensity_weight: opts.intensityWeight, exclude_ground: opts.excludeGround, min_cluster_size: opts.minClusterSize, annotator_id: opts.annotatorId ?? undefined, bounds_min: useLb ? state.limitBox?.min : undefined, bounds_max: useLb ? state.limitBox?.max : undefined });
      set((s) => ({ clusterResult: res, clusterRevision: s.clusterRevision + 1, selectedClusterIds: [], clusterLoading: false, clusterError: null, colorMode: "clusters", cloudDisplayMode: s.cloudDisplayMode === "hidden" ? "full" : s.cloudDisplayMode }));
    } catch (err) { set({ clusterLoading: false, clusterError: err instanceof Error ? err.message : String(err) }); }
  },
  toggleClusterSelection: (clusterId, additive = true) => set((s) => ({
    selectedClusterIds: !additive ? (s.selectedClusterIds.length === 1 && s.selectedClusterIds[0] === clusterId ? [] : [clusterId]) : s.selectedClusterIds.includes(clusterId) ? s.selectedClusterIds.filter((x) => x !== clusterId) : [...s.selectedClusterIds, clusterId],
  })),
  setSelectedClusterIds: (selectedClusterIds) => set({ selectedClusterIds }),
  clearClusterResult: () => set((s) => ({ clusterResult: null, clusterRevision: s.clusterRevision + 1, selectedClusterIds: [], clusterError: null, colorMode: s.colorMode === "clusters" ? "classification" : s.colorMode })),
  assignSelectedClustersToClass: async (targetClassId) => {
    const { clusterResult: res, selectedClusterIds: sel } = get();
    if (!res || sel.length === 0) return 0;
    const selSet = new Set(sel), indices: number[] = [];
    for (let i = 0; i < res.pointClusters.length; i++) if (selSet.has(res.pointClusters[i])) indices.push(i);
    if (indices.length === 0) return 0;
    (await import("@/stores/labelStore")).useLabelStore.getState().applyPointLabels(indices, targetClassId, true);
    return indices.length;
  },
  saveLimitBoxAsTile: async (customName) => {
    const { activePointCloud: pc, limitBox: lb, savingLimitBoxTile, activeProjectId } = get();
    if (!pc || !lb?.enabled || savingLimitBoxTile) return null;
    set({ savingLimitBoxTile: true });
    try {
      const created = await api.cropAoiPointCloud(pc.id, { min_x: lb.min[0], max_x: lb.max[0], min_y: lb.min[1], max_y: lb.max[1], name: customName || `${pc.name} - Tile` });
      if (activeProjectId) set({ pointClouds: await api.listPointClouds(activeProjectId) });
      return created;
    } finally { set({ savingLimitBoxTile: false }); }
  },

  setMagicMode: (magicMode) => set({ magicMode }),
  setMagicTolerance: (magicTolerance) => set({ magicTolerance: Math.max(0.05, Math.min(1.0, magicTolerance)) }),
  setMagicInfillEnabled: (magicInfillEnabled) => set({ magicInfillEnabled }),
  runMagicGrab: (seedIndices, op = "replace") => {
    const state = get(), { cData, sIdx } = getMagicTarget(state);
    if (!cData || !sIdx || seedIndices.length === 0) return;
    const res = computeMagicSelection(seedIndices, sIdx, cData, state.magicMode, state.magicTolerance, state.magicErasedMask, state.limitBox, state.clipZRange);
    const nextIndices = op === "add" ? Array.from(new Set([...state.magicSelectedIndices, ...res.indices])) : op === "subtract" ? state.magicSelectedIndices.filter((i) => !new Set(res.indices).has(i)) : res.indices;
    const nextSeeds = op === "add" ? [...state.magicLastSeeds, ...seedIndices] : op === "subtract" ? (nextIndices.length === 0 ? [] : state.magicLastSeeds) : [...seedIndices];
    if (nextIndices.length === 0) { set((s) => ({ magicSelectedIndices: [], magicSelectionMeta: null, magicLastSeeds: nextSeeds, magicRevision: s.magicRevision + 1 })); return; }
    let [minX, minY, minZ] = res.boundsMin, [maxX, maxY, maxZ] = res.boundsMax;
    if (op !== "replace") {
      minX = minY = minZ = Infinity; maxX = maxY = maxZ = -Infinity;
      for (const idx of nextIndices) {
        const o = idx * 3, [x, y, z] = [cData.positions[o], cData.positions[o + 1], cData.positions[o + 2]];
        if (x < minX) minX = x; if (x > maxX) maxX = x; if (y < minY) minY = y; if (y > maxY) maxY = y; if (z < minZ) minZ = z; if (z > maxZ) maxZ = z;
      }
    }
    set((s) => ({ magicSelectedIndices: nextIndices, magicSelectionMeta: { resolvedMode: res.resolvedMode, count: nextIndices.length, center: [(minX + maxX) * 0.5, (minY + maxY) * 0.5, (minZ + maxZ) * 0.5], size: [Math.max(0.01, maxX - minX), Math.max(0.01, maxY - minY), Math.max(0.01, maxZ - minZ)] }, magicLastSeeds: nextSeeds, magicRevision: s.magicRevision + 1 }));
  },
  rerunMagicWithTolerance: (nextTol) => { set({ magicTolerance: Math.max(0.05, Math.min(1.0, nextTol)) }); if (get().magicLastSeeds.length > 0) get().runMagicGrab(get().magicLastSeeds, "replace"); },
  clearMagicSelection: () => set((s) => ({ magicSelectedIndices: [], magicSelectionMeta: null, magicLastSeeds: [], magicRevision: s.magicRevision + 1 })),
  magicEraseSelected: () => {
    const state = get(), { cData, sIdx } = getMagicTarget(state);
    if (state.magicSelectedIndices.length === 0 || !cData || !sIdx) return;
    const mask = state.magicErasedMask?.length === cData.pointCount ? new Uint8Array(state.magicErasedMask) : new Uint8Array(cData.pointCount);
    const newlyErased = state.magicSelectedIndices.filter((idx) => idx >= 0 && idx < mask.length && mask[idx] === 0 && Boolean((mask[idx] = 1)));
    if (newlyErased.length === 0) return;
    const patch = state.magicInfillEnabled && (state.magicSelectionMeta?.resolvedMode === "object" || state.magicSelectionMeta?.resolvedMode === "paint") ? synthesizeGroundInfill(newlyErased, cData, sIdx, mask) : null;
    const infillPatch = patch?.positions.length ? patch : null;
    set((s) => ({
      magicErasedMask: mask, magicErasedCount: s.magicErasedCount + newlyErased.length,
      magicInfillPatches: infillPatch ? [...s.magicInfillPatches, infillPatch] : s.magicInfillPatches,
      magicUndoStack: [...s.magicUndoStack.slice(-29), { erasedIndices: newlyErased, infillPatch }], magicRedoStack: [],
      magicSelectedIndices: [], magicSelectionMeta: null, magicLastSeeds: [], magicRevision: s.magicRevision + 1,
    }));
    void import("@/stores/labelStore").then((m) => m.useLabelStore.getState().recordMagicEraseAction(newlyErased.length));
  },
  undoMagicErase: () => {
    const s = get();
    if (s.magicUndoStack.length === 0 || !s.magicErasedMask) return;
    const top = s.magicUndoStack[s.magicUndoStack.length - 1], mask = new Uint8Array(s.magicErasedMask);
    let restored = 0;
    for (const idx of top.erasedIndices) if (mask[idx] === 1) { mask[idx] = 0; restored++; }
    set({ magicErasedMask: mask, magicErasedCount: Math.max(0, s.magicErasedCount - restored), magicInfillPatches: top.infillPatch ? s.magicInfillPatches.filter((p) => p.id !== top.infillPatch!.id) : s.magicInfillPatches, magicUndoStack: s.magicUndoStack.slice(0, -1), magicRedoStack: [...s.magicRedoStack.slice(-29), top], magicRevision: s.magicRevision + 1 });
  },
  redoMagicErase: () => {
    const s = get(), { cData } = getMagicTarget(s);
    if (s.magicRedoStack.length === 0 || !cData) return;
    const top = s.magicRedoStack[s.magicRedoStack.length - 1];
    const mask = s.magicErasedMask?.length === cData.pointCount ? new Uint8Array(s.magicErasedMask) : new Uint8Array(cData.pointCount);
    let added = 0;
    for (const idx of top.erasedIndices) if (idx >= 0 && idx < mask.length && mask[idx] === 0) { mask[idx] = 1; added++; }
    set({ magicErasedMask: mask, magicErasedCount: s.magicErasedCount + added, magicInfillPatches: top.infillPatch ? [...s.magicInfillPatches, top.infillPatch] : s.magicInfillPatches, magicUndoStack: [...s.magicUndoStack.slice(-29), top], magicRedoStack: s.magicRedoStack.slice(0, -1), magicRevision: s.magicRevision + 1 });
  },
  restoreAllMagicErased: () => set((s) => ({ ...MAGIC_RESET_STATE, magicRevision: s.magicRevision + 1 })),
  commitMagicToBackend: async () => {
    const s = get();
    if (!s.activePointCloud || !s.magicErasedMask || s.magicErasedCount === 0 || s.magicSaving) return false;
    set({ magicSaving: true });
    try {
      const eraseIndices: number[] = [], infillPos: number[][] = [], infillRgb: number[][] = [], infillInt: number[] = [], infillLbl: number[] = [];
      for (let i = 0; i < s.magicErasedMask.length; i++) if (s.magicErasedMask[i] === 1) eraseIndices.push(i);
      for (const p of s.magicInfillPatches) {
        for (let i = 0; i < Math.floor(p.positions.length / 3); i++) {
          const o = i * 3;
          infillPos.push([p.positions[o], p.positions[o + 1], p.positions[o + 2]]);
          infillRgb.push([p.rgb[o], p.rgb[o + 1], p.rgb[o + 2]]);
          infillInt.push(p.intensity[i]); infillLbl.push(p.classification[i]);
        }
      }
      const updatedPc = await api.applyMagicEdits(s.activePointCloud.id, { erase_indices: eraseIndices, infill_positions: infillPos, infill_rgb: infillRgb, infill_intensity: infillInt, infill_labels: infillLbl });
      set((cur) => ({ activePointCloud: updatedPc, pointClouds: cur.pointClouds.map((p) => (p.id === updatedPc.id ? updatedPc : p)), ...MAGIC_RESET_STATE }));
      await get().selectPointCloud(updatedPc.id);
      return true;
    } catch (err) { console.error("Failed saving magic clean cloud", err); set({ magicSaving: false }); return false; }
  },

  openProfileSlice: (slice) => set({ profileSlice: { open: true, mode: slice.mode || "longitudinal", widthM: slice.widthM || 1.6, start: slice.start, end: slice.end, label: slice.label, geomId: slice.geomId, ...({ stationFraction: (slice as { stationFraction?: number }).stationFraction ?? 0.5 } as Record<string, unknown>) } as ViewerState["profileSlice"] }),
  closeProfileSlice: () => set({ profileSlice: null }),
  setProfileSliceMode: (mode) => set((s) => (s.profileSlice ? { profileSlice: { ...s.profileSlice, mode } } : {})),
  setProfileSliceWidth: (widthM) => set((s) => (s.profileSlice ? { profileSlice: { ...s.profileSlice, widthM } } : {})),
  addMeasurePoint: (pt) => set((s) => ({ measurePoints: s.measurePoints.length >= 2 ? [pt] : [...s.measurePoints, pt] })),
  clearMeasurePoints: () => set({ measurePoints: [] }),
  setCursorWorldPos: (cursorWorldPos) => set({ cursorWorldPos }),
  setFps: (fps) => set({ fps }),
  setLabelOverlayEnabled: (labelOverlayEnabled) => set({ labelOverlayEnabled }),
  toggleLabelOverlay: () => set((s) => ({ labelOverlayEnabled: !s.labelOverlayEnabled })),
  setLabelOverlayOpacity: (v) => set({ labelOverlayOpacity: Math.max(0, Math.min(1, v)) }),
  setActiveStrokeStats: (activeStrokeStats) => set({ activeStrokeStats }),
  setInferenceState: (patch) => set((s) => ({ inference: { ...s.inference, ...patch } })),
}));
