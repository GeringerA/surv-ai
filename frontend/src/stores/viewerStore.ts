import { create } from "zustand";
import {
  api,
  ParsedPointCloud,
  ParsedSurfaceMesh,
  PointCloudDTO,
  ProjectDTO,
} from "@/lib/api";
import { CLASS_DEFINITIONS } from "@/lib/classes";
import { SpatialIndex, Vec3 } from "@/lib/spatial";
import { normalizeSurveyUnit, SurveyUnit } from "@/lib/units";

export type ColorMode =
  | "rgb"
  | "elevation"
  | "intensity"
  | "classification"
  | "confidence"
  | "consensus";

export type ActiveTool =
  | "orbit"
  | "cad_edit"
  | "measure"
  | "paint"
  | "lasso"
  | "limit_box"
  | "obb"
  | "polyline"
  | "polygon";

export type CloudDisplayMode = "full" | "dimmed" | "hidden";
export type CameraPreset = "iso" | "top" | "front" | "side";
export type CameraProjection = "perspective" | "orthographic";
export type CoordMode = "project" | "local";

export interface LimitBoxState {
  enabled: boolean;
  min: Vec3;
  max: Vec3;
  pointCount: number;
}

export interface ProfileSliceState {
  open: boolean;
  mode: "longitudinal" | "cross";
  widthM: number;
  start: Vec3;
  end: Vec3;
  label: string;
  geomId?: string;
}

export interface HoveredPointInfo {
  pos: Vec3;
  classId: number;
  intensity: number;
  confidence: number;
}

interface InferenceState {
  running: boolean;
  jobId: string | null;
  progress: number;
  stage: string;
  scanX: number | null;
  logs: string[];
}

interface ViewerState {
  projects: ProjectDTO[];
  activeProjectId: string | null;
  pointClouds: PointCloudDTO[];
  activePointCloud: PointCloudDTO | null;

  cloudData: ParsedPointCloud | null;
  spatialIndex: SpatialIndex | null;
  labelRevision: number;
  loadingCloud: boolean;

  colorMode: ColorMode;
  cloudDisplayMode: CloudDisplayMode;
  showAiGhost: boolean;
  pointSize: number;
  clipZRange: [number, number];
  visibleClasses: Record<number, boolean>;
  activeTool: ActiveTool;
  cameraPreset: { preset: CameraPreset; seq: number };
  cameraFocusTarget: { center: Vec3; radius: number; seq: number } | null;

  showFeatureLabels: boolean;
  hoveredGeometryId: string | null;
  hoveredPointInfo: HoveredPointInfo | null;
  cadCategoryFilter: number | "all";
  isolateSelectedCad: boolean;
  profileSlice: ProfileSliceState | null;
  limitBox: LimitBoxState | null;
  surfaceMesh: ParsedSurfaceMesh | null;
  meshVisible: boolean;
  meshWireframe: boolean;
  meshLoading: boolean;
  meshError: string | null;
  meshMode: "tin_25d" | "open3d_3d";

  measurePoints: Vec3[];
  cursorWorldPos: Vec3 | null;
  fps: number;
  displayUnit: SurveyUnit;
  cameraProjection: CameraProjection;
  orthoMode: boolean;
  osnapEnabled: boolean;
  coordMode: CoordMode;
  surveyPlanMode: boolean;
  flattenToGround: boolean;
  prev3dView: { projection: CameraProjection; cloudMode: CloudDisplayMode } | null;

  inference: InferenceState;

  // Actions
  loadInitialWorkspace: (preferredPcId?: string) => Promise<void>;
  selectPointCloud: (pcId: string, annotatorId?: string) => Promise<void>;
  reloadPointCloudBinary: (annotatorId?: string) => Promise<void>;
  bumpLabelRevision: () => void;

  setColorMode: (mode: ColorMode) => void;
  setDisplayUnit: (unit: SurveyUnit) => void;
  setCameraProjection: (proj: CameraProjection) => void;
  toggleCameraProjection: () => void;
  toggleSurveyPlanMode: () => void;
  setFlattenToGround: (v: boolean) => void;
  toggleFlattenToGround: () => void;
  setOrthoMode: (v: boolean) => void;
  toggleOrthoMode: () => void;
  setOsnapEnabled: (v: boolean) => void;
  toggleOsnapEnabled: () => void;
  toggleCoordMode: () => void;
  setCloudDisplayMode: (mode: CloudDisplayMode) => void;
  setShowAiGhost: (show: boolean) => void;
  setPointSize: (size: number) => void;
  setClipZRange: (range: [number, number]) => void;
  toggleClassVisibility: (classId: number) => void;
  setActiveTool: (tool: ActiveTool) => void;
  triggerCameraPreset: (preset: CameraPreset) => void;
  focusOnBounds: (center: Vec3, radius?: number) => void;
  setShowFeatureLabels: (show: boolean) => void;
  setHoveredGeometryId: (id: string | null) => void;
  setHoveredPointInfo: (info: HoveredPointInfo | null) => void;
  setCadCategoryFilter: (cat: number | "all") => void;
  setIsolateSelectedCad: (v: boolean) => void;
  setLimitBox: (box: LimitBoxState | null) => void;
  updateLimitBoxZ: (minZ: number, maxZ: number) => void;
  clearLimitBox: () => void;
  inspectLimitBox3D: () => void;
  generateSurfaceMesh: (opts?: {
    mode?: "tin_25d" | "open3d_3d";
    useLimitBox?: boolean;
    resolutionM?: number;
  }) => Promise<void>;
  toggleMeshVisible: () => Promise<void>;
  toggleMeshWireframe: () => void;
  clearSurfaceMesh: () => void;
  openProfileSlice: (slice: Omit<ProfileSliceState, "open" | "widthM" | "mode"> & { mode?: "longitudinal" | "cross"; widthM?: number }) => void;
  closeProfileSlice: () => void;
  setProfileSliceMode: (mode: "longitudinal" | "cross") => void;
  setProfileSliceWidth: (widthM: number) => void;
  addMeasurePoint: (pt: Vec3) => void;
  clearMeasurePoints: () => void;
  setCursorWorldPos: (pos: Vec3 | null) => void;
  setFps: (fps: number) => void;
  setInferenceState: (patch: Partial<InferenceState>) => void;
}

const defaultVisibility: Record<number, boolean> = Object.fromEntries(
  CLASS_DEFINITIONS.map((c) => [c.id, true])
);

export const useViewerStore = create<ViewerState>((set, get) => ({
  projects: [],
  activeProjectId: null,
  pointClouds: [],
  activePointCloud: null,
  cloudData: null,
  spatialIndex: null,
  labelRevision: 0,
  loadingCloud: false,

  colorMode: "rgb",
  cloudDisplayMode: "full",
  showAiGhost: true,
  pointSize: 3.2,
  clipZRange: [-50, 100],
  visibleClasses: defaultVisibility,
  activeTool: "orbit",
  cameraPreset: { preset: "iso", seq: 0 },
  cameraFocusTarget: null,

  showFeatureLabels: false,
  hoveredGeometryId: null,
  hoveredPointInfo: null,
  cadCategoryFilter: "all",
  isolateSelectedCad: false,
  profileSlice: null,
  limitBox: null,
  surfaceMesh: null,
  meshVisible: false,
  meshWireframe: false,
  meshLoading: false,
  meshError: null,
  meshMode: "tin_25d",

  measurePoints: [],
  cursorWorldPos: null,
  fps: 60,
  displayUnit: "m",
  cameraProjection: "perspective",
  orthoMode: false,
  osnapEnabled: true,
  coordMode: "project",
  surveyPlanMode: false,
  flattenToGround: false,
  prev3dView: null,

  inference: {
    running: false,
    jobId: null,
    progress: 0,
    stage: "Idle",
    scanX: null,
    logs: [],
  },

  loadInitialWorkspace: async (preferredPcId?: string) => {
    if (typeof window !== "undefined") {
      const saved = window.localStorage.getItem("survai_unit");
      if (saved === "m" || saved === "us_ft" || saved === "intl_ft") {
        set({ displayUnit: saved });
      }
    }
    const projects = await api.listProjects();
    if (projects.length === 0) return;
    const activeProjectId = projects[0].id;
    const pointClouds = await api.listPointClouds(activeProjectId);
    set({ projects, activeProjectId, pointClouds });
    const targetPc =
      (preferredPcId && pointClouds.find((p) => p.id === preferredPcId)) ||
      pointClouds[0];
    if (targetPc) {
      await get().selectPointCloud(targetPc.id, "lead-surveyor");
    }
  },

  selectPointCloud: async (pcId: string, annotatorId = "lead-surveyor") => {
    set({ loadingCloud: true });
    try {
      const pc = get().pointClouds.find((p) => p.id === pcId) || null;
      const parsed = await api.fetchBinaryPointCloud(pcId, annotatorId, true);
      const spatialIndex = new SpatialIndex(parsed.positions, 1.25);
      const hasSavedUnit =
        typeof window !== "undefined" && Boolean(window.localStorage.getItem("survai_unit"));
      const nextUnit =
        !hasSavedUnit && pc?.source_unit
          ? normalizeSurveyUnit(pc.source_unit)
          : get().displayUnit;
      const bMin = spatialIndex.boundsMin;
      const bMax = spatialIndex.boundsMax;
      const center: Vec3 = [
        (bMin[0] + bMax[0]) * 0.5,
        (bMin[1] + bMax[1]) * 0.5,
        (bMin[2] + bMax[2]) * 0.5,
      ];
      const focusRad = Math.max(12, spatialIndex.diagonal * 0.38);
      set({
        activePointCloud: pc,
        cloudData: parsed,
        spatialIndex,
        colorMode: "rgb",
        displayUnit: nextUnit,
        clipZRange: [Math.floor(parsed.minZ - 1), Math.ceil(parsed.maxZ + 1)],
        limitBox: null,
        flattenToGround: false,
        surfaceMesh: null,
        meshVisible: false,
        meshError: null,
        labelRevision: get().labelRevision + 1,
        measurePoints: [],
        loadingCloud: false,
      });
      get().focusOnBounds(center, focusRad);
    } catch (err) {
      console.error("Failed loading point cloud", err);
      set({ loadingCloud: false });
    }
  },

  reloadPointCloudBinary: async (annotatorId = "lead-surveyor") => {
    const pc = get().activePointCloud;
    if (!pc) return;
    const parsed = await api.fetchBinaryPointCloud(pc.id, annotatorId, true);
    const existingIdx = get().spatialIndex;
    set({
      cloudData: parsed,
      spatialIndex: existingIdx || new SpatialIndex(parsed.positions, 1.25),
      labelRevision: get().labelRevision + 1,
    });
  },

  bumpLabelRevision: () => set({ labelRevision: get().labelRevision + 1 }),
  setColorMode: (colorMode) => set({ colorMode }),
  setDisplayUnit: (displayUnit) => {
    if (typeof window !== "undefined") {
      window.localStorage.setItem("survai_unit", displayUnit);
    }
    set({ displayUnit });
  },
  setCameraProjection: (cameraProjection) => set({ cameraProjection }),
  toggleCameraProjection: () =>
    set((s) => ({
      cameraProjection: s.cameraProjection === "perspective" ? "orthographic" : "perspective",
      surveyPlanMode: false,
    })),
  toggleSurveyPlanMode: () =>
    set((s) => {
      if (!s.surveyPlanMode) {
        return {
          surveyPlanMode: true,
          flattenToGround: false,
          prev3dView: s.prev3dView || {
            projection: s.cameraProjection,
            cloudMode: s.cloudDisplayMode,
          },
          cameraProjection: "orthographic",
          cloudDisplayMode: "hidden",
          cameraPreset: { preset: "top", seq: s.cameraPreset.seq + 1 },
        };
      }
      const prev = s.prev3dView;
      return {
        surveyPlanMode: false,
        prev3dView: null,
        cameraProjection: prev?.projection || "perspective",
        cloudDisplayMode: prev?.cloudMode || "full",
        cameraPreset: { preset: "iso", seq: s.cameraPreset.seq + 1 },
      };
    }),
  setFlattenToGround: (flattenToGround) => set({ flattenToGround }),
  toggleFlattenToGround: () =>
    set((s) => {
      if (!s.flattenToGround) {
        return {
          flattenToGround: true,
          surveyPlanMode: false,
          prev3dView: s.prev3dView || {
            projection: s.cameraProjection,
            cloudMode: s.cloudDisplayMode,
          },
          cameraProjection: "orthographic",
          cloudDisplayMode: s.cloudDisplayMode === "hidden" ? "full" : s.cloudDisplayMode,
          cameraPreset: { preset: "top", seq: s.cameraPreset.seq + 1 },
        };
      }
      const prev = s.prev3dView;
      return {
        flattenToGround: false,
        prev3dView: null,
        cameraProjection: prev?.projection || "perspective",
        cloudDisplayMode: prev?.cloudMode || s.cloudDisplayMode,
      };
    }),
  setOrthoMode: (orthoMode) => set({ orthoMode }),
  toggleOrthoMode: () => set((s) => ({ orthoMode: !s.orthoMode })),
  setOsnapEnabled: (osnapEnabled) => set({ osnapEnabled }),
  toggleOsnapEnabled: () => set((s) => ({ osnapEnabled: !s.osnapEnabled })),
  toggleCoordMode: () =>
    set((s) => ({ coordMode: s.coordMode === "project" ? "local" : "project" })),
  setCloudDisplayMode: (cloudDisplayMode) => set({ cloudDisplayMode }),
  setShowAiGhost: (showAiGhost) => set({ showAiGhost }),
  setPointSize: (pointSize) => set({ pointSize }),
  setClipZRange: (clipZRange) => set({ clipZRange }),
  toggleClassVisibility: (classId) =>
    set((s) => ({
      visibleClasses: {
        ...s.visibleClasses,
        [classId]: !s.visibleClasses[classId],
      },
    })),
  setActiveTool: (activeTool) => set({ activeTool }),
  triggerCameraPreset: (preset) =>
    set((s) => ({
      cameraPreset: { preset, seq: s.cameraPreset.seq + 1 },
      surveyPlanMode: preset === "top" ? s.surveyPlanMode : false,
    })),
  focusOnBounds: (center, radius = 6) =>
    set((s) => ({
      cameraFocusTarget: {
        center,
        radius,
        seq: (s.cameraFocusTarget?.seq || 0) + 1,
      },
    })),
  setShowFeatureLabels: (showFeatureLabels) => set({ showFeatureLabels }),
  setHoveredGeometryId: (hoveredGeometryId) => set({ hoveredGeometryId }),
  setHoveredPointInfo: (hoveredPointInfo) => set({ hoveredPointInfo }),
  setCadCategoryFilter: (cadCategoryFilter) => set({ cadCategoryFilter }),
  setIsolateSelectedCad: (isolateSelectedCad) => set({ isolateSelectedCad }),
  setLimitBox: (limitBox) => set({ limitBox }),
  updateLimitBoxZ: (minZ, maxZ) =>
    set((s) => {
      if (!s.limitBox) return {};
      const lo = Math.min(minZ, maxZ - 0.1);
      const hi = Math.max(maxZ, lo + 0.1);
      const nextMin: Vec3 = [s.limitBox.min[0], s.limitBox.min[1], lo];
      const nextMax: Vec3 = [s.limitBox.max[0], s.limitBox.max[1], hi];
      let pointCount = s.limitBox.pointCount;
      if (s.cloudData) {
        const pos = s.cloudData.positions;
        let cnt = 0;
        for (let i = 0; i < pos.length; i += 3) {
          const px = pos[i];
          const py = pos[i + 1];
          const pz = pos[i + 2];
          if (
            px >= nextMin[0] &&
            px <= nextMax[0] &&
            py >= nextMin[1] &&
            py <= nextMax[1] &&
            pz >= lo &&
            pz <= hi
          ) {
            cnt += 1;
          }
        }
        pointCount = cnt;
      }
      return { limitBox: { ...s.limitBox, min: nextMin, max: nextMax, pointCount } };
    }),
  clearLimitBox: () => set({ limitBox: null }),
  inspectLimitBox3D: () => {
    const lb = get().limitBox;
    if (!lb?.enabled) return;
    const cx = (lb.min[0] + lb.max[0]) * 0.5;
    const cy = (lb.min[1] + lb.max[1]) * 0.5;
    const cz = (lb.min[2] + lb.max[2]) * 0.5;
    const diag = Math.hypot(
      lb.max[0] - lb.min[0],
      lb.max[1] - lb.min[1],
      lb.max[2] - lb.min[2]
    );
    set({
      surveyPlanMode: false,
      prev3dView: null,
      cameraProjection: "perspective",
      cloudDisplayMode: "full",
      activeTool: "orbit",
    });
    get().focusOnBounds([cx, cy, cz], Math.max(4, diag * 0.85));
  },
  generateSurfaceMesh: async (opts) => {
    const state = get();
    const pc = state.activePointCloud;
    if (!pc || state.meshLoading) return;
    const mode = opts?.mode || "tin_25d";
    const useLb = Boolean(opts?.useLimitBox && state.limitBox?.enabled);
    set({ meshLoading: true, meshError: null, meshMode: mode });
    try {
      const mesh = await api.buildPointCloudMesh(pc.id, {
        mode,
        resolution_m: opts?.resolutionM ?? 0.25,
        surface_only: mode === "tin_25d",
        exclude_vegetation: true,
        poisson_depth: useLb ? 9 : 8,
        max_triangles: 250_000,
        annotator_id: "ai",
        bounds_min: useLb && state.limitBox ? state.limitBox.min : undefined,
        bounds_max: useLb && state.limitBox ? state.limitBox.max : undefined,
      });
      const cur = get();
      let nextCloudMode = cur.cloudDisplayMode;
      if (mode === "open3d_3d" && useLb) {
        nextCloudMode = "hidden";
      } else if (cur.cloudDisplayMode === "full") {
        nextCloudMode = "dimmed";
      }
      set({
        surfaceMesh: mesh,
        meshVisible: true,
        meshLoading: false,
        meshError: null,
        cloudDisplayMode: nextCloudMode,
      });
    } catch (err) {
      set({
        meshLoading: false,
        meshError: err instanceof Error ? err.message : String(err),
      });
    }
  },
  toggleMeshVisible: async () => {
    const state = get();
    if (state.meshLoading) return;
    if (state.surfaceMesh) {
      set((s) => ({ meshVisible: !s.meshVisible }));
      return;
    }
    await get().generateSurfaceMesh({ mode: "tin_25d" });
  },
  toggleMeshWireframe: () => set((s) => ({ meshWireframe: !s.meshWireframe })),
  clearSurfaceMesh: () =>
    set((s) => ({
      surfaceMesh: null,
      meshVisible: false,
      meshWireframe: false,
      meshError: null,
      cloudDisplayMode: s.cloudDisplayMode === "dimmed" ? "full" : s.cloudDisplayMode,
    })),
  openProfileSlice: (slice) =>
    set({
      profileSlice: {
        open: true,
        mode: slice.mode || "longitudinal",
        widthM: slice.widthM || 1.6,
        start: slice.start,
        end: slice.end,
        label: slice.label,
        geomId: slice.geomId,
      },
    }),
  closeProfileSlice: () => set({ profileSlice: null }),
  setProfileSliceMode: (mode) =>
    set((s) => (s.profileSlice ? { profileSlice: { ...s.profileSlice, mode } } : {})),
  setProfileSliceWidth: (widthM) =>
    set((s) => (s.profileSlice ? { profileSlice: { ...s.profileSlice, widthM } } : {})),
  addMeasurePoint: (pt) =>
    set((s) => ({
      measurePoints: s.measurePoints.length >= 2 ? [pt] : [...s.measurePoints, pt],
    })),
  clearMeasurePoints: () => set({ measurePoints: [] }),
  setCursorWorldPos: (cursorWorldPos) => set({ cursorWorldPos }),
  setFps: (fps) => set({ fps }),
  setInferenceState: (patch) =>
    set((s) => ({ inference: { ...s.inference, ...patch } })),
}));
