import { create } from "zustand";
import { DemoTileId, loadDemoBundle, LoadedDemoBundle } from "@/lib/demoLoader";
import { SpatialIndex } from "@/lib/spatial";
import { CLASS_DEFINITIONS } from "@/lib/classes";
import { useViewerStore } from "@/stores/viewerStore";
import { useLabelStore } from "@/stores/labelStore";

interface DemoCadState {
  demoMode: boolean;
  demoTileId: DemoTileId;
  coordinateFrame: string;
  provenanceBanner: string;
  cadXrayMode: boolean;
  cadLineScale: number;
  stationFraction: number;
  gen8Extracting: boolean;
  cornerSnapping: boolean;
  statusToast: string | null;

  setCadXrayMode: (xray: boolean) => void;
  setCadLineScale: (scale: number) => void;
  setStationFraction: (fraction: number) => void;
  setStatusToast: (msg: string | null) => void;
  setGen8Extracting: (busy: boolean) => void;
  setCornerSnapping: (busy: boolean) => void;
  activateDemoBundle: (bundle: LoadedDemoBundle) => void;
  switchDemoTile: (tileId: DemoTileId) => Promise<void>;
}

export const useDemoCadStore = create<DemoCadState>((set) => ({
  demoMode: false,
  demoTileId: "x_nw_02",
  coordinateFrame: "Local SLAM",
  provenanceBanner: "AI Proposed — Uncertified (requires surveyor verification)",
  cadXrayMode: true,
  cadLineScale: 1.25,
  stationFraction: 0.5,
  gen8Extracting: false,
  cornerSnapping: false,
  statusToast: null,

  setCadXrayMode: (cadXrayMode) => set({ cadXrayMode }),
  setCadLineScale: (cadLineScale) => set({ cadLineScale: Math.max(0.6, Math.min(2.4, cadLineScale)) }),
  setStationFraction: (stationFraction) => set({ stationFraction: Math.max(0, Math.min(1, stationFraction)) }),
  setStatusToast: (statusToast) => set({ statusToast }),
  setGen8Extracting: (gen8Extracting) => set({ gen8Extracting }),
  setCornerSnapping: (cornerSnapping) => set({ cornerSnapping }),

  activateDemoBundle: (bundle) => {
    const spatialIndex = new SpatialIndex(bundle.cloud.positions, 1.0, 250_000);
    const prevColorMode = useViewerStore.getState().colorMode;
    useViewerStore.setState({
      activeProjectId: "demo-gx1-project",
      pointClouds: [bundle.pointCloud],
      activePointCloud: bundle.pointCloud,
      cloudData: bundle.cloud,
      spatialIndex,
      loadingCloud: false,
      colorMode: prevColorMode,
      crispPointMode: false,
      hyperZoomSplat: true,
      labelOverlayEnabled: false,
      pointSize: 3.1,
      clipZRange: [Math.floor(bundle.cloud.minZ - 1), Math.ceil(bundle.cloud.maxZ + 1)],
    });
    const geoms = bundle.geometries;
    const hitlSummary = {
      total: geoms.length,
      unreviewed: geoms.filter((g) => (g.review_status || "unreviewed") === "unreviewed").length,
      approved: geoms.filter((g) => g.review_status === "approved").length,
      corrected: geoms.filter((g) => g.review_status === "corrected").length,
      manual: geoms.filter((g) => g.source === "manual").length,
      total_edits: geoms.reduce((acc, g) => acc + (g.edit_count || 0), 0),
      mean_shift_m: 0,
    };
    useLabelStore.setState({
      classes: CLASS_DEFINITIONS,
      geometries: geoms,
      selectedGeometryId: geoms[0]?.id ?? null,
      selectedVertexIndex: null,
      annotators: [{ id: "lead-surveyor", name: "Lead Surveyor", role: "surveyor", color: "#f59e0b", created_at: "2026-12-08T19:00:00Z" }],
      activeAnnotatorId: "lead-surveyor",
      consensus: null,
      hitlSummary,
    });
    set({
      demoMode: true,
      demoTileId: bundle.tileId,
      coordinateFrame: bundle.coordinateFrame,
      provenanceBanner: bundle.provenanceBanner,
      stationFraction: 0.5,
    });
    useViewerStore.getState().focusOnBounds([0, 0, 0.5], 11.5);
  },

  switchDemoTile: async (tileId) => {
    useViewerStore.setState({ loadingCloud: true });
    try {
      const bundle = await loadDemoBundle(tileId);
      useDemoCadStore.getState().activateDemoBundle(bundle);
    } catch (err) {
      console.error("Failed loading demo tile", err);
      useViewerStore.setState({ loadingCloud: false });
    }
  },
}));
