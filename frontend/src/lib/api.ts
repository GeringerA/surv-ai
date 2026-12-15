import type { SurveyUnit } from "@/lib/units";

export const API_BASE = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";
export const WS_BASE = process.env.NEXT_PUBLIC_WS_URL || "ws://localhost:8000";
const API_KEY = process.env.NEXT_PUBLIC_API_KEY || "";
export const shouldUseStaticDemoOnly = () =>
  typeof window !== "undefined" &&
  API_BASE.includes("localhost") &&
  !["localhost", "127.0.0.1"].includes(window.location.hostname);

type Vec3 = [number, number, number];
export type InterpMethod = "superres" | "mls" | "barycentric" | "idw";

export interface HealthInfo { status: string; app_version?: string; git_commit?: string; pytorch_version: string; cuda_available: boolean; gpu_name: string | null; device: string; onnxruntime_version?: string; onnx_providers?: string[]; }
export interface WandbStatusDTO { installed: boolean; version: string | null; has_api_key: boolean; api_key_masked: string; project: string; entity: string; mode: "online" | "offline" | "disabled" | string; wandb_dir: string; }
export interface SystemInfoDTO {
  app_name: string; app_version: string; server_started_at: string;
  git: { commit: string; branch: string; dirty: boolean; uncommitted_count: number; last_commit_date: string | null; last_commit_message: string | null };
  hardware: { device: string; cuda_available: boolean; gpu_name: string | null; gpu_vram_gb: number | null; cpu_count: number; platform: string; python_version: string };
  packages: Record<string, string | null>; onnx_providers: string[];
  workspace: { projects: number; point_clouds: number; datasets: number; trained_models: number; hf_models: number; inference_jobs: number; annotations: number };
  wandb: WandbStatusDTO; capabilities: Record<string, boolean>;
}
export interface ProjectDTO { id: string; name: string; description: string; crs: string; created_at: string; }
export interface PointCloudDTO { id: string; project_id: string; name: string; filename: string; point_count: number; raw_point_count?: number | null; bounds_min: Vec3; bounds_max: Vec3; offset: Vec3; has_rgb: boolean; has_intensity: boolean; has_labels: boolean; source_unit?: SurveyUnit; status: string; created_at: string; }
export interface LocalLasInspectDTO { filename: string; file_size_mb: number; raw_point_count: number; detected_unit: SurveyUnit; bounds_min_m: Vec3; bounds_max_m: Vec3; extent_m: Vec3; has_rgb: boolean; point_format_id: number; version: string; }
export interface FitSegmentErrorDTO { seg_index: number; length_m: number; rmse_3d_m: number; max_err_m: number; point_count: number; }
export interface FitMetricsDTO { fit_model: string; rmse_3d_m: number; rmse_xy_m: number; rmse_z_m: number; mean_err_m: number; p95_err_m: number; max_err_m: number; inlier_ratio: number; inlier_tol_m: number; support_points: number; quality_grade: "tight" | "acceptable" | "loose" | "unverified"; r_squared?: number; radius_mean_m?: number; area_m2?: number; perimeter_m?: number; segment_errors?: FitSegmentErrorDTO[]; }
export interface ClassDefDTO { id: number; name: string; shortcut: string; hex_color: string; cad_layer: string; is_custom: boolean; }
export interface AnnotatorDTO { id: string; name: string; role: string; color: string; created_at: string; }
export type RawGeomShape = { center?: Vec3; size?: Vec3; yaw?: number; vertices?: Vec3[]; feature_type?: string };
export interface GeometricAnnotationDTO {
  id: string; point_cloud_id: string; annotator_id: string; annotation_type: "obb" | "polyline" | "polygon"; class_id: number; instance_id: number; label: string;
  geometry: RawGeomShape; attributes: Record<string, unknown> & { fit?: FitMetricsDTO; hitl?: { mean_vertex_shift_m?: number; max_vertex_shift_m?: number; center_shift_m?: number } };
  confidence: number; source: "manual" | "ai"; review_status: "unreviewed" | "approved" | "corrected"; original_geometry?: RawGeomShape | null; edit_count: number; created_at: string;
}
export interface HitlSummaryDTO { total: number; unreviewed: number; approved: number; corrected: number; manual: number; total_edits: number; mean_shift_m: number; }
export interface ConsensusMetricsDTO { annotator_count: number; annotator_a?: { id: string; name: string }; annotator_b?: { id: string; name: string }; compared_points: number; agreement_rate: number; cohens_kappa: number; disagreement_count: number; per_class_iou: Record<string, number>; }
export interface DatasetDTO { id: string; name: string; description: string; point_cloud_ids: string[]; train_ratio: number; val_ratio: number; test_ratio: number; class_distribution: Record<string, number>; total_points: number; source_type: string; created_at: string; }
export interface PublicDatasetCatalogItem { id: string; name: string; description: string; sensor: string; point_count_label: string; license: string; classes: string[]; class_mapping: Record<string, number>; source_url: string; }
export interface AugmentationConfigDTO { enabled: boolean; rotate_z: boolean; rot_deg: number; scale_range: number; flip_xy: boolean; jitter_sigma: number; point_dropout: number; color_jitter: number; intensity_jitter: number; z_shift_sigma: number; }
export interface PointCloudLabelSummaryDTO { point_cloud_id: string; layers: { annotator_id: string; num_labeled: number; class_counts: Record<string, number> }[]; }
export interface ClusterSummaryDTO { id: number; point_count: number; centroid: Vec3; bounds_min: Vec3; bounds_max: Vec3; size_xyz: Vec3; dominant_class: string; color_hex: string; }
export interface ParsedClusterResult { algorithm: "dbscan" | "kmeans" | string; sensitivity: number; eps_m: number | null; k_clusters: number | null; cluster_count: number; candidate_points: number; clustered_points: number; noise_points: number; duration_sec: number; clusters: ClusterSummaryDTO[]; pointClusters: Uint16Array; }
export interface ParsedDetailCloudResult { cloud: ParsedPointCloud; rawCount: number; returnedCount: number; fullDensity: boolean; durationSec: number; }
export interface ParsedInterpCloudResult { cloud: ParsedPointCloud; method: InterpMethod | string; engine: string; originalCount: number; synthesizedCount: number; totalCount: number; factor: number; spacingBeforeMm: number; spacingAfterMm: number; durationSec: number; }
export interface EpochRecord { epoch: number; train_loss: number; val_loss: number; val_acc: number; val_miou: number; lr: number; duration_sec: number; per_class_iou: Record<string, number>; }
export interface BenchmarkResult { pytorch_ms: number; onnx_ms: number; speedup: number; onnx_provider: string; pytorch_device: string; num_points: number; onnx_size_mb: number; }
export interface TrainedModelDTO {
  id: string; name: string; architecture: "pointnet2" | "voxel_unet" | string; dataset_id: string | null; checkpoint_path: string | null; onnx_path: string | null;
  config: Record<string, unknown>;
  metrics: { miou?: number; overall_acc?: number; per_class_iou?: Record<string, number>; param_count?: number; device?: string; onnx_size_mb?: number; benchmark?: BenchmarkResult; epoch_history?: EpochRecord[]; transfer_from?: string | null; wandb_enabled?: boolean; wandb_url?: string | null; wandb_run_id?: string | null; wandb_project?: string | null; wandb_mode?: string | null; wandb_run_dir?: string | null };
  status: "queued" | "training" | "completed" | "failed" | "stopped"; is_active: boolean; current_epoch: number; total_epochs: number; logs: string[]; created_at: string; completed_at: string | null;
}
export interface HFCatalogItem { repo_id: string; model_name: string; label: string; dataset: string; miou: number; oa: number; notes: string; }
export interface InferenceJobDTO { id: string; point_cloud_id: string; model_id: string; status: string; progress: number; stage: string; logs: string[]; extracted_feature_count: number; metrics: Record<string, unknown>; created_at: string; completed_at: string | null; }
export interface ParsedPointCloud { pointCount: number; hasConsensus: boolean; minZ: number; maxZ: number; positions: Float32Array; rgb: Uint8Array; intensity: Float32Array; classification: Uint8Array; confidence: Float32Array; disagreement: Uint8Array; }
export interface ParsedSurfaceMesh { vertexCount: number; triangleCount: number; mode: "tin_25d" | "open3d_3d"; positions: Float32Array; normals: Float32Array; colors: Uint8Array; indices: Uint32Array; durationSec: number; }

export function parseBinaryPointCloud(buffer: ArrayBuffer): ParsedPointCloud {
  const v = new DataView(buffer);
  if (v.getUint32(0, true) !== 0x53555256) throw new Error("Invalid SURV binary header");
  const n = v.getUint32(8, true), flags = v.getUint32(12, true), minZ = v.getFloat32(16, true), maxZ = v.getFloat32(20, true);
  let o = 24;
  const take = <T>(Ctor: { new (b: ArrayBuffer): T }, bytes: number) => new Ctor(buffer.slice(o, (o += bytes)));
  return { pointCount: n, hasConsensus: (flags & 1) === 1, minZ, maxZ, positions: take(Float32Array, n * 12), rgb: take(Uint8Array, n * 3), intensity: take(Float32Array, n * 4), classification: take(Uint8Array, n), confidence: take(Float32Array, n * 4), disagreement: take(Uint8Array, n) };
}

export function parseBinaryMesh(buffer: ArrayBuffer, durationSec = 0): ParsedSurfaceMesh {
  const v = new DataView(buffer);
  if (v.getUint32(0, true) !== 0x534d4553) throw new Error("Invalid SMES binary mesh header");
  const vc = v.getUint32(8, true), ic = v.getUint32(12, true), flags = v.getUint32(16, true);
  let o = 24;
  return { vertexCount: vc, triangleCount: Math.floor(ic / 3), mode: (flags & 4) === 4 ? "open3d_3d" : "tin_25d", positions: new Float32Array(buffer.slice(o, (o += vc * 12))), normals: new Float32Array(buffer.slice(o, (o += vc * 12))), colors: new Uint8Array(buffer.slice(o, (o += vc * 3))), indices: new Uint32Array(buffer.slice(o, o + ic * 4)), durationSec };
}

export function parseBinaryClusters(buffer: ArrayBuffer): ParsedClusterResult {
  const v = new DataView(buffer);
  if (v.getUint32(0, true) !== 0x53434c55) throw new Error("Invalid SCLU binary cluster header");
  const nTotal = v.getUint32(8, true), jsonLen = v.getUint32(12, true);
  return { ...JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 16, jsonLen))), pointClusters: new Uint16Array(buffer.slice(16 + jsonLen, 16 + jsonLen + nTotal * 2)) };
}

async function rawFetch(path: string, init?: RequestInit): Promise<Response> {
  const headers = new Headers(init?.headers || {});
  if (API_KEY && !headers.has("X-API-Key")) {
    headers.set("X-API-Key", API_KEY);
  }
  const res = await fetch(`${API_BASE}${path}`, { ...init, headers });
  if (!res.ok) {
    let msg = await res.text();
    try { const parsed = JSON.parse(msg); if (parsed?.detail) msg = parsed.detail; } catch { /* keep raw */ }
    throw new Error(msg || `HTTP ${res.status}`);
  }
  return res;
}

const req = <T,>(path: string, init?: RequestInit): Promise<T> => rawFetch(path, { ...init, headers: { "Content-Type": "application/json", ...(init?.headers || {}) } }).then((r) => r.json());
const post = <T,>(path: string, body?: unknown) => req<T>(path, { method: "POST", body: body !== undefined ? JSON.stringify(body) : undefined });
const put = <T,>(path: string, body: unknown) => req<T>(path, { method: "PUT", body: JSON.stringify(body) });
const patch = <T,>(path: string, body: unknown) => req<T>(path, { method: "PATCH", body: JSON.stringify(body) });
const del = <T = unknown,>(path: string) => req<T>(path, { method: "DELETE" });
const postBin = (path: string, body: unknown) => rawFetch(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
const numHdr = (r: Response, key: string, fallback = 0) => { const v = parseFloat(r.headers.get(key) || String(fallback)); return Number.isFinite(v) ? v : fallback; };

export const api = {
  health: () => req<HealthInfo>("/api/health"),
  getSystemInfo: () => req<SystemInfoDTO>("/api/info"),
  getWandbSettings: () => req<WandbStatusDTO>("/api/settings/wandb"),
  updateWandbSettings: (body: { api_key?: string; clear_api_key?: boolean; project?: string; entity?: string; mode?: "online" | "offline" | "disabled" }) => put<WandbStatusDTO>("/api/settings/wandb", body),

  listProjects: () => req<ProjectDTO[]>("/api/projects"),
  createProject: (body: { name: string; description?: string; crs?: string }) => post<ProjectDTO>("/api/projects", body),

  listPointClouds: (projectId?: string) => req<PointCloudDTO[]>(projectId ? `/api/projects/${projectId}/pointclouds` : "/api/pointclouds"),
  uploadPointCloud: async (projectId: string, file: File, sourceUnit: "auto" | SurveyUnit = "auto", maxPoints = 1_500_000): Promise<PointCloudDTO> => {
    const fd = new FormData();
    fd.append("file", file);
    return (await rawFetch(`/api/projects/${projectId}/pointclouds/upload?source_unit=${sourceUnit}&max_points=${maxPoints}`, { method: "POST", body: fd })).json();
  },
  inspectLocalLas: (filePath: string) => post<LocalLasInspectDTO>("/api/pointclouds/inspect-local", { file_path: filePath }),
  importLocalLas: (projectId: string, body: { file_path: string; name?: string; source_unit?: "auto" | SurveyUnit; max_points?: number }) => post<PointCloudDTO>(`/api/projects/${projectId}/pointclouds/import-local`, body),
  cropAoiPointCloud: (pointCloudId: string, body: { min_x: number; max_x: number; min_y: number; max_y: number; name?: string; max_points?: number }) => post<PointCloudDTO>(`/api/pointclouds/${pointCloudId}/crop-aoi`, body),
  generateSamplePointCloud: (projectId: string, body: { name: string; num_points: number; seed: number }) => post<PointCloudDTO>(`/api/projects/${projectId}/pointclouds/generate-sample`, body),

  fetchBinaryPointCloud: async (pointCloudId: string, annotatorId?: string, includeConsensus = true): Promise<ParsedPointCloud> => {
    const p = new URLSearchParams();
    if (annotatorId) p.set("annotator_id", annotatorId);
    if (includeConsensus) p.set("include_consensus", "true");
    return parseBinaryPointCloud(await (await rawFetch(`/api/pointclouds/${pointCloudId}/binary?${p}`)).arrayBuffer());
  },

  listAnnotators: () => req<AnnotatorDTO[]>("/api/annotators"),
  createAnnotator: (body: { name: string; role: string; color: string }) => post<AnnotatorDTO>("/api/annotators", body),
  saveLabelsDelta: (pointCloudId: string, annotatorId: string, indices: number[], labels: number[]) => put<{ num_labeled: number; class_counts: Record<string, number> }>(`/api/pointclouds/${pointCloudId}/labels/delta`, { annotator_id: annotatorId, indices, labels }),
  saveFullLabels: (pointCloudId: string, annotatorId: string, labels: number[]) => put<{ num_labeled: number; class_counts: Record<string, number> }>(`/api/pointclouds/${pointCloudId}/labels`, { annotator_id: annotatorId, labels }),
  getConsensus: (pointCloudId: string) => req<ConsensusMetricsDTO>(`/api/pointclouds/${pointCloudId}/consensus`),
  resolveConsensus: (pointCloudId: string, body: { target_annotator_id: string; strategy: string }) => post(`/api/pointclouds/${pointCloudId}/consensus/resolve`, body),

  listGeometries: (pointCloudId: string) => req<GeometricAnnotationDTO[]>(`/api/pointclouds/${pointCloudId}/geometries`),
  createGeometry: (pointCloudId: string, body: { annotator_id: string; annotation_type: "obb" | "polyline" | "polygon"; class_id: number; label: string; geometry: Record<string, unknown>; attributes?: Record<string, unknown> }) => post<GeometricAnnotationDTO>(`/api/pointclouds/${pointCloudId}/geometries`, body),
  updateGeometry: (geomId: string, body: { class_id?: number; label?: string; geometry?: Record<string, unknown>; review_status?: string; annotator_id?: string }) => patch<GeometricAnnotationDTO>(`/api/geometries/${geomId}`, body),
  revertGeometry: (geomId: string) => post<GeometricAnnotationDTO>(`/api/geometries/${geomId}/revert`),
  getHitlSummary: (pointCloudId: string) => req<HitlSummaryDTO>(`/api/pointclouds/${pointCloudId}/hitl/summary`),
  syncCadToLabels: (pointCloudId: string, body: { annotator_id: string; geometry_ids?: string[]; tolerance_m?: number }) => post<{ annotator_id: string; geometries_synced: number; updated_points: number; num_labeled: number }>(`/api/pointclouds/${pointCloudId}/hitl/sync-labels`, body),
  deleteGeometry: (geomId: string) => del(`/api/geometries/${geomId}`),
  evaluateGeometryFits: (pointCloudId: string) => post<GeometricAnnotationDTO[]>(`/api/pointclouds/${pointCloudId}/geometries/evaluate-fits`),
  snapGeometryCorners: (geomId: string, deriveBoc = false) =>
    post<{ updated: GeometricAnnotationDTO; derived_boc: GeometricAnnotationDTO | null; snapped_stations: number }>(
      `/api/geometries/${geomId}/snap-corners?derive_boc=${deriveBoc ? "true" : "false"}`
    ),
  gen8Extract: (pointCloudId: string, includeAlta = true) =>
    post<{ point_cloud_id: string; model_used: string; elapsed_ms: number; feature_count: number; annotations: GeometricAnnotationDTO[] }>(
      `/api/inference/pointcloud/${pointCloudId}/gen8-extract?include_alta=${includeAlta ? "true" : "false"}`
    ),

  downloadExport: async (pointCloudId: string, kind: "dxf" | "geojson" | "las" | "json-labels" | "hitl-corrections", annotatorId = "lead-surveyor", filenameFallback = "export", unit: SurveyUnit = "m") => {
    const p = new URLSearchParams();
    if (kind === "las" || kind === "json-labels") p.set("annotator_id", annotatorId);
    if (kind === "dxf" || kind === "geojson" || kind === "las") p.set("unit", unit);
    const qs = p.toString();
    const res = await rawFetch(`/api/pointclouds/${pointCloudId}/export/${kind}${qs ? `?${qs}` : ""}`, { method: "POST" });
    const url = URL.createObjectURL(await res.blob());
    const ext = kind === "json-labels" ? "labels.json" : kind === "hitl-corrections" ? "hitl.json" : kind;
    const unitTag = (kind === "dxf" || kind === "geojson" || kind === "las") && unit !== "m" ? `_${unit === "us_ft" ? "sft" : "ft"}` : "";
    const a = Object.assign(document.createElement("a"), { href: url, download: `${filenameFallback}${unitTag}.${ext}` });
    document.body.appendChild(a); a.click(); a.remove(); URL.revokeObjectURL(url);
  },

  listDatasets: () => req<DatasetDTO[]>("/api/datasets"),
  listPointCloudLabelSummary: () => req<PointCloudLabelSummaryDTO[]>("/api/datasets/pointcloud-label-summary"),
  listPublicCatalog: () => req<PublicDatasetCatalogItem[]>("/api/datasets/public-catalog"),
  createDataset: (body: { name: string; description: string; point_cloud_ids: string[]; train_ratio: number; val_ratio: number; test_ratio: number; label_source?: string }) => post<DatasetDTO>("/api/datasets", body),
  importPublicDataset: (body: { catalog_id: string; num_points: number }) => post<DatasetDTO>("/api/datasets/import-public", body),
  deleteDataset: (id: string) => del(`/api/datasets/${id}`),

  listModels: () => req<TrainedModelDTO[]>("/api/models"),
  getHfCatalog: () => req<{ installed: boolean; models: HFCatalogItem[] }>("/api/models/hf-catalog"),
  importHfModel: (body: { url_or_id: string; name?: string; activate?: boolean; refine_ground_surfaces?: boolean }) => post<TrainedModelDTO>("/api/models/import-hf", body),
  startTraining: (body: {
    name: string; architecture: string; dataset_id: string; epochs: number; batch_size: number; learning_rate: number; num_points: number; voxel_size: number; augmentation: boolean;
    annotator_id?: string | null; base_model_id?: string | null; freeze_backbone?: boolean; freeze_epochs?: number; backbone_lr_mult?: number; aug_config?: AugmentationConfigDTO;
    wandb_enabled?: boolean; wandb_project?: string | null; wandb_entity?: string | null; wandb_run_name?: string | null; wandb_tags?: string[]; wandb_mode?: "online" | "offline" | "disabled"; wandb_log_checkpoint?: boolean;
  }) => post<TrainedModelDTO>("/api/training/start", body),
  getTrainingStatus: (modelId: string) => req<TrainedModelDTO>(`/api/training/${modelId}/status`),
  stopTraining: (modelId: string) => post(`/api/training/${modelId}/stop`),
  activateModel: (modelId: string) => post<TrainedModelDTO>(`/api/models/${modelId}/activate`),
  exportModelOnnx: (modelId: string) => post<TrainedModelDTO>(`/api/models/${modelId}/export-onnx`),
  benchmarkModel: (modelId: string) => post<{ model_id: string; benchmark: BenchmarkResult }>(`/api/models/${modelId}/benchmark`),
  deleteModel: (modelId: string) => del(`/api/models/${modelId}`),

  startInference: (body: { point_cloud_id: string; model_id: string; run_vectorization: boolean; runtime?: "auto" | "onnx" | "pytorch" }) => post<InferenceJobDTO>("/api/inference/run", body),
  getInferenceStatus: (jobId: string) => req<InferenceJobDTO>(`/api/inference/${jobId}/status`),
  revectorizePointCloud: (pointCloudId: string, opts?: { layerId?: string; annotatorId?: string }) => {
    const p = new URLSearchParams();
    if (opts?.layerId) p.set("layer_id", opts.layerId);
    if (opts?.annotatorId) p.set("annotator_id", opts.annotatorId);
    const qs = p.toString();
    return post<{ point_cloud_id: string; elapsed_ms: number; feature_count: number; counts: Record<string, number>; annotations: GeometricAnnotationDTO[] }>(`/api/inference/pointcloud/${pointCloudId}/vectorize${qs ? `?${qs}` : ""}`);
  },

  buildPointCloudMesh: async (pointCloudId: string, body: { mode?: "tin_25d" | "open3d_3d"; resolution_m?: number; surface_only?: boolean; exclude_vegetation?: boolean; poisson_depth?: number; max_triangles?: number; annotator_id?: string; bounds_min?: number[]; bounds_max?: number[] }): Promise<ParsedSurfaceMesh> => {
    const res = await postBin(`/api/pointclouds/${pointCloudId}/mesh`, body);
    return parseBinaryMesh(await res.arrayBuffer(), numHdr(res, "X-Mesh-Duration"));
  },
  clusterPointCloud: async (pointCloudId: string, body: { algorithm?: "dbscan" | "kmeans"; sensitivity?: number; z_weight?: number; color_weight?: number; intensity_weight?: number; exclude_ground?: boolean; min_cluster_size?: number; annotator_id?: string | null; bounds_min?: number[]; bounds_max?: number[] }): Promise<ParsedClusterResult> =>
    parseBinaryClusters(await (await postBin(`/api/pointclouds/${pointCloudId}/cluster`, body)).arrayBuffer()),
  fetchBinaryRoi: async (pointCloudId: string, body: { bounds_min: number[]; bounds_max: number[]; max_points?: number }): Promise<ParsedDetailCloudResult> => {
    const res = await postBin(`/api/pointclouds/${pointCloudId}/binary-roi`, body);
    const cloud = parseBinaryPointCloud(await res.arrayBuffer());
    return { cloud, rawCount: numHdr(res, "X-Detail-Raw-Count") || cloud.pointCount, returnedCount: numHdr(res, "X-Detail-Count") || cloud.pointCount, fullDensity: res.headers.get("X-Detail-Full-Density") === "1", durationSec: numHdr(res, "X-Detail-Duration") };
  },
  interpolateBinaryRoi: async (pointCloudId: string, body: { bounds_min: number[]; bounds_max: number[]; method?: InterpMethod; factor?: number; max_gap_m?: number; edge_preserve?: number; max_output_points?: number }): Promise<ParsedInterpCloudResult> => {
    const res = await postBin(`/api/pointclouds/${pointCloudId}/interpolate-roi`, body);
    const cloud = parseBinaryPointCloud(await res.arrayBuffer());
    return { cloud, method: res.headers.get("X-Interp-Method") || body.method || "superres", engine: res.headers.get("X-Interp-Engine") || "cpu", originalCount: numHdr(res, "X-Interp-Original-Count"), synthesizedCount: numHdr(res, "X-Interp-Synthesized-Count"), totalCount: numHdr(res, "X-Interp-Total-Count") || cloud.pointCount, factor: numHdr(res, "X-Interp-Factor", body.factor || 4), spacingBeforeMm: numHdr(res, "X-Interp-Spacing-Before-Mm"), spacingAfterMm: numHdr(res, "X-Interp-Spacing-After-Mm"), durationSec: numHdr(res, "X-Interp-Duration") };
  },
  applyMagicEdits: (pointCloudId: string, body: { erase_indices: number[]; infill_positions?: number[][]; infill_rgb?: number[][]; infill_intensity?: number[]; infill_labels?: number[] }) => post<PointCloudDTO>(`/api/pointclouds/${pointCloudId}/magic-apply`, body),

  listClasses: () => req<ClassDefDTO[]>("/api/classes"),
  createClass: (body: { name: string; hex_color: string; cad_layer?: string; shortcut?: string }) => post<ClassDefDTO>("/api/classes", body),
  deleteClass: (classId: number) => del<{ deleted: number }>(`/api/classes/${classId}`),
};
