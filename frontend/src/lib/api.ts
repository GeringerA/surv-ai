import type { SurveyUnit } from "@/lib/units";

export const API_BASE =
  process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";

export const WS_BASE =
  process.env.NEXT_PUBLIC_WS_URL || "ws://localhost:8000";

export interface HealthInfo {
  status: string;
  pytorch_version: string;
  cuda_available: boolean;
  gpu_name: string | null;
  device: string;
  onnxruntime_version?: string;
  onnx_providers?: string[];
}

export interface ProjectDTO {
  id: string;
  name: string;
  description: string;
  crs: string;
  created_at: string;
}

export interface PointCloudDTO {
  id: string;
  project_id: string;
  name: string;
  filename: string;
  point_count: number;
  raw_point_count?: number | null;
  bounds_min: [number, number, number];
  bounds_max: [number, number, number];
  offset: [number, number, number];
  has_rgb: boolean;
  has_intensity: boolean;
  has_labels: boolean;
  source_unit?: SurveyUnit;
  status: string;
  created_at: string;
}

export interface LocalLasInspectDTO {
  filename: string;
  file_size_mb: number;
  raw_point_count: number;
  detected_unit: SurveyUnit;
  bounds_min_m: [number, number, number];
  bounds_max_m: [number, number, number];
  extent_m: [number, number, number];
  has_rgb: boolean;
  point_format_id: number;
  version: string;
}

export interface FitSegmentErrorDTO {
  seg_index: number;
  length_m: number;
  rmse_3d_m: number;
  max_err_m: number;
  point_count: number;
}

export interface FitMetricsDTO {
  fit_model: string;
  rmse_3d_m: number;
  rmse_xy_m: number;
  rmse_z_m: number;
  mean_err_m: number;
  p95_err_m: number;
  max_err_m: number;
  inlier_ratio: number;
  inlier_tol_m: number;
  support_points: number;
  quality_grade: "tight" | "acceptable" | "loose" | "unverified";
  r_squared?: number;
  radius_mean_m?: number;
  area_m2?: number;
  perimeter_m?: number;
  segment_errors?: FitSegmentErrorDTO[];
}

export interface AnnotatorDTO {
  id: string;
  name: string;
  role: string;
  color: string;
  created_at: string;
}

export interface GeometricAnnotationDTO {
  id: string;
  point_cloud_id: string;
  annotator_id: string;
  annotation_type: "obb" | "polyline" | "polygon";
  class_id: number;
  instance_id: number;
  label: string;
  geometry: {
    center?: [number, number, number];
    size?: [number, number, number];
    yaw?: number;
    vertices?: [number, number, number][];
    feature_type?: string;
  };
  attributes: Record<string, unknown> & {
    fit?: FitMetricsDTO;
    hitl?: {
      mean_vertex_shift_m?: number;
      max_vertex_shift_m?: number;
      center_shift_m?: number;
    };
  };
  confidence: number;
  source: "manual" | "ai";
  review_status: "unreviewed" | "approved" | "corrected";
  original_geometry?: {
    center?: [number, number, number];
    size?: [number, number, number];
    yaw?: number;
    vertices?: [number, number, number][];
    feature_type?: string;
  } | null;
  edit_count: number;
  created_at: string;
}

export interface HitlSummaryDTO {
  total: number;
  unreviewed: number;
  approved: number;
  corrected: number;
  manual: number;
  total_edits: number;
  mean_shift_m: number;
}

export interface ConsensusMetricsDTO {
  annotator_count: number;
  annotator_a?: { id: string; name: string };
  annotator_b?: { id: string; name: string };
  compared_points: number;
  agreement_rate: number;
  cohens_kappa: number;
  disagreement_count: number;
  per_class_iou: Record<string, number>;
}

export interface DatasetDTO {
  id: string;
  name: string;
  description: string;
  point_cloud_ids: string[];
  train_ratio: number;
  val_ratio: number;
  test_ratio: number;
  class_distribution: Record<string, number>;
  total_points: number;
  source_type: string;
  created_at: string;
}

export interface PublicDatasetCatalogItem {
  id: string;
  name: string;
  description: string;
  sensor: string;
  point_count_label: string;
  license: string;
  classes: string[];
  class_mapping: Record<string, number>;
  source_url: string;
}

export interface EpochRecord {
  epoch: number;
  train_loss: number;
  val_loss: number;
  val_acc: number;
  val_miou: number;
  lr: number;
  duration_sec: number;
  per_class_iou: Record<string, number>;
}

export interface BenchmarkResult {
  pytorch_ms: number;
  onnx_ms: number;
  speedup: number;
  onnx_provider: string;
  pytorch_device: string;
  num_points: number;
  onnx_size_mb: number;
}

export interface TrainedModelDTO {
  id: string;
  name: string;
  architecture: "pointnet2" | "voxel_unet" | string;
  dataset_id: string | null;
  checkpoint_path: string | null;
  onnx_path: string | null;
  config: Record<string, unknown>;
  metrics: {
    miou?: number;
    overall_acc?: number;
    per_class_iou?: Record<string, number>;
    param_count?: number;
    device?: string;
    onnx_size_mb?: number;
    benchmark?: BenchmarkResult;
    epoch_history?: EpochRecord[];
  };
  status: "queued" | "training" | "completed" | "failed" | "stopped";
  is_active: boolean;
  current_epoch: number;
  total_epochs: number;
  logs: string[];
  created_at: string;
  completed_at: string | null;
}

export interface HFCatalogItem {
  repo_id: string;
  model_name: string;
  label: string;
  dataset: string;
  miou: number;
  oa: number;
  notes: string;
}

export interface InferenceJobDTO {
  id: string;
  point_cloud_id: string;
  model_id: string;
  status: string;
  progress: number;
  stage: string;
  logs: string[];
  extracted_feature_count: number;
  metrics: Record<string, unknown>;
  created_at: string;
  completed_at: string | null;
}

export interface ParsedPointCloud {
  pointCount: number;
  hasConsensus: boolean;
  minZ: number;
  maxZ: number;
  positions: Float32Array;
  rgb: Uint8Array;
  intensity: Float32Array;
  classification: Uint8Array;
  confidence: Float32Array;
  disagreement: Uint8Array;
}

export function parseBinaryPointCloud(buffer: ArrayBuffer): ParsedPointCloud {
  const view = new DataView(buffer);
  const magic = view.getUint32(0, true);
  if (magic !== 0x53555256) {
    throw new Error("Invalid SURV binary header");
  }
  const pointCount = view.getUint32(8, true);
  const flags = view.getUint32(12, true);
  const minZ = view.getFloat32(16, true);
  const maxZ = view.getFloat32(20, true);

  let offset = 24;
  const positions = new Float32Array(buffer.slice(offset, offset + pointCount * 12));
  offset += pointCount * 12;

  const rgb = new Uint8Array(buffer.slice(offset, offset + pointCount * 3));
  offset += pointCount * 3;

  const intensity = new Float32Array(buffer.slice(offset, offset + pointCount * 4));
  offset += pointCount * 4;

  const classification = new Uint8Array(buffer.slice(offset, offset + pointCount));
  offset += pointCount;

  const confidence = new Float32Array(buffer.slice(offset, offset + pointCount * 4));
  offset += pointCount * 4;

  const disagreement = new Uint8Array(buffer.slice(offset, offset + pointCount));

  return {
    pointCount,
    hasConsensus: (flags & 1) === 1,
    minZ,
    maxZ,
    positions,
    rgb,
    intensity,
    classification,
    confidence,
    disagreement,
  };
}

export interface ParsedSurfaceMesh {
  vertexCount: number;
  triangleCount: number;
  mode: "tin_25d" | "open3d_3d";
  positions: Float32Array;
  normals: Float32Array;
  colors: Uint8Array;
  indices: Uint32Array;
  durationSec: number;
}

export function parseBinaryMesh(buffer: ArrayBuffer, durationSec = 0): ParsedSurfaceMesh {
  const view = new DataView(buffer);
  const magic = view.getUint32(0, true);
  if (magic !== 0x534d4553) {
    throw new Error("Invalid SMES binary mesh header");
  }
  const vertexCount = view.getUint32(8, true);
  const indexCount = view.getUint32(12, true);
  const flags = view.getUint32(16, true);
  const mode: "tin_25d" | "open3d_3d" = (flags & 4) === 4 ? "open3d_3d" : "tin_25d";

  let offset = 24;
  const positions = new Float32Array(buffer.slice(offset, offset + vertexCount * 12));
  offset += vertexCount * 12;

  const normals = new Float32Array(buffer.slice(offset, offset + vertexCount * 12));
  offset += vertexCount * 12;

  const colors = new Uint8Array(buffer.slice(offset, offset + vertexCount * 3));
  offset += vertexCount * 3;

  const indices = new Uint32Array(buffer.slice(offset, offset + indexCount * 4));

  return {
    vertexCount,
    triangleCount: Math.floor(indexCount / 3),
    mode,
    positions,
    normals,
    colors,
    indices,
    durationSec,
  };
}

async function apiJson<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    ...init,
    headers: {
      "Content-Type": "application/json",
      ...(init?.headers || {}),
    },
  });
  if (!res.ok) {
    const errText = await res.text();
    throw new Error(errText || `HTTP ${res.status}`);
  }
  return res.json() as Promise<T>;
}

export const api = {
  health: () => apiJson<HealthInfo>("/api/health"),

  listProjects: () => apiJson<ProjectDTO[]>("/api/projects"),
  createProject: (body: { name: string; description?: string; crs?: string }) =>
    apiJson<ProjectDTO>("/api/projects", { method: "POST", body: JSON.stringify(body) }),

  listPointClouds: (projectId?: string) =>
    apiJson<PointCloudDTO[]>(
      projectId ? `/api/projects/${projectId}/pointclouds` : "/api/pointclouds"
    ),

  uploadPointCloud: async (
    projectId: string,
    file: File,
    sourceUnit: "auto" | SurveyUnit = "auto",
    maxPoints = 1_500_000
  ): Promise<PointCloudDTO> => {
    const fd = new FormData();
    fd.append("file", file);
    const res = await fetch(
      `${API_BASE}/api/projects/${projectId}/pointclouds/upload?source_unit=${sourceUnit}&max_points=${maxPoints}`,
      {
        method: "POST",
        body: fd,
      }
    );
    if (!res.ok) throw new Error(await res.text());
    return res.json();
  },

  inspectLocalLas: (filePath: string) =>
    apiJson<LocalLasInspectDTO>("/api/pointclouds/inspect-local", {
      method: "POST",
      body: JSON.stringify({ file_path: filePath }),
    }),

  importLocalLas: (
    projectId: string,
    body: {
      file_path: string;
      name?: string;
      source_unit?: "auto" | SurveyUnit;
      max_points?: number;
    }
  ) =>
    apiJson<PointCloudDTO>(`/api/projects/${projectId}/pointclouds/import-local`, {
      method: "POST",
      body: JSON.stringify(body),
    }),

  cropAoiPointCloud: (
    pointCloudId: string,
    body: {
      min_x: number;
      max_x: number;
      min_y: number;
      max_y: number;
      name?: string;
      max_points?: number;
    }
  ) =>
    apiJson<PointCloudDTO>(`/api/pointclouds/${pointCloudId}/crop-aoi`, {
      method: "POST",
      body: JSON.stringify(body),
    }),

  generateSamplePointCloud: (
    projectId: string,
    body: { name: string; num_points: number; seed: number }
  ) =>
    apiJson<PointCloudDTO>(`/api/projects/${projectId}/pointclouds/generate-sample`, {
      method: "POST",
      body: JSON.stringify(body),
    }),

  fetchBinaryPointCloud: async (
    pointCloudId: string,
    annotatorId?: string,
    includeConsensus = true
  ): Promise<ParsedPointCloud> => {
    const params = new URLSearchParams();
    if (annotatorId) params.set("annotator_id", annotatorId);
    if (includeConsensus) params.set("include_consensus", "true");
    const res = await fetch(`${API_BASE}/api/pointclouds/${pointCloudId}/binary?${params}`);
    if (!res.ok) throw new Error(await res.text());
    const buf = await res.arrayBuffer();
    return parseBinaryPointCloud(buf);
  },

  listAnnotators: () => apiJson<AnnotatorDTO[]>("/api/annotators"),
  createAnnotator: (body: { name: string; role: string; color: string }) =>
    apiJson<AnnotatorDTO>("/api/annotators", { method: "POST", body: JSON.stringify(body) }),

  saveLabelsDelta: (pointCloudId: string, annotatorId: string, indices: number[], labels: number[]) =>
    apiJson<{ num_labeled: number; class_counts: Record<string, number> }>(
      `/api/pointclouds/${pointCloudId}/labels/delta`,
      {
        method: "PUT",
        body: JSON.stringify({ annotator_id: annotatorId, indices, labels }),
      }
    ),

  saveFullLabels: (pointCloudId: string, annotatorId: string, labels: number[]) =>
    apiJson<{ num_labeled: number; class_counts: Record<string, number> }>(
      `/api/pointclouds/${pointCloudId}/labels`,
      {
        method: "PUT",
        body: JSON.stringify({ annotator_id: annotatorId, labels }),
      }
    ),

  getConsensus: (pointCloudId: string) =>
    apiJson<ConsensusMetricsDTO>(`/api/pointclouds/${pointCloudId}/consensus`),

  resolveConsensus: (
    pointCloudId: string,
    body: { target_annotator_id: string; strategy: string }
  ) =>
    apiJson(`/api/pointclouds/${pointCloudId}/consensus/resolve`, {
      method: "POST",
      body: JSON.stringify(body),
    }),

  listGeometries: (pointCloudId: string) =>
    apiJson<GeometricAnnotationDTO[]>(`/api/pointclouds/${pointCloudId}/geometries`),

  createGeometry: (
    pointCloudId: string,
    body: {
      annotator_id: string;
      annotation_type: "obb" | "polyline" | "polygon";
      class_id: number;
      label: string;
      geometry: Record<string, unknown>;
      attributes?: Record<string, unknown>;
    }
  ) =>
    apiJson<GeometricAnnotationDTO>(`/api/pointclouds/${pointCloudId}/geometries`, {
      method: "POST",
      body: JSON.stringify(body),
    }),

  updateGeometry: (
    geomId: string,
    body: {
      class_id?: number;
      label?: string;
      geometry?: Record<string, unknown>;
      review_status?: string;
      annotator_id?: string;
    }
  ) =>
    apiJson<GeometricAnnotationDTO>(`/api/geometries/${geomId}`, {
      method: "PATCH",
      body: JSON.stringify(body),
    }),

  revertGeometry: (geomId: string) =>
    apiJson<GeometricAnnotationDTO>(`/api/geometries/${geomId}/revert`, {
      method: "POST",
    }),

  getHitlSummary: (pointCloudId: string) =>
    apiJson<HitlSummaryDTO>(`/api/pointclouds/${pointCloudId}/hitl/summary`),

  syncCadToLabels: (
    pointCloudId: string,
    body: { annotator_id: string; geometry_ids?: string[]; tolerance_m?: number }
  ) =>
    apiJson<{
      annotator_id: string;
      geometries_synced: number;
      updated_points: number;
      num_labeled: number;
    }>(`/api/pointclouds/${pointCloudId}/hitl/sync-labels`, {
      method: "POST",
      body: JSON.stringify(body),
    }),

  deleteGeometry: (geomId: string) =>
    apiJson(`/api/geometries/${geomId}`, { method: "DELETE" }),

  evaluateGeometryFits: (pointCloudId: string) =>
    apiJson<GeometricAnnotationDTO[]>(
      `/api/pointclouds/${pointCloudId}/geometries/evaluate-fits`,
      { method: "POST" }
    ),

  downloadExport: async (
    pointCloudId: string,
    kind: "dxf" | "geojson" | "las" | "json-labels" | "hitl-corrections",
    annotatorId = "lead-surveyor",
    filenameFallback = "export",
    unit: SurveyUnit = "m"
  ) => {
    const params = new URLSearchParams();
    if (kind === "las" || kind === "json-labels") {
      params.set("annotator_id", annotatorId);
    }
    if (kind === "dxf" || kind === "geojson" || kind === "las") {
      params.set("unit", unit);
    }
    const qs = params.toString();
    const res = await fetch(
      `${API_BASE}/api/pointclouds/${pointCloudId}/export/${kind}${qs ? `?${qs}` : ""}`,
      {
        method: "POST",
      }
    );
    if (!res.ok) throw new Error(await res.text());
    const blob = await res.blob();
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    const ext =
      kind === "json-labels"
        ? "labels.json"
        : kind === "hitl-corrections"
        ? "hitl.json"
        : kind;
    const unitTag =
      (kind === "dxf" || kind === "geojson" || kind === "las") && unit !== "m"
        ? `_${unit === "us_ft" ? "sft" : "ft"}`
        : "";
    a.download = `${filenameFallback}${unitTag}.${ext}`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  },

  listDatasets: () => apiJson<DatasetDTO[]>("/api/datasets"),
  listPublicCatalog: () => apiJson<PublicDatasetCatalogItem[]>("/api/datasets/public-catalog"),
  createDataset: (body: {
    name: string;
    description: string;
    point_cloud_ids: string[];
    train_ratio: number;
    val_ratio: number;
    test_ratio: number;
  }) => apiJson<DatasetDTO>("/api/datasets", { method: "POST", body: JSON.stringify(body) }),
  importPublicDataset: (body: { catalog_id: string; num_points: number }) =>
    apiJson<DatasetDTO>("/api/datasets/import-public", {
      method: "POST",
      body: JSON.stringify(body),
    }),
  deleteDataset: (id: string) => apiJson(`/api/datasets/${id}`, { method: "DELETE" }),

  listModels: () => apiJson<TrainedModelDTO[]>("/api/models"),
  getHfCatalog: () =>
    apiJson<{ installed: boolean; models: HFCatalogItem[] }>("/api/models/hf-catalog"),
  importHfModel: (body: {
    url_or_id: string;
    name?: string;
    activate?: boolean;
    refine_ground_surfaces?: boolean;
  }) =>
    apiJson<TrainedModelDTO>("/api/models/import-hf", {
      method: "POST",
      body: JSON.stringify(body),
    }),
  startTraining: (body: {
    name: string;
    architecture: string;
    dataset_id: string;
    epochs: number;
    batch_size: number;
    learning_rate: number;
    num_points: number;
    voxel_size: number;
    augmentation: boolean;
  }) => apiJson<TrainedModelDTO>("/api/training/start", { method: "POST", body: JSON.stringify(body) }),
  getTrainingStatus: (modelId: string) => apiJson<TrainedModelDTO>(`/api/training/${modelId}/status`),
  stopTraining: (modelId: string) => apiJson(`/api/training/${modelId}/stop`, { method: "POST" }),
  activateModel: (modelId: string) => apiJson<TrainedModelDTO>(`/api/models/${modelId}/activate`, { method: "POST" }),
  exportModelOnnx: (modelId: string) => apiJson<TrainedModelDTO>(`/api/models/${modelId}/export-onnx`, { method: "POST" }),
  benchmarkModel: (modelId: string) =>
    apiJson<{ model_id: string; benchmark: BenchmarkResult }>(`/api/models/${modelId}/benchmark`, { method: "POST" }),
  deleteModel: (modelId: string) => apiJson(`/api/models/${modelId}`, { method: "DELETE" }),

  startInference: (body: {
    point_cloud_id: string;
    model_id: string;
    run_vectorization: boolean;
    runtime?: "auto" | "onnx" | "pytorch";
  }) => apiJson<InferenceJobDTO>("/api/inference/run", { method: "POST", body: JSON.stringify(body) }),
  getInferenceStatus: (jobId: string) => apiJson<InferenceJobDTO>(`/api/inference/${jobId}/status`),
  revectorizePointCloud: (pointCloudId: string, opts?: { layerId?: string; annotatorId?: string }) => {
    const params = new URLSearchParams();
    if (opts?.layerId) params.set("layer_id", opts.layerId);
    if (opts?.annotatorId) params.set("annotator_id", opts.annotatorId);
    const qs = params.toString();
    return apiJson<{
      point_cloud_id: string;
      elapsed_ms: number;
      feature_count: number;
      counts: Record<string, number>;
      annotations: GeometricAnnotationDTO[];
    }>(`/api/inference/pointcloud/${pointCloudId}/vectorize${qs ? `?${qs}` : ""}`, { method: "POST" });
  },

  buildPointCloudMesh: async (
    pointCloudId: string,
    body: {
      mode?: "tin_25d" | "open3d_3d";
      resolution_m?: number;
      surface_only?: boolean;
      exclude_vegetation?: boolean;
      poisson_depth?: number;
      max_triangles?: number;
      annotator_id?: string;
      bounds_min?: number[];
      bounds_max?: number[];
    }
  ): Promise<ParsedSurfaceMesh> => {
    const res = await fetch(`${API_BASE}/api/pointclouds/${pointCloudId}/mesh`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    if (!res.ok) {
      let msg = await res.text();
      try {
        const parsed = JSON.parse(msg);
        if (parsed?.detail) msg = parsed.detail;
      } catch {
        // Keep plain text error
      }
      throw new Error(msg || `HTTP ${res.status}`);
    }
    const durHeader = res.headers.get("X-Mesh-Duration");
    const durationSec = durHeader ? parseFloat(durHeader) : 0;
    const buf = await res.arrayBuffer();
    return parseBinaryMesh(buf, Number.isFinite(durationSec) ? durationSec : 0);
  },
};
