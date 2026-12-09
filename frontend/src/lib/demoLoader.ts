import type { GeometricAnnotationDTO, ParsedPointCloud, PointCloudDTO } from "@/lib/api";

export type DemoTileId = "co_intersection" | "x_nw_02" | "v_w_03";

export interface DemoRawPayload {
  id: string;
  name: string;
  tile_id: string;
  coordinate_frame?: string;
  provenance_banner?: string;
  offset: [number, number, number];
  bounds_min: [number, number, number];
  bounds_max: [number, number, number];
  point_count: number;
  points?: number[][];
  points_bin?: string;
  geometries: GeometricAnnotationDTO[];
}

export interface LoadedDemoBundle {
  tileId: DemoTileId;
  pointCloud: PointCloudDTO;
  cloud: ParsedPointCloud;
  geometries: GeometricAnnotationDTO[];
  coordinateFrame: string;
  provenanceBanner: string;
}

const DEMO_CACHE = new Map<DemoTileId, Promise<LoadedDemoBundle>>();

export function parseSrvdBinary(
  buffer: ArrayBuffer,
  raw: DemoRawPayload,
  tileId: DemoTileId
): LoadedDemoBundle {
  const dv = new DataView(buffer);
  if (
    dv.getUint8(0) !== 0x53 ||
    dv.getUint8(1) !== 0x52 ||
    dv.getUint8(2) !== 0x56 ||
    dv.getUint8(3) !== 0x44
  ) {
    throw new Error("Invalid SRVD demo binary header");
  }
  const n = dv.getUint32(4, true);
  const minX = dv.getFloat32(8, true), minY = dv.getFloat32(12, true), minZ = dv.getFloat32(16, true);
  const maxX = dv.getFloat32(20, true), maxY = dv.getFloat32(24, true), maxZ = dv.getFloat32(28, true);
  const spanX = Math.max(1e-3, maxX - minX) / 65535.0;
  const spanY = Math.max(1e-3, maxY - minY) / 65535.0;
  const spanZ = Math.max(1e-3, maxZ - minZ) / 65535.0;

  const positions = new Float32Array(n * 3);
  const rgb = new Uint8Array(n * 3);
  const intensity = new Float32Array(n);
  const classification = new Uint8Array(n);
  const confidence = new Float32Array(n);
  const disagreement = new Uint8Array(n);

  let off = 32;
  for (let i = 0; i < n; i++) {
    const o = i * 3;
    positions[o] = minX + dv.getUint16(off, true) * spanX;
    positions[o + 1] = minY + dv.getUint16(off + 2, true) * spanY;
    positions[o + 2] = minZ + dv.getUint16(off + 4, true) * spanZ;
    rgb[o] = dv.getUint8(off + 6);
    rgb[o + 1] = dv.getUint8(off + 7);
    rgb[o + 2] = dv.getUint8(off + 8);
    const cid = dv.getUint8(off + 9);
    classification[i] = cid;
    intensity[i] = 0.65;
    confidence[i] = cid === 3 ? 0.94 : 0.9;
    off += 10;
  }

  const pointCloud: PointCloudDTO = {
    id: raw.id,
    project_id: "demo-gx1-project",
    name: raw.name,
    filename: `${tileId}_dense.bin`,
    point_count: n,
    offset: raw.offset,
    bounds_min: [minX, minY, minZ],
    bounds_max: [maxX, maxY, maxZ],
    has_labels: true,
    has_rgb: true,
    has_intensity: true,
    raw_point_count: n,
    created_at: "2026-12-08T19:00:00Z",
  } as PointCloudDTO;

  const cloud: ParsedPointCloud = {
    pointCount: n,
    hasConsensus: false,
    minZ,
    maxZ,
    positions,
    rgb,
    intensity,
    classification,
    confidence,
    disagreement,
  };

  return {
    tileId,
    pointCloud,
    cloud,
    geometries: raw.geometries || [],
    coordinateFrame: raw.coordinate_frame || "Local SLAM",
    provenanceBanner: raw.provenance_banner || "SURV.AI Automated 3D Vectorization",
  };
}

export function parseDemoPayload(raw: DemoRawPayload, tileId: DemoTileId): LoadedDemoBundle {
  const pts = raw.points || [];
  const n = pts.length;
  const positions = new Float32Array(n * 3);
  const rgb = new Uint8Array(n * 3);
  const intensity = new Float32Array(n);
  const classification = new Uint8Array(n);
  const confidence = new Float32Array(n);
  const disagreement = new Uint8Array(n);

  let maxInt = 255;
  for (let i = 0; i < n; i++) {
    const val = pts[i][6] ?? 128;
    if (val > maxInt) maxInt = val;
  }

  for (let i = 0; i < n; i++) {
    const p = pts[i];
    const o = i * 3;
    positions[o] = p[0];
    positions[o + 1] = p[1];
    positions[o + 2] = p[2];
    rgb[o] = Math.max(0, Math.min(255, Math.round(p[3] ?? 180)));
    rgb[o + 1] = Math.max(0, Math.min(255, Math.round(p[4] ?? 180)));
    rgb[o + 2] = Math.max(0, Math.min(255, Math.round(p[5] ?? 180)));
    intensity[i] = Math.max(0, Math.min(1, (p[6] ?? 128) / maxInt));
    const cid = Math.max(0, Math.min(255, Math.round(p[7] ?? 0)));
    classification[i] = cid;
    confidence[i] = cid === 3 ? 0.91 : 0.84;
    disagreement[i] = 0;
  }

  const pointCloud: PointCloudDTO = {
    id: raw.id,
    project_id: "demo-gx1-project",
    name: raw.name,
    filename: `${tileId}_demo.json`,
    point_count: n,
    offset: raw.offset,
    bounds_min: raw.bounds_min,
    bounds_max: raw.bounds_max,
    has_labels: true,
    has_rgb: true,
    has_intensity: true,
    raw_point_count: n,
    created_at: "2026-12-08T19:00:00Z",
  } as PointCloudDTO;

  const cloud: ParsedPointCloud = {
    pointCount: n,
    hasConsensus: false,
    minZ: raw.bounds_min[2],
    maxZ: raw.bounds_max[2],
    positions,
    rgb,
    intensity,
    classification,
    confidence,
    disagreement,
  };

  return {
    tileId,
    pointCloud,
    cloud,
    geometries: raw.geometries || [],
    coordinateFrame: raw.coordinate_frame || "Local SLAM",
    provenanceBanner: raw.provenance_banner || "SURV.AI Automated 3D Vectorization",
  };
}

export async function loadDemoBundle(tileId: DemoTileId = "x_nw_02"): Promise<LoadedDemoBundle> {
  const cached = DEMO_CACHE.get(tileId);
  if (cached) return cached;
  const promise = (async () => {
    const res = await fetch(`/demo/${tileId}_demo.json`);
    if (!res.ok) throw new Error(`Failed to load demo tile ${tileId}: ${res.status}`);
    const raw = (await res.json()) as DemoRawPayload;
    if (raw.points_bin) {
      const binRes = await fetch(raw.points_bin);
      if (!binRes.ok) throw new Error(`Failed to load demo binary ${raw.points_bin}: ${binRes.status}`);
      return parseSrvdBinary(await binRes.arrayBuffer(), raw, tileId);
    }
    return parseDemoPayload(raw, tileId);
  })();
  DEMO_CACHE.set(tileId, promise);
  return promise;
}

function median(vals: number[]): number {
  if (vals.length === 0) return 0;
  const s = [...vals].sort((a, b) => a - b);
  const m = s.length >> 1;
  return s.length % 2 === 1 ? s[m] : 0.5 * (s[m - 1] + s[m]);
}

function percentile(vals: number[], q: number): number {
  if (vals.length === 0) return 0;
  const s = [...vals].sort((a, b) => a - b);
  const idx = Math.max(0, Math.min(s.length - 1, Math.floor(q * (s.length - 1))));
  return s[idx];
}

export function snapPolylineCornersLocal(
  positions: Float32Array,
  vertices: [number, number, number][],
  featureType: string,
  deriveBoc = false,
  classification?: Uint8Array
): {
  vertices: [number, number, number][];
  bocVertices: [number, number, number][] | null;
  snappedStations: number;
} {
  if (vertices.length < 2) {
    return { vertices: vertices.map((v) => [...v] as [number, number, number]), bocVertices: null, snappedStations: 0 };
  }
  const nPts = Math.floor(positions.length / 3);
  const isFlowline = featureType === "curb_flowline" || featureType === "FL";
  const isToc = featureType === "top_of_curb" || featureType === "TOC";
  const out: [number, number, number][] = [];
  const bocOut: [number, number, number][] = [];
  let snappedStations = 0;

  for (let vi = 0; vi < vertices.length; vi++) {
    const p = vertices[vi];
    const prev = vertices[Math.max(0, vi - 1)];
    const next = vertices[Math.min(vertices.length - 1, vi + 1)];
    let tx = next[0] - prev[0];
    let ty = next[1] - prev[1];
    const tLen = Math.hypot(tx, ty);
    if (tLen < 1e-4) {
      out.push([...p]);
      continue;
    }
    tx /= tLen;
    ty /= tLen;
    let nx = -ty;
    let ny = tx;

    const samples: { s: number; z: number }[] = [];
    for (let i = 0; i < nPts; i++) {
      if (classification && classification[i] >= 5) continue;
      const o = i * 3;
      const dz = positions[o + 2] - p[2];
      if (Math.abs(dz) > 0.28) continue;
      const dx = positions[o] - p[0];
      const dy = positions[o + 1] - p[1];
      const along = dx * tx + dy * ty;
      if (Math.abs(along) > 0.50) continue;
      const cross = dx * nx + dy * ny;
      if (Math.abs(cross) > 0.65) continue;
      samples.push({ s: cross, z: positions[o + 2] });
    }

    if (samples.length < 12) {
      out.push([...p]);
      continue;
    }

    // Flip normal so +s points toward higher (curb/sidewalk) side
    const negZ = samples.filter((q) => q.s < -0.10 && q.s > -0.55).map((q) => q.z);
    const posZ = samples.filter((q) => q.s > 0.10 && q.s < 0.55).map((q) => q.z);
    if (negZ.length >= 4 && posZ.length >= 4 && median(negZ) > median(posZ)) {
      nx = -nx;
      ny = -ny;
      for (const q of samples) q.s = -q.s;
    }

    const lowZ = percentile(samples.filter((q) => q.s < 0).map((q) => q.z), 0.25);
    const highZ = percentile(samples.filter((q) => q.s >= -0.05).map((q) => q.z), 0.72);
    const stepH = highZ - lowZ;
    if (stepH < 0.055 || stepH > 0.35) {
      out.push([...p]);
      continue;
    }

    const midZ = 0.5 * (lowZ + highZ);
    const faceS = samples.filter((q) => Math.abs(q.z - midZ) <= Math.max(0.025, stepH * 0.28)).map((q) => q.s);
    if (faceS.length < 3) {
      out.push([...p]);
      continue;
    }
    const sFace = median(faceS);
    const gutterZs = samples.filter((q) => q.s < sFace - 0.04 && q.s > sFace - 0.40).map((q) => q.z);
    const tocZs = samples.filter((q) => q.s > sFace + 0.02 && q.s < sFace + 0.18).map((q) => q.z);
    const bocZs = samples.filter((q) => q.s > sFace + 0.14 && q.s < sFace + 0.30).map((q) => q.z);

    const zFl = gutterZs.length >= 3 ? percentile(gutterZs, 0.25) : lowZ;
    const zToc = tocZs.length >= 3 ? percentile(tocZs, 0.58) : highZ;
    const zBoc = bocZs.length >= 3 ? median(bocZs) : zToc + 0.008;

    const rawS = isFlowline ? sFace - 0.02 : isToc ? sFace + 0.02 : sFace;
    const targetS = Math.max(-0.20, Math.min(0.20, rawS));
    const rawZ = isFlowline ? zFl : zToc;
    const targetZ = Math.max(p[2] - 0.16, Math.min(p[2] + 0.16, rawZ));
    out.push([
      Number((p[0] + nx * targetS).toFixed(3)),
      Number((p[1] + ny * targetS).toFixed(3)),
      Number(targetZ.toFixed(3)),
    ]);
    if (deriveBoc) {
      const bocS = Math.max(-0.35, Math.min(0.35, sFace + 0.17));
      bocOut.push([
        Number((p[0] + nx * bocS).toFixed(3)),
        Number((p[1] + ny * bocS).toFixed(3)),
        Number(Math.max(p[2] - 0.16, Math.min(p[2] + 0.18, zBoc)).toFixed(3)),
      ]);
    }
    snappedStations += 1;
  }

  return {
    vertices: out,
    bocVertices: deriveBoc && bocOut.length >= 2 ? bocOut : null,
    snappedStations,
  };
}

export function exportGeometriesGeojsonClient(
  geometries: GeometricAnnotationDTO[],
  offset: [number, number, number] = [0, 0, 0],
  unitScale = 1.0
): string {
  const features = geometries.map((g) => {
    const ftype = String(g.geometry?.feature_type || g.label || g.annotation_type);
    const props = {
      id: g.id,
      label: g.label,
      feature_type: ftype,
      class_id: g.class_id,
      source: g.source,
      review_status: g.review_status,
      provenance: g.attributes?.provenance ?? g.source,
      coordinate_frame: g.attributes?.coordinate_frame ?? "Local SLAM (m)",
      layer: g.attributes?.layer ?? `V-TOPO-${ftype.toUpperCase()}`,
    };
    const toWorld = (v: number[]) => [
      Number(((v[0] + offset[0]) * unitScale).toFixed(4)),
      Number(((v[1] + offset[1]) * unitScale).toFixed(4)),
      Number(((v[2] + offset[2]) * unitScale).toFixed(4)),
    ];
    if (g.annotation_type === "polygon" && g.geometry.vertices?.length) {
      const ring = g.geometry.vertices.map(toWorld);
      if (ring.length > 2) ring.push(ring[0]);
      return { type: "Feature", properties: props, geometry: { type: "Polygon", coordinates: [ring] } };
    }
    const coords = (g.geometry.vertices || []).map(toWorld);
    return { type: "Feature", properties: props, geometry: { type: "LineString", coordinates: coords } };
  });
  return JSON.stringify({ type: "FeatureCollection", features }, null, 2);
}

const DXF_LAYER_COLORS: Record<string, [string, number]> = {
  top_of_curb: ["V-ROAD-CURB-TOP", 3],
  back_of_curb: ["V-ROAD-CURB-BC", 6],
  curb_flowline: ["V-ROAD-CURB-FL", 4],
  edge_of_pavement: ["V-ROAD-EOP", 30],
  road_centerline: ["V-ROAD-CNTR", 2],
  paint_white_line: ["V-ROAD-MRKG-WHT", 7],
  paint_yellow_line: ["V-ROAD-MRKG-YLW", 2],
  lane_marking: ["V-ROAD-MRKG-LANE", 7],
  crosswalk: ["V-ROAD-MRKG-XWLK", 7],
  stop_bar: ["V-ROAD-MRKG-STOP", 7],
  turn_arrow: ["V-ROAD-MRKG-SYMB", 7],
  parking_line: ["V-ROAD-MRKG-PRKG", 5],
  driveway: ["V-PVMT-DRVW", 30],
  sidewalk_edge: ["V-PVMT-SWLK-EDGE", 5],
  sidewalk_back: ["V-PVMT-SWLK-BACK", 5],
  ada_ramp: ["V-PVMT-RAMP-ADA", 2],
  contour_major: ["V-TOPO-MAJR", 1],
  contour_minor: ["V-TOPO-MINR", 9],
  tree_canopy: ["V-VEG-TREE-CNPY", 3],
  tree_trunk: ["V-VEG-TREE-TRNK", 3],
  building_footprint: ["V-BLDG-OTLN", 7],
  building_roofline: ["V-BLDG-ROOF", 140],
  streetlight: ["V-LITE-POLE", 2],
  lamppost: ["V-LITE-POLE", 2],
  traffic_signal: ["V-ROAD-SGNL", 30],
  traffic_sign: ["V-ROAD-SIGN", 2],
  utility_pole: ["V-UTIL-POLE", 6],
  fire_hydrant: ["V-UTIL-HYDR", 1],
  bollard: ["V-SITE-BLRD", 30],
  manhole: ["V-UTIL-MHOL", 4],
  storm_inlet: ["V-STRM-INLT", 4],
  utility_cabinet: ["V-UTIL-CABT", 30],
  overhead_wire: ["V-UTIL-OHWR", 1],
  wire: ["V-UTIL-OHWR", 1],
};

export function exportGeometriesDxfClient(
  geometries: GeometricAnnotationDTO[],
  offset: [number, number, number] = [0, 0, 0],
  unitScale = 1.0
): string {
  const lines: string[] = [
    "0", "SECTION", "2", "HEADER", "9", "$ACADVER", "1", "AC1024", "0", "ENDSEC",
    "0", "SECTION", "2", "ENTITIES",
  ];
  for (const g of geometries) {
    const verts = g.geometry?.vertices;
    if (!verts || verts.length < 2) continue;
    const ftype = String(g.geometry?.feature_type || "");
    const [layerName, aci] = DXF_LAYER_COLORS[ftype] || ["V-TOPO-FEAT", 7];
    lines.push("0", "POLYLINE", "8", layerName, "62", String(aci), "66", "1", "70", g.annotation_type === "polygon" ? "9" : "8");
    for (const v of verts) {
      lines.push(
        "0", "VERTEX", "8", layerName, "70", "32",
        "10", ((v[0] + offset[0]) * unitScale).toFixed(4),
        "20", ((v[1] + offset[1]) * unitScale).toFixed(4),
        "30", ((v[2] + offset[2]) * unitScale).toFixed(4)
      );
    }
    lines.push("0", "SEQEND");
  }
  lines.push("0", "ENDSEC", "0", "EOF");
  return lines.join("\n");
}
