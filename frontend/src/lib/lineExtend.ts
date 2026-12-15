/** Mach9-style 3D Line Extend & Multi-Line Parallel Corridor Extend engine. */

import { GeometricAnnotationDTO, ParsedPointCloud } from "@/lib/api";
import { computePolylineLength3D, sampleSeedProfile, snapCrossSection, TraceFeatureMode, TraceSeedProfile } from "@/lib/smartTrace";
import { SpatialIndex, Vec3 } from "@/lib/spatial";

export type LineEnd = "start" | "end";

export interface ExtendTarget {
  geomId: string;
  end: LineEnd;
  label: string;
  featureType: string;
  classId: number;
  anchor: Vec3;
  tangent2D: [number, number];
  slopeZ: number;
  traceMode: TraceFeatureMode;
}

export interface ExtendTrackPreview {
  geomId: string;
  end: LineEnd;
  featureType: string;
  label: string;
  colorHint: string;
  anchor: Vec3;
  added: Vec3[];
  lengthM: number;
  stopReason: "cursor_reached" | "max_distance" | "feature_ended" | "bridged" | "loop_guard";
  bridgeTargetId?: string;
  bridgeTargetEnd?: LineEnd;
  meanConfidence: number;
}

export interface MultiLineExtendPreview {
  masterGeomId: string;
  tracks: ExtendTrackPreview[];
  stationTicks: [Vec3, Vec3][];
  totalAddedLengthM: number;
  stationCount: number;
  guided: boolean;
}

const VERTICAL_NON_LINEAR_TYPES = new Set([
  "streetlight",
  "lamppost",
  "traffic_signal",
  "traffic_sign",
  "utility_pole",
  "fire_hydrant",
  "bollard",
]);

const FEATURE_COLOR_HINTS: Record<string, string> = {
  top_of_curb: "#10b981",
  back_of_curb: "#d946ef",
  curb_flowline: "#38bdf8",
  edge_of_pavement: "#f59e0b",
  road_centerline: "#facc15",
  paint_white_line: "#f8fafc",
  paint_yellow_line: "#facc15",
  lane_marking: "#f8fafc",
  crosswalk: "#f8fafc",
  stop_bar: "#fb7185",
  turn_arrow: "#a3e635",
  parking_line: "#cbd5e1",
  sidewalk_edge: "#a78bfa",
  sidewalk_back: "#c4b5fd",
  ada_ramp: "#fbbf24",
  driveway: "#fb923c",
  crack: "#fb7185",
  wire: "#f43f5e",
  overhead_wire: "#f43f5e",
};

const MASTER_PRIORITY: Record<string, number> = {
  curb_flowline: 0,
  top_of_curb: 1,
  edge_of_pavement: 2,
  paint_white_line: 3,
  paint_yellow_line: 4,
  back_of_curb: 5,
  sidewalk_edge: 6,
};

const norm2 = (dx: number, dy: number): [number, number] => {
  const len = Math.hypot(dx, dy);
  return len < 1e-6 ? [1, 0] : [dx / len, dy / len];
};

const rot2 = (tx: number, ty: number, deg: number): [number, number] => {
  const rad = (deg * Math.PI) / 180;
  const c = Math.cos(rad), s = Math.sin(rad);
  return [tx * c - ty * s, tx * s + ty * c];
};

const clamp = (v: number, lo: number, hi: number) => (v < lo ? lo : v > hi ? hi : v);

export function isExtendablePolyline(g: GeometricAnnotationDTO): boolean {
  if (g.annotation_type !== "polyline") return false;
  if ((g.geometry.vertices?.length ?? 0) < 2) return false;
  return !VERTICAL_NON_LINEAR_TYPES.has(String(g.geometry.feature_type || ""));
}

export function inferTraceModeForGeometry(g: GeometricAnnotationDTO): TraceFeatureMode {
  const ft = String(g.geometry.feature_type || "");
  if (ft === "curb_flowline") return "curb_flowline";
  if (ft === "top_of_curb" || ft === "back_of_curb") return "curb_top";
  if (ft === "edge_of_pavement" || ft === "sidewalk_edge" || ft === "sidewalk_back" || ft === "driveway") {
    return "pavement_edge";
  }
  if (
    ft === "paint_white_line" ||
    ft === "paint_yellow_line" ||
    ft === "road_centerline" ||
    ft === "lane_marking" ||
    ft === "stop_bar" ||
    ft === "parking_line"
  ) {
    return "paint_stripe";
  }
  if (ft === "crack") return "crack";
  if (g.class_id === 3) return "curb_flowline";
  if (g.class_id === 2) return "pavement_edge";
  return "manual";
}

export function buildExtendTarget(g: GeometricAnnotationDTO, end: LineEnd): ExtendTarget | null {
  if (!isExtendablePolyline(g)) return null;
  const verts = g.geometry.vertices!;
  const isStart = end === "start";
  const anchor: Vec3 = [...(isStart ? verts[0] : verts[verts.length - 1])];

  // Walk inward along the polyline up to ~1.8m (at least 1 segment) for a stable outward heading
  let ref = isStart ? verts[1] : verts[verts.length - 2];
  let acc = 0;
  if (isStart) {
    for (let i = 0; i < verts.length - 1; i++) {
      const seg = Math.hypot(verts[i + 1][0] - verts[i][0], verts[i + 1][1] - verts[i][1]);
      acc += seg;
      ref = verts[i + 1];
      if (acc >= 1.8) break;
    }
  } else {
    for (let i = verts.length - 1; i > 0; i--) {
      const seg = Math.hypot(verts[i][0] - verts[i - 1][0], verts[i][1] - verts[i - 1][1]);
      acc += seg;
      ref = verts[i - 1];
      if (acc >= 1.8) break;
    }
  }

  const dx = anchor[0] - ref[0];
  const dy = anchor[1] - ref[1];
  const dz = anchor[2] - ref[2];
  const d2 = Math.hypot(dx, dy);
  const tangent2D = norm2(dx, dy);
  const slopeZ = clamp(dz / Math.max(0.15, d2), -0.22, 0.22);
  const featureType = String(g.geometry.feature_type || "polyline");

  return {
    geomId: g.id,
    end,
    label: g.label,
    featureType,
    classId: g.class_id,
    anchor,
    tangent2D,
    slopeZ,
    traceMode: inferTraceModeForGeometry(g),
  };
}

export function findNearestPolylineEndpoint(
  rayOrigin: Vec3,
  rayDir: Vec3,
  geometries: GeometricAnnotationDTO[],
  maxPerpDist = 1.15
): { geomId: string; end: LineEnd; point: Vec3; dist: number } | null {
  let best: { geomId: string; end: LineEnd; point: Vec3; dist: number } | null = null;
  for (const g of geometries) {
    if (!isExtendablePolyline(g)) continue;
    const verts = g.geometry.vertices!;
    const candidates: [LineEnd, Vec3][] = [
      ["start", verts[0]],
      ["end", verts[verts.length - 1]],
    ];
    for (const [end, pt] of candidates) {
      const vx = pt[0] - rayOrigin[0], vy = pt[1] - rayOrigin[1], vz = pt[2] - rayOrigin[2];
      const proj = vx * rayDir[0] + vy * rayDir[1] + vz * rayDir[2];
      if (proj <= 0) continue;
      const perp = Math.sqrt(Math.max(0, vx * vx + vy * vy + vz * vz - proj * proj));
      if (perp <= maxPerpDist && (!best || perp < best.dist)) {
        best = { geomId: g.id, end, point: [...pt], dist: perp };
      }
    }
  }
  return best;
}

export function findParallelCorridorBundle(
  seed: ExtendTarget,
  geometries: GeometricAnnotationDTO[],
  maxLateralM = 3.2,
  maxLongitudinalM = 2.6
): ExtendTarget[] {
  const [tx, ty] = seed.tangent2D;
  const nx = -ty, ny = tx;
  const matched: { target: ExtendTarget; lat: number }[] = [{ target: seed, lat: 0 }];

  for (const g of geometries) {
    if (g.id === seed.geomId || !isExtendablePolyline(g)) continue;
    let bestCand: ExtendTarget | null = null;
    let bestScore = Infinity;
    let bestLat = 0;

    for (const end of ["start", "end"] as const) {
      const cand = buildExtendTarget(g, end);
      if (!cand) continue;
      const dot = tx * cand.tangent2D[0] + ty * cand.tangent2D[1];
      if (dot < 0.7) continue;
      const dx = cand.anchor[0] - seed.anchor[0];
      const dy = cand.anchor[1] - seed.anchor[1];
      const dz = Math.abs(cand.anchor[2] - seed.anchor[2]);
      if (dz > 1.5) continue;
      const lon = dx * tx + dy * ty;
      const lat = dx * nx + dy * ny;
      if (Math.abs(lat) > maxLateralM || Math.abs(lon) > maxLongitudinalM) continue;
      const score = Math.abs(lon) + Math.abs(lat) * 0.5 - dot * 0.5;
      if (score < bestScore) {
        bestScore = score;
        bestCand = cand;
        bestLat = lat;
      }
    }
    if (bestCand) matched.push({ target: bestCand, lat: bestLat });
  }

  matched.sort((a, b) => a.lat - b.lat);
  return matched.slice(0, 6).map((m) => m.target);
}

interface BridgeMatch {
  geomId: string;
  end: LineEnd;
  point: Vec3;
}

function findBridgeEndpoint(
  pt: Vec3,
  dir: [number, number],
  target: ExtendTarget,
  allGeoms: GeometricAnnotationDTO[],
  bridgeTolM: number
): BridgeMatch | null {
  let best: BridgeMatch | null = null;
  let bestD = bridgeTolM;
  for (const g of allGeoms) {
    if (g.id === target.geomId || !isExtendablePolyline(g)) continue;
    const gFt = String(g.geometry.feature_type || "");
    if (gFt !== target.featureType && g.class_id !== target.classId) continue;
    const verts = g.geometry.vertices!;
    for (const end of ["start", "end"] as const) {
      const ep = end === "start" ? verts[0] : verts[verts.length - 1];
      const d = Math.hypot(ep[0] - pt[0], ep[1] - pt[1]);
      if (d > bestD) continue;
      const inwardIdx = end === "start" ? Math.min(verts.length - 1, 1) : Math.max(0, verts.length - 2);
      const inwardPt = verts[inwardIdx];
      const inDir = norm2(inwardPt[0] - ep[0], inwardPt[1] - ep[1]);
      if (dir[0] * inDir[0] + dir[1] * inDir[1] >= 0.6) {
        bestD = d;
        best = { geomId: g.id, end, point: [...ep] };
      }
    }
  }
  return best;
}

function projectManualPointZ(cloud: ParsedPointCloud, sIdx: SpatialIndex, pred: Vec3, radius = 0.45): Vec3 {
  const nn = sIdx.nearestPoint(pred[0], pred[1], pred[2], radius);
  if (!nn) return pred;
  const dz = nn.point[2] - pred[2];
  return [pred[0], pred[1], Math.abs(dz) <= 0.35 ? nn.point[2] : pred[2]];
}

export function computeSingleLineExtend(
  cloud: ParsedPointCloud,
  sIdx: SpatialIndex,
  target: ExtendTarget,
  allGeoms: GeometricAnnotationDTO[],
  opts: { stepM: number; maxDistM: number; guidePt?: Vec3 | null; bridgeTolM?: number }
): ExtendTrackPreview {
  const stepM = Math.max(0.2, Math.min(2.5, opts.stepM));
  const bridgeTolM = opts.bridgeTolM ?? 0.75;
  const guidePt = opts.guidePt ?? null;
  const existing = allGeoms.find((g) => g.id === target.geomId)?.geometry.vertices ?? [target.anchor];

  const colorHint = FEATURE_COLOR_HINTS[target.featureType] || "#38bdf8";
  const emptyResult: ExtendTrackPreview = {
    geomId: target.geomId,
    end: target.end,
    featureType: target.featureType,
    label: target.label,
    colorHint,
    anchor: [...target.anchor],
    added: [],
    lengthM: 0,
    stopReason: "feature_ended",
    meanConfidence: 0,
  };

  let curr: Vec3 = [...target.anchor];
  let dir: [number, number] = [...target.tangent2D];
  let slopeZ = target.slopeZ;
  let seed: TraceSeedProfile = sampleSeedProfile(cloud, sIdx, curr, target.traceMode === "crack" ? 0.08 : 0.18);

  const added: Vec3[] = [];
  const confs: number[] = [];
  let coastCount = 0;
  let stopReason: ExtendTrackPreview["stopReason"] = "max_distance";
  let bridgeTargetId: string | undefined;
  let bridgeTargetEnd: LineEnd | undefined;

  if (guidePt) {
    const distToGuide = Math.hypot(guidePt[0] - curr[0], guidePt[1] - curr[1]);
    if (distToGuide < 0.25) return emptyResult;
    const maxSteps = Math.max(1, Math.min(100, Math.ceil(Math.min(distToGuide + 1.5, Math.max(opts.maxDistM * 2, distToGuide)) / stepM) + 2));
    for (let s = 0; s < maxSteps; s++) {
      const rx = guidePt[0] - curr[0], ry = guidePt[1] - curr[1], rem = Math.hypot(rx, ry);
      if (rem < stepM * 0.45) {
        stopReason = "cursor_reached";
        break;
      }
      const stepNow = Math.min(stepM, rem);
      const toG = norm2(rx, ry);
      const candDir = s === 0 ? toG : norm2(dir[0] * 0.55 + toG[0] * 0.45, dir[1] * 0.55 + toG[1] * 0.45);
      const frac = clamp(stepNow / Math.max(stepNow, rem), 0, 1);
      const pred: Vec3 = [curr[0] + candDir[0] * stepNow, curr[1] + candDir[1] * stepNow, curr[2] + (guidePt[2] - curr[2]) * frac];

      let nextPt: Vec3;
      let conf = 0.7;
      if (target.traceMode === "manual") {
        nextPt = projectManualPointZ(cloud, sIdx, pred, 0.45);
      } else {
        const res = snapCrossSection(cloud, sIdx, pred, candDir, target.traceMode, seed);
        if (res.confidence >= 0.19) {
          nextPt = res.point;
          conf = res.confidence;
        } else {
          nextPt = projectManualPointZ(cloud, sIdx, pred, stepNow * 0.8);
          conf = 0.16;
        }
      }

      const br = findBridgeEndpoint(nextPt, candDir, target, allGeoms, bridgeTolM);
      if (br) {
        added.push(br.point);
        confs.push(Math.max(conf, 0.85));
        stopReason = "bridged";
        bridgeTargetId = br.geomId;
        bridgeTargetEnd = br.end;
        break;
      }

      added.push(nextPt);
      confs.push(conf);
      if (Math.hypot(nextPt[0] - curr[0], nextPt[1] - curr[1]) > 0.04) {
        dir = norm2(nextPt[0] - curr[0], nextPt[1] - curr[1]);
      }
      curr = nextPt;
      if (rem <= stepM * 1.15) {
        stopReason = "cursor_reached";
        break;
      }
    }
  } else {
    const maxSteps = Math.max(1, Math.min(90, Math.ceil(opts.maxDistM / stepM)));
    for (let s = 0; s < maxSteps; s++) {
      let bestPt: Vec3 | null = null;
      let bestDir = dir;
      let bestScore = -1;

      if (target.traceMode === "manual") {
        const pred: Vec3 = [curr[0] + dir[0] * stepM, curr[1] + dir[1] * stepM, curr[2] + slopeZ * stepM];
        bestPt = projectManualPointZ(cloud, sIdx, pred, 0.45);
        bestScore = 0.65;
      } else {
        const tryAngles = (degs: number[]) => {
          for (const deg of degs) {
            const cand = deg === 0 ? dir : rot2(dir[0], dir[1], deg);
            const pred: Vec3 = [curr[0] + cand[0] * stepM, curr[1] + cand[1] * stepM, curr[2] + slopeZ * stepM];
            const res = snapCrossSection(cloud, sIdx, pred, cand, target.traceMode, seed);
            const sc = res.confidence - Math.abs(deg) * 0.0022;
            if (sc > bestScore) {
              bestScore = sc;
              bestPt = res.point;
              bestDir = cand;
            }
          }
        };
        tryAngles([0, 12, -12]);
        if (bestScore < 0.28) tryAngles([24, -24]);
        if (bestScore < 0.22) tryAngles([36, -36]);
      }

      if (!bestPt || bestScore < 0.24) {
        if (coastCount < 2) {
          coastCount += 1;
          const pred: Vec3 = [curr[0] + dir[0] * stepM, curr[1] + dir[1] * stepM, curr[2] + slopeZ * stepM];
          bestPt = projectManualPointZ(cloud, sIdx, pred, 0.4);
          bestScore = 0.2;
        } else {
          if (coastCount > 0 && added.length >= coastCount) {
            added.splice(added.length - coastCount, coastCount);
            confs.splice(confs.length - coastCount, coastCount);
          }
          stopReason = "feature_ended";
          break;
        }
      } else {
        coastCount = 0;
      }

      const pt: Vec3 = bestPt;
      const moveH = Math.hypot(pt[0] - curr[0], pt[1] - curr[1]);
      if (moveH < stepM * 0.32) {
        stopReason = "feature_ended";
        break;
      }

      const priorPts = [...existing.slice(1, -1), ...added.slice(0, -1)];
      if (priorPts.some((v) => Math.hypot(pt[0] - v[0], pt[1] - v[1], pt[2] - v[2]) < stepM * 0.78)) {
        stopReason = "loop_guard";
        break;
      }

      const br = findBridgeEndpoint(pt, bestDir, target, allGeoms, bridgeTolM);
      if (br) {
        added.push(br.point);
        confs.push(Math.max(bestScore, 0.85));
        stopReason = "bridged";
        bridgeTargetId = br.geomId;
        bridgeTargetEnd = br.end;
        break;
      }

      added.push(pt);
      confs.push(clamp(bestScore, 0, 1));
      const nextDir = norm2(pt[0] - curr[0], pt[1] - curr[1]);
      dir = norm2(nextDir[0] * 0.75 + bestDir[0] * 0.25, nextDir[1] * 0.75 + bestDir[1] * 0.25);
      slopeZ = clamp(slopeZ * 0.65 + ((pt[2] - curr[2]) / Math.max(0.1, moveH)) * 0.35, -0.22, 0.22);
      const fs = sampleSeedProfile(cloud, sIdx, pt, target.traceMode === "crack" ? 0.08 : 0.16);
      seed = {
        r: seed.r * 0.85 + fs.r * 0.15,
        g: seed.g * 0.85 + fs.g * 0.15,
        b: seed.b * 0.85 + fs.b * 0.15,
        intensity: seed.intensity * 0.85 + fs.intensity * 0.15,
        z: pt[2],
      };
      curr = pt;
    }
    if (stopReason === "max_distance" && coastCount > 0 && added.length >= coastCount) {
      added.splice(added.length - coastCount, coastCount);
      confs.splice(confs.length - coastCount, coastCount);
      stopReason = "feature_ended";
    }
  }

  const lengthM = added.length > 0 ? computePolylineLength3D([target.anchor, ...added]) : 0;
  const meanConfidence = confs.length > 0 ? confs.reduce((a, b) => a + b, 0) / confs.length : 0;

  return {
    geomId: target.geomId,
    end: target.end,
    featureType: target.featureType,
    label: target.label,
    colorHint,
    anchor: [...target.anchor],
    added,
    lengthM,
    stopReason,
    bridgeTargetId,
    bridgeTargetEnd,
    meanConfidence,
  };
}

export function computeMultiLineExtend(
  cloud: ParsedPointCloud,
  sIdx: SpatialIndex,
  targets: ExtendTarget[],
  allGeoms: GeometricAnnotationDTO[],
  opts: { stepM: number; maxDistM: number; guidePt?: Vec3 | null; lockSpacing?: boolean; bridgeTolM?: number }
): MultiLineExtendPreview | null {
  if (targets.length === 0) return null;

  if (targets.length === 1) {
    const tr = computeSingleLineExtend(cloud, sIdx, targets[0], allGeoms, opts);
    return {
      masterGeomId: targets[0].geomId,
      tracks: [tr],
      stationTicks: [],
      totalAddedLengthM: tr.lengthM,
      stationCount: tr.added.length,
      guided: Boolean(opts.guidePt),
    };
  }

  let master = targets[0];
  let bestPrio = MASTER_PRIORITY[master.featureType] ?? 99;
  for (const t of targets) {
    const pr = MASTER_PRIORITY[t.featureType] ?? 99;
    if (pr < bestPrio) {
      bestPrio = pr;
      master = t;
    }
  }

  const [t0x, t0y] = master.tangent2D;
  const n0x = -t0y, n0y = t0x;

  let minDs = 0, maxDs = 0;
  const offsets = new Map<string, { ds: number; dz: number }>();
  for (const t of targets) {
    const dx = t.anchor[0] - master.anchor[0];
    const dy = t.anchor[1] - master.anchor[1];
    const ds = dx * n0x + dy * n0y;
    const dz = t.anchor[2] - master.anchor[2];
    offsets.set(t.geomId, { ds, dz });
    if (ds < minDs) minDs = ds;
    if (ds > maxDs) maxDs = ds;
  }

  let guideMasterPt = opts.guidePt ?? null;
  if (guideMasterPt) {
    const gx = guideMasterPt[0] - master.anchor[0];
    const gy = guideMasterPt[1] - master.anchor[1];
    const sAlong = gx * t0x + gy * t0y;
    if (sAlong < 0.25) return null;
    const lat = clamp(gx * n0x + gy * n0y, minDs, maxDs);
    guideMasterPt = [guideMasterPt[0] - n0x * lat, guideMasterPt[1] - n0y * lat, guideMasterPt[2]];
  }

  const masterTrack = computeSingleLineExtend(cloud, sIdx, master, allGeoms, {
    ...opts,
    guidePt: guideMasterPt,
  });

  const tracksByGeom = new Map<string, ExtendTrackPreview>([[master.geomId, masterTrack]]);
  const compState = new Map<string, { added: Vec3[]; confs: number[]; lastPt: Vec3; seed: TraceSeedProfile; bridged?: BridgeMatch }>();

  for (const t of targets) {
    if (t.geomId === master.geomId) continue;
    compState.set(t.geomId, {
      added: [],
      confs: [],
      lastPt: [...t.anchor],
      seed: sampleSeedProfile(cloud, sIdx, t.anchor, t.traceMode === "crack" ? 0.08 : 0.16),
    });
  }

  const spine = [master.anchor, ...masterTrack.added];
  const stationTicks: [Vec3, Vec3][] = [];
  const stepM = Math.max(0.2, opts.stepM);

  for (let k = 1; k < spine.length; k++) {
    const prevM = spine[k - 1];
    const currM = spine[k];
    const tk = norm2(currM[0] - prevM[0], currM[1] - prevM[1]);
    const nkx = -tk[1], nky = tk[0];
    const stationPts: { ds: number; pt: Vec3 }[] = [{ ds: 0, pt: currM }];

    for (const t of targets) {
      if (t.geomId === master.geomId) continue;
      const st = compState.get(t.geomId)!;
      if (st.bridged) {
        const off = offsets.get(t.geomId)!;
        stationPts.push({ ds: off.ds, pt: st.lastPt });
        continue;
      }
      const off = offsets.get(t.geomId)!;
      const pred: Vec3 = [currM[0] + nkx * off.ds, currM[1] + nky * off.ds, currM[2] + off.dz];
      const fwdFromLast = (pred[0] - st.lastPt[0]) * tk[0] + (pred[1] - st.lastPt[1]) * tk[1];
      if (fwdFromLast <= 0.12 * stepM) continue;

      let chosen: Vec3 = pred;
      let conf = 0.65;
      if (!opts.lockSpacing && t.traceMode !== "manual") {
        const snapped = snapCrossSection(cloud, sIdx, pred, tk, t.traceMode, st.seed);
        if (snapped.confidence >= 0.2) {
          const dLat = clamp((snapped.point[0] - pred[0]) * nkx + (snapped.point[1] - pred[1]) * nky, -0.18, 0.18);
          chosen = [pred[0] + nkx * dLat, pred[1] + nky * dLat, snapped.point[2]];
          conf = snapped.confidence;
        } else {
          const nn = sIdx.nearestPoint(pred[0], pred[1], pred[2], 0.35);
          if (nn && Math.abs(nn.point[2] - pred[2]) <= 0.22) chosen = [pred[0], pred[1], nn.point[2]];
          conf = 0.25;
        }
      } else {
        const nn = sIdx.nearestPoint(pred[0], pred[1], pred[2], 0.25);
        if (nn && Math.abs(nn.point[2] - pred[2]) <= 0.15) chosen = [pred[0], pred[1], nn.point[2]];
      }

      const br = findBridgeEndpoint(chosen, tk, t, allGeoms, opts.bridgeTolM ?? 0.65);
      if (br) {
        st.added.push(br.point);
        st.confs.push(0.85);
        st.lastPt = br.point;
        st.bridged = br;
        stationPts.push({ ds: off.ds, pt: br.point });
        continue;
      }

      st.added.push(chosen);
      st.confs.push(conf);
      st.lastPt = chosen;
      stationPts.push({ ds: off.ds, pt: chosen });
    }

    if ((k % 2 === 1 || k === spine.length - 1) && stationPts.length >= 2) {
      stationPts.sort((a, b) => a.ds - b.ds);
      stationTicks.push([stationPts[0].pt, stationPts[stationPts.length - 1].pt]);
    }
  }

  for (const t of targets) {
    if (t.geomId === master.geomId) continue;
    const st = compState.get(t.geomId)!;
    const lenM = st.added.length > 0 ? computePolylineLength3D([t.anchor, ...st.added]) : 0;
    const meanConf = st.confs.length > 0 ? st.confs.reduce((a, b) => a + b, 0) / st.confs.length : 0;
    tracksByGeom.set(t.geomId, {
      geomId: t.geomId,
      end: t.end,
      featureType: t.featureType,
      label: t.label,
      colorHint: FEATURE_COLOR_HINTS[t.featureType] || "#38bdf8",
      anchor: [...t.anchor],
      added: st.added,
      lengthM: lenM,
      stopReason: st.bridged ? "bridged" : masterTrack.stopReason,
      bridgeTargetId: st.bridged?.geomId,
      bridgeTargetEnd: st.bridged?.end,
      meanConfidence: meanConf,
    });
  }

  const tracks = targets.map((t) => tracksByGeom.get(t.geomId)!);
  const totalAddedLengthM = tracks.reduce((acc, tr) => acc + tr.lengthM, 0);

  return {
    masterGeomId: master.geomId,
    tracks,
    stationTicks,
    totalAddedLengthM,
    stationCount: masterTrack.added.length,
    guided: Boolean(opts.guidePt),
  };
}

export function buildExtendedVertices(origVerts: Vec3[], end: LineEnd, added: Vec3[]): Vec3[] {
  if (added.length === 0) return origVerts.map((v): Vec3 => [...v]);
  const combined: Vec3[] =
    end === "end"
      ? [...origVerts.map((v): Vec3 => [...v]), ...added.map((v): Vec3 => [...v])]
      : [...added.slice().reverse().map((v): Vec3 => [...v]), ...origVerts.map((v): Vec3 => [...v])];

  const deduped: Vec3[] = [];
  for (const v of combined) {
    const last = deduped[deduped.length - 1];
    if (!last || Math.hypot(v[0] - last[0], v[1] - last[1], v[2] - last[2]) >= 0.02) {
      deduped.push([Math.round(v[0] * 1000) / 1000, Math.round(v[1] * 1000) / 1000, Math.round(v[2] * 1000) / 1000]);
    }
  }
  return deduped;
}
