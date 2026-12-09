/** Survey-grade 3D cross-section & template-guided linework tracing engine (RGB + Intensity + Geometry). */
import { ParsedPointCloud } from "@/lib/api";
import { SpatialIndex, Vec3 } from "@/lib/spatial";

export type TraceFeatureMode = "manual" | "curb_flowline" | "curb_top" | "pavement_edge" | "paint_stripe" | "crack";
export interface TraceSeedProfile { r: number; g: number; b: number; intensity: number; z: number; }
export interface SnapCrossSectionResult { point: Vec3; confidence: number; }
export interface AutoFollowResult { added: Vec3[]; stopReason: "max_steps" | "feature_ended" | "loop_guard"; }

interface ProfileBin {
  count: number; meanX: number; meanY: number; meanZ: number;
  lowZ: number; highZ: number; r: number; g: number; b: number; intensity: number; sCenter: number;
}

const SLICE_CFG: Record<Exclude<TraceFeatureMode, "manual">, { hw: number; hl: number; bin: number; dz: number }> = {
  curb_flowline: { hw: 0.72, hl: 0.30, bin: 0.04, dz: 0.65 },
  curb_top: { hw: 0.72, hl: 0.30, bin: 0.04, dz: 0.65 },
  pavement_edge: { hw: 0.85, hl: 0.35, bin: 0.05, dz: 0.45 },
  paint_stripe: { hw: 0.55, hl: 0.25, bin: 0.03, dz: 0.25 },
  crack: { hw: 0.28, hl: 0.16, bin: 0.016, dz: 0.18 },
};

const clamp01 = (v: number) => (v < 0 ? 0 : v > 1 ? 1 : v);
const lumaOf = (r: number, g: number, b: number) => 0.299 * r + 0.587 * g + 0.114 * b;
const norm2 = (dx: number, dy: number): [number, number] => {
  const len = Math.hypot(dx, dy);
  return len < 1e-6 ? [1, 0] : [dx / len, dy / len];
};
const rot2 = (tx: number, ty: number, deg: number): [number, number] => {
  const rad = (deg * Math.PI) / 180;
  return [tx * Math.cos(rad) - ty * Math.sin(rad), tx * Math.sin(rad) + ty * Math.cos(rad)];
};

export function computePolylineLength3D(vertices: Vec3[]): number {
  let total = 0;
  for (let i = 1; i < vertices.length; i++) {
    total += Math.hypot(vertices[i][0] - vertices[i - 1][0], vertices[i][1] - vertices[i - 1][1], vertices[i][2] - vertices[i - 1][2]);
  }
  return total;
}

export function sampleSeedProfile(cloud: ParsedPointCloud, sIdx: SpatialIndex, pt: Vec3, radius = 0.16): TraceSeedProfile {
  const hits = sIdx.radiusQuery(pt[0], pt[1], pt[2], radius);
  if (hits.length === 0) return { r: 0.5, g: 0.5, b: 0.5, intensity: 0.5, z: pt[2] };
  let sr = 0, sg = 0, sb = 0, si = 0, sz = 0;
  for (const idx of hits) {
    const o = idx * 3;
    sr += cloud.rgb[o] / 255; sg += cloud.rgb[o + 1] / 255; sb += cloud.rgb[o + 2] / 255;
    si += cloud.intensity[idx] ?? 0.5; sz += cloud.positions[o + 2];
  }
  const n = hits.length;
  return { r: sr / n, g: sg / n, b: sb / n, intensity: si / n, z: sz / n };
}

function buildTransverseBins(
  cloud: ParsedPointCloud, sIdx: SpatialIndex, anchor: Vec3, tangent2D: [number, number],
  cfg: { hw: number; hl: number; bin: number; dz: number }
): ProfileBin[] {
  const [tx, ty] = norm2(tangent2D[0], tangent2D[1]);
  const nx = -ty, ny = tx;
  const hits = sIdx.radiusQuery(anchor[0], anchor[1], anchor[2], Math.hypot(cfg.hw, cfg.hl) + 0.12);
  const nBins = Math.max(5, Math.floor((2 * cfg.hw) / cfg.bin));
  const sx = new Float64Array(nBins), sy = new Float64Array(nBins), sz = new Float64Array(nBins);
  const sr = new Float64Array(nBins), sg = new Float64Array(nBins), sb = new Float64Array(nBins), si = new Float64Array(nBins);
  const cnt = new Int32Array(nBins);
  const lo1 = new Float64Array(nBins).fill(Infinity), lo2 = new Float64Array(nBins).fill(Infinity);
  const hi1 = new Float64Array(nBins).fill(-Infinity), hi2 = new Float64Array(nBins).fill(-Infinity);

  for (const idx of hits) {
    const o = idx * 3, dx = cloud.positions[o] - anchor[0], dy = cloud.positions[o + 1] - anchor[1], pz = cloud.positions[o + 2];
    if (Math.abs(pz - anchor[2]) > cfg.dz || Math.abs(dx * tx + dy * ty) > cfg.hl) continue;
    const s = dx * nx + dy * ny;
    if (s < -cfg.hw || s >= cfg.hw) continue;
    const b = Math.min(nBins - 1, Math.max(0, Math.floor((s + cfg.hw) / cfg.bin)));
    cnt[b] += 1; sx[b] += cloud.positions[o]; sy[b] += cloud.positions[o + 1]; sz[b] += pz;
    sr[b] += cloud.rgb[o] / 255; sg[b] += cloud.rgb[o + 1] / 255; sb[b] += cloud.rgb[o + 2] / 255; si[b] += cloud.intensity[idx] ?? 0.5;
    if (pz < lo1[b]) { lo2[b] = lo1[b]; lo1[b] = pz; } else if (pz < lo2[b]) lo2[b] = pz;
    if (pz > hi1[b]) { hi2[b] = hi1[b]; hi1[b] = pz; } else if (pz > hi2[b]) hi2[b] = pz;
  }

  return Array.from({ length: nBins }, (_, b): ProfileBin => {
    const c = cnt[b], sCenter = -cfg.hw + (b + 0.5) * cfg.bin;
    return c === 0
      ? { count: 0, meanX: anchor[0] + nx * sCenter, meanY: anchor[1] + ny * sCenter, meanZ: anchor[2], lowZ: anchor[2], highZ: anchor[2], r: 0, g: 0, b: 0, intensity: 0, sCenter }
      : {
          count: c, meanX: sx[b] / c, meanY: sy[b] / c, meanZ: sz[b] / c,
          lowZ: Number.isFinite(lo2[b]) ? (lo1[b] + lo2[b]) * 0.5 : lo1[b],
          highZ: Number.isFinite(hi2[b]) ? (hi1[b] + hi2[b]) * 0.5 : hi1[b],
          r: sr[b] / c, g: sg[b] / c, b: sb[b] / c, intensity: si[b] / c, sCenter,
        };
  });
}

function scoreCurbStep(bins: ProfileBin[], anchor: Vec3, isFlow: boolean): SnapCrossSectionResult {
  const n = bins.length;
  let bestBin = -1, bestScore = 0;
  for (let i = 1; i < n - 1; i++) {
    const bi = bins[i];
    if (bi.count === 0) continue;
    let lMin = Infinity, lMax = -Infinity, lSum = 0, lCnt = 0;
    let rMin = Infinity, rMax = -Infinity, rSum = 0, rCnt = 0;
    for (let j = Math.max(0, i - 5); j < i; j++) {
      if (bins[j].count > 0) { lMin = Math.min(lMin, bins[j].meanZ); lMax = Math.max(lMax, bins[j].meanZ); lSum += bins[j].meanZ; lCnt++; }
    }
    for (let j = i + 1; j <= Math.min(n - 1, i + 5); j++) {
      if (bins[j].count > 0) { rMin = Math.min(rMin, bins[j].meanZ); rMax = Math.max(rMax, bins[j].meanZ); rSum += bins[j].meanZ; rCnt++; }
    }
    if (lCnt === 0 || rCnt === 0) continue;
    const zRef = isFlow ? bi.lowZ : bi.highZ;
    const jumpL = isFlow ? lMax - zRef : zRef - lMin, jumpR = isFlow ? rMax - zRef : zRef - rMin;
    const jump = Math.max(jumpL, jumpR);
    if (jump < 0.055 || jump > 0.55) continue;
    const oppMean = jumpL > jumpR ? rSum / rCnt : lSum / lCnt;
    const flatBonus = Math.max(0, 1.0 - Math.abs(oppMean - zRef) / (isFlow ? 0.08 : 0.09));
    const sharpness = Math.max(0, 1.0 - Math.abs(bi.meanZ - zRef) / 0.12);
    const sc = (jump * 4.2 + flatBonus * 0.45 + sharpness * 0.25) * Math.exp(-(bi.sCenter ** 2) / (2 * 0.42 * 0.42));
    if (sc > bestScore) { bestScore = sc; bestBin = i; }
  }
  if (bestBin === -1 || bestScore < 0.24) return { point: anchor, confidence: clamp01(bestScore) };
  const chosen = bins[bestBin];
  return { point: [chosen.meanX, chosen.meanY, isFlow ? chosen.lowZ : chosen.highZ], confidence: clamp01(bestScore / 1.1) };
}

export function snapCrossSection(
  cloud: ParsedPointCloud, sIdx: SpatialIndex, anchor: Vec3, tangent2D: [number, number],
  mode: TraceFeatureMode, seed?: TraceSeedProfile
): SnapCrossSectionResult {
  if (mode === "manual") return { point: anchor, confidence: 1.0 };
  const bins = buildTransverseBins(cloud, sIdx, anchor, tangent2D, SLICE_CFG[mode]);
  if (bins.filter((b) => b.count > 0).length < 3) return { point: anchor, confidence: 0 };
  if (mode === "curb_flowline" || mode === "curb_top") return scoreCurbStep(bins, anchor, mode === "curb_flowline");

  const n = bins.length;
  if (mode === "pavement_edge") {
    const sideMean = (a: number, b: number) => {
      let r = 0, g = 0, bl = 0, it = 0, z = 0, c = 0;
      for (let j = Math.max(0, a); j <= Math.min(n - 1, b); j++) if (bins[j].count > 0) {
        r += bins[j].r; g += bins[j].g; bl += bins[j].b; it += bins[j].intensity; z += bins[j].meanZ; c++;
      }
      return c ? [r / c, g / c, bl / c, it / c, z / c] : null;
    };
    let bestBin = -1, bestScore = 0;
    for (let i = 2; i < n - 2; i++) {
      if (bins[i].count === 0) continue;
      const L = sideMean(i - 3, i - 1), R = sideMean(i + 1, i + 3);
      if (!L || !R) continue;
      const sc = (1.8 * Math.hypot(L[0] - R[0], L[1] - R[1], L[2] - R[2]) + 1.1 * Math.abs(L[3] - R[3]) + 1.6 * Math.min(0.25, Math.abs(L[4] - R[4])))
        * Math.exp(-(bins[i].sCenter ** 2) / (2 * 0.48 * 0.48));
      if (sc > bestScore) { bestScore = sc; bestBin = i; }
    }
    if (bestBin === -1 || bestScore < 0.14) return { point: anchor, confidence: clamp01(bestScore * 1.5) };
    const ch = bins[bestBin];
    return { point: [ch.meanX, ch.meanY, ch.meanZ], confidence: clamp01(bestScore / 0.55) };
  }

  const isStripe = mode === "paint_stripe", outerS = isStripe ? 0.22 : 0.08;
  let bgL = 0, bgI = 0, bgZ = 0, bgC = 0;
  for (const b of bins) if (b.count > 0 && Math.abs(b.sCenter) > outerS) { bgL += lumaOf(b.r, b.g, b.b); bgI += b.intensity; bgZ += b.meanZ; bgC++; }
  if (!isStripe && bgC === 0) return { point: anchor, confidence: 0 };
  if (bgC > 0) { bgL /= bgC; bgI /= bgC; bgZ /= bgC; } else bgL = 0.28;

  const scores = new Float64Array(n);
  let bestBin = -1, bestScore = 0;
  for (let i = 0; i < n; i++) {
    const b = bins[i];
    if (b.count === 0) continue;
    const luma = lumaOf(b.r, b.g, b.b);
    let sc = 0;
    if (isStripe) {
      const seedMatch = seed ? Math.exp(-(Math.hypot(b.r - seed.r, b.g - seed.g, b.b - seed.b) ** 2) / (2 * 0.22 * 0.22)) : 1.0;
      const intGain = bgC > 0 ? Math.max(0, b.intensity - bgI) : b.intensity * 0.35;
      sc = (Math.max(0, luma - bgL) * 2.4 + intGain * 1.4 + (Math.max(b.r, b.g, b.b) - Math.min(b.r, b.g, b.b)) * 0.9) * seedMatch * Math.exp(-(b.sCenter ** 2) / (2 * 0.32 * 0.32));
    } else {
      sc = (Math.max(0, bgL - luma) * 2.5 + Math.max(0, bgI - b.intensity) * 1.6 + Math.min(0.05, Math.max(0, bgZ - b.lowZ)) * 20.0) * Math.exp(-(b.sCenter ** 2) / (2 * 0.14 * 0.14));
    }
    scores[i] = sc;
    if (sc > bestScore) { bestScore = sc; bestBin = i; }
  }
  const minThresh = isStripe ? 0.08 : 0.07;
  if (bestBin === -1 || bestScore < minThresh) return { point: anchor, confidence: clamp01(bestScore * 2) };
  if (isStripe) {
    let wx = 0, wy = 0, wz = 0, ws = 0;
    for (let j = Math.max(0, bestBin - 2); j <= Math.min(n - 1, bestBin + 2); j++) {
      if (bins[j].count > 0 && scores[j] > 0) { wx += bins[j].meanX * scores[j]; wy += bins[j].meanY * scores[j]; wz += bins[j].meanZ * scores[j]; ws += scores[j]; }
    }
    const ch = bins[bestBin];
    return { point: ws > 1e-8 ? [wx / ws, wy / ws, wz / ws] : [ch.meanX, ch.meanY, ch.meanZ], confidence: clamp01(bestScore / 0.45) };
  }
  const ch = bins[bestBin];
  return { point: [ch.meanX, ch.meanY, ch.lowZ], confidence: clamp01(bestScore / 0.5) };
}

export function snapFirstClick(cloud: ParsedPointCloud, sIdx: SpatialIndex, pt: Vec3, mode: TraceFeatureMode): Vec3 {
  if (mode === "manual") return pt;
  const seed = sampleSeedProfile(cloud, sIdx, pt, mode === "crack" ? 0.08 : 0.18);
  let bestPt = pt, bestConf = 0.15;
  for (let deg = 0; deg < 180; deg += 30) {
    const r = (deg * Math.PI) / 180;
    const res = snapCrossSection(cloud, sIdx, pt, [Math.cos(r), Math.sin(r)], mode, seed);
    if (res.confidence > bestConf) { bestConf = res.confidence; bestPt = res.point; }
  }
  return bestPt;
}

export function traceSmartPath(cloud: ParsedPointCloud, sIdx: SpatialIndex, startPt: Vec3, endPt: Vec3, mode: TraceFeatureMode, stepM = 0.55): Vec3[] {
  const totalH = Math.hypot(endPt[0] - startPt[0], endPt[1] - startPt[1]);
  if (mode === "manual" || Math.hypot(totalH, endPt[2] - startPt[2]) < 0.04) return [endPt];
  const effStep = mode === "crack" ? Math.min(0.25, stepM * 0.45) : Math.max(0.2, stepM);
  const seed = sampleSeedProfile(cloud, sIdx, startPt, mode === "crack" ? 0.08 : 0.18);
  let prevDir = norm2(endPt[0] - startPt[0], endPt[1] - startPt[1]);
  const snapEnd = (dir: [number, number]) => { const res = snapCrossSection(cloud, sIdx, endPt, dir, mode, seed); return res.confidence >= 0.18 ? res.point : endPt; };
  if (totalH <= effStep * 1.25) return [snapEnd(prevDir)];

  const out: Vec3[] = [];
  let curr = startPt;
  const maxSteps = Math.min(90, Math.ceil(totalH / effStep) + 4);
  for (let s = 0; s < maxSteps; s++) {
    const rx = endPt[0] - curr[0], ry = endPt[1] - curr[1], rem = Math.hypot(rx, ry);
    if (rem <= effStep * 0.95) { out.push(snapEnd(prevDir)); break; }
    const toEnd = norm2(rx, ry), dir = s === 0 ? toEnd : norm2(prevDir[0] * 0.55 + toEnd[0] * 0.45, prevDir[1] * 0.55 + toEnd[1] * 0.45);
    const pred: Vec3 = [curr[0] + dir[0] * effStep, curr[1] + dir[1] * effStep, curr[2] + (endPt[2] - curr[2]) * clamp01(effStep / Math.max(effStep, rem))];
    const snapped = snapCrossSection(cloud, sIdx, pred, dir, mode, seed);
    const nextPt = snapped.confidence >= 0.18 ? snapped.point : sIdx.nearestPoint(pred[0], pred[1], pred[2], effStep * 0.85)?.point || pred;
    if (Math.hypot(nextPt[0] - curr[0], nextPt[1] - curr[1]) > 0.04) prevDir = norm2(nextPt[0] - curr[0], nextPt[1] - curr[1]);
    out.push(nextPt); curr = nextPt;
  }
  if (out.length === 0) return [endPt];
  const last = out[out.length - 1];
  if (Math.hypot(last[0] - endPt[0], last[1] - endPt[1]) > effStep * 0.9) out.push(snapEnd(prevDir));
  return out;
}

export function autoFollowFeature(cloud: ParsedPointCloud, sIdx: SpatialIndex, draftVertices: Vec3[], mode: TraceFeatureMode, stepM = 0.55, maxSteps = 22): AutoFollowResult {
  if (mode === "manual" || draftVertices.length < 2) return { added: [], stopReason: "feature_ended" };
  const effStep = mode === "crack" ? Math.min(0.25, stepM * 0.45) : Math.max(0.2, stepM);
  const pPrev = draftVertices[draftVertices.length - 2];
  let curr = draftVertices[draftVertices.length - 1], dir = norm2(curr[0] - pPrev[0], curr[1] - pPrev[1]);
  let slopeZ = Math.max(-0.25, Math.min(0.25, (curr[2] - pPrev[2]) / Math.max(0.1, Math.hypot(curr[0] - pPrev[0], curr[1] - pPrev[1]))));
  let seed = sampleSeedProfile(cloud, sIdx, curr, mode === "crack" ? 0.08 : 0.18);
  const added: Vec3[] = [];
  let stopReason: AutoFollowResult["stopReason"] = "max_steps";

  for (let step = 0; step < maxSteps; step++) {
    let bestPt: Vec3 | null = null, bestDir = dir, bestScore = -1;
    const tryAngles = (degs: number[]) => {
      for (const deg of degs) {
        const cand = deg === 0 ? dir : rot2(dir[0], dir[1], deg);
        const res = snapCrossSection(cloud, sIdx, [curr[0] + cand[0] * effStep, curr[1] + cand[1] * effStep, curr[2] + slopeZ * effStep], cand, mode, seed);
        const sc = res.confidence - Math.abs(deg) * 0.003;
        if (sc > bestScore) { bestScore = sc; bestPt = res.point; bestDir = cand; }
      }
    };
    tryAngles([0, 14, -14]);
    if (bestScore < 0.28) tryAngles([28, -28]);
    if (!bestPt || bestScore < 0.19) { stopReason = "feature_ended"; break; }
    const pt: Vec3 = bestPt, moveH = Math.hypot(pt[0] - curr[0], pt[1] - curr[1]);
    if (moveH < effStep * 0.35) { stopReason = "feature_ended"; break; }
    if ([...draftVertices.slice(0, -2), ...added.slice(0, -1)].some((v) => Math.hypot(pt[0] - v[0], pt[1] - v[1], pt[2] - v[2]) < effStep * 0.85)) {
      stopReason = "loop_guard"; break;
    }
    added.push(pt);
    const nextDir = norm2(pt[0] - curr[0], pt[1] - curr[1]);
    dir = norm2(nextDir[0] * 0.75 + bestDir[0] * 0.25, nextDir[1] * 0.75 + bestDir[1] * 0.25);
    slopeZ = Math.max(-0.25, Math.min(0.25, slopeZ * 0.65 + ((pt[2] - curr[2]) / Math.max(0.1, moveH)) * 0.35));
    const fs = sampleSeedProfile(cloud, sIdx, pt, mode === "crack" ? 0.08 : 0.16);
    seed = { r: seed.r * 0.85 + fs.r * 0.15, g: seed.g * 0.85 + fs.g * 0.15, b: seed.b * 0.85 + fs.b * 0.15, intensity: seed.intensity * 0.85 + fs.intensity * 0.15, z: pt[2] };
    curr = pt;
  }
  return { added, stopReason };
}

function pointToSegDist3(p: Vec3, a: Vec3, b: Vec3): number {
  const abx = b[0] - a[0], aby = b[1] - a[1], abz = b[2] - a[2], len2 = abx * abx + aby * aby + abz * abz;
  if (len2 < 1e-12) return Math.hypot(p[0] - a[0], p[1] - a[1], p[2] - a[2]);
  const t = clamp01(((p[0] - a[0]) * abx + (p[1] - a[1]) * aby + (p[2] - a[2]) * abz) / len2);
  return Math.hypot(p[0] - (a[0] + abx * t), p[1] - (a[1] + aby * t), p[2] - (a[2] + abz * t));
}

export function simplifyPolyline3D(vertices: Vec3[], toleranceM = 0.025): Vec3[] {
  if (vertices.length <= 2) return vertices;
  const keep = new Uint8Array(vertices.length);
  keep[0] = keep[vertices.length - 1] = 1;
  const stack: [number, number][] = [[0, vertices.length - 1]];
  while (stack.length > 0) {
    const [s, e] = stack.pop()!;
    if (e - s <= 1) continue;
    let maxD = 0, maxI = -1;
    for (let i = s + 1; i < e; i++) {
      const d = pointToSegDist3(vertices[i], vertices[s], vertices[e]);
      if (d > maxD) { maxD = d; maxI = i; }
    }
    if (maxI !== -1 && maxD > toleranceM) { keep[maxI] = 1; stack.push([s, maxI], [maxI, e]); }
  }
  return vertices.filter((_, i) => keep[i] === 1);
}

export function smoothPolyline3D(vertices: Vec3[], iterations = 1): Vec3[] {
  if (vertices.length < 3) return vertices;
  let pts = vertices.map((v): Vec3 => [v[0], v[1], v[2]]);
  for (let it = 0; it < iterations; it++) {
    const next: Vec3[] = [pts[0]];
    for (let i = 1; i < pts.length - 1; i++) {
      const a = pts[i - 1], b = pts[i], c = pts[i + 1];
      const [ux, uy] = norm2(b[0] - a[0], b[1] - a[1]), [vx, vy] = norm2(c[0] - b[0], c[1] - b[1]);
      next.push(ux * vx + uy * vy < 0.82 ? b : [0.25 * a[0] + 0.5 * b[0] + 0.25 * c[0], 0.25 * a[1] + 0.5 * b[1] + 0.25 * c[1], 0.25 * a[2] + 0.5 * b[2] + 0.25 * c[2]]);
    }
    next.push(pts[pts.length - 1]);
    pts = next;
  }
  return pts;
}
