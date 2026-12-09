import { ParsedPointCloud } from "@/lib/api";
import { SpatialIndex, Vec3 } from "@/lib/spatial";

export type MagicMode = "auto" | "object" | "paint" | "surface";
export type ResolvedMagicMode = "object" | "paint" | "surface";

export interface MagicInfillPatch {
  id: string;
  erasedIndices: number[];
  positions: Float32Array;
  rgb: Uint8Array;
  intensity: Float32Array;
  classification: Uint8Array;
  confidence: Float32Array;
}

export interface MagicSelectionResult {
  indices: number[];
  resolvedMode: ResolvedMagicMode;
  boundsMin: Vec3;
  boundsMax: Vec3;
  center: Vec3;
  size: Vec3;
}

const clamp01 = (v: number) => (v < 0 ? 0 : v > 1 ? 1 : v);

function insideConstraints(
  px: number, py: number, pz: number,
  limitBox?: { enabled: boolean; min: Vec3; max: Vec3 } | null, clipZRange?: [number, number]
): boolean {
  if (clipZRange && (pz < clipZRange[0] || pz > clipZRange[1])) return false;
  if (limitBox?.enabled && (px < limitBox.min[0] || px > limitBox.max[0] || py < limitBox.min[1] || py > limitBox.max[1] || pz < limitBox.min[2] || pz > limitBox.max[2])) {
    return false;
  }
  return true;
}

function pcaYawXY(indices: number[], pos: Float32Array): { mx: number; my: number; yaw: number; c: number; s: number } {
  const k = indices.length;
  let mx = 0, my = 0;
  for (const idx of indices) { mx += pos[idx * 3]; my += pos[idx * 3 + 1]; }
  mx /= k; my /= k;
  let cxx = 0, cxy = 0, cyy = 0;
  for (const idx of indices) {
    const dx = pos[idx * 3] - mx, dy = pos[idx * 3 + 1] - my;
    cxx += dx * dx; cxy += dx * dy; cyy += dy * dy;
  }
  const yaw = 0.5 * Math.atan2(2 * cxy, cxx - cyy);
  return { mx, my, yaw, c: Math.cos(yaw), s: Math.sin(yaw) };
}

export function computeMagicSelection(
  seedIndices: number[], spatialIndex: SpatialIndex, cloud: ParsedPointCloud, mode: MagicMode,
  tolerance: number, erasedMask?: Uint8Array | null,
  limitBox?: { enabled: boolean; min: Vec3; max: Vec3 } | null, clipZRange?: [number, number]
): MagicSelectionResult {
  const n = cloud.pointCount, pos = cloud.positions, rgb = cloud.rgb, inten = cloud.intensity, tol = clamp01(tolerance);
  const seenSeed = new Set<number>();
  const validSeeds = seedIndices.filter((idx) => {
    if (idx < 0 || idx >= n || seenSeed.has(idx) || erasedMask?.[idx]) return false;
    const o = idx * 3;
    if (!insideConstraints(pos[o], pos[o + 1], pos[o + 2], limitBox, clipZRange)) return false;
    seenSeed.add(idx);
    return true;
  });
  if (validSeeds.length === 0) {
    return { indices: [], resolvedMode: mode === "auto" ? "object" : mode, boundsMin: [0, 0, 0], boundsMax: [0, 0, 0], center: [0, 0, 0], size: [0, 0, 0] };
  }

  let sx = 0, sy = 0, sz = 0, sr = 0, sg = 0, sb = 0, si = 0;
  const seedZs: number[] = [];
  for (const idx of validSeeds) {
    const o = idx * 3;
    sx += pos[o]; sy += pos[o + 1]; sz += pos[o + 2];
    sr += rgb[o] / 255; sg += rgb[o + 1] / 255; sb += rgb[o + 2] / 255; si += inten[idx];
    seedZs.push(pos[o + 2]);
  }
  const m = validSeeds.length;
  sx /= m; sy /= m; sz /= m; sr /= m; sg /= m; sb /= m; si /= m;
  seedZs.sort((a, b) => a - b);
  const seedMedianZ = seedZs[Math.floor(seedZs.length * 0.5)];

  const localZs: number[] = [];
  let rr = 0, rg = 0, rb = 0, ri = 0, rCnt = 0;
  for (const idx of spatialIndex.radiusQuery(sx, sy, sz, 2.5)) {
    if (erasedMask?.[idx]) continue;
    const o = idx * 3, px = pos[o], py = pos[o + 1], pz = pos[o + 2];
    if (!insideConstraints(px, py, pz, limitBox, clipZRange)) continue;
    localZs.push(pz);
    const dxy = Math.hypot(px - sx, py - sy);
    if (dxy >= 0.6 && dxy <= 2.5) { rr += rgb[o] / 255; rg += rgb[o + 1] / 255; rb += rgb[o + 2] / 255; ri += inten[idx]; rCnt++; }
  }
  localZs.sort((a, b) => a - b);
  const groundZ = localZs.length > 0 ? localZs[Math.floor(localZs.length * 0.1)] : seedMedianZ - 0.15;
  const colorContrast = rCnt > 0 ? Math.hypot(sr - rr / rCnt, sg - rg / rCnt, sb - rb / rCnt) : 0;
  const intContrast = rCnt > 0 ? Math.abs(si - ri / rCnt) : 0;
  const resolvedMode: ResolvedMagicMode =
    mode !== "auto" ? mode : seedMedianZ - groundZ > 0.14 ? "object" : colorContrast + 0.6 * intContrast > 0.08 ? "paint" : "surface";

  const maxPts = 180_000, maxDist2 = 324.0;
  const growR = resolvedMode === "object" ? 0.22 + tol * 0.38 : resolvedMode === "paint" ? 0.16 + tol * 0.24 : 0.25 + tol * 0.35;
  const groundCut = groundZ + Math.max(0.04, 0.14 - tol * 0.08);
  const colorThresh = 0.06 + tol * 0.26, intThresh = 0.05 + tol * 0.24;
  const paintZBand = 0.05 + tol * 0.07, surfZStep = 0.03 + tol * 0.08;
  const cellRes = Math.max(0.08, growR * 0.6);

  const visited = new Uint8Array(n), queue = [...validSeeds], selected = [...validSeeds], expandedCells = new Set<string>();
  for (const idx of validSeeds) visited[idx] = 1;

  for (let head = 0; head < queue.length && selected.length < maxPts; head++) {
    const co = queue[head] * 3, cx = pos[co], cy = pos[co + 1], cz = pos[co + 2];
    const key = `${Math.floor(cx / cellRes)},${Math.floor(cy / cellRes)},${Math.floor(cz / cellRes)}`;
    if (expandedCells.has(key)) continue;
    expandedCells.add(key);

    for (const nb of spatialIndex.radiusQuery(cx, cy, cz, growR)) {
      if (visited[nb] || erasedMask?.[nb]) continue;
      const no = nb * 3, nx = pos[no], ny = pos[no + 1], nz = pos[no + 2];
      if (!insideConstraints(nx, ny, nz, limitBox, clipZRange)) continue;
      if ((nx - sx) ** 2 + (ny - sy) ** 2 > maxDist2) continue;

      const accept =
        resolvedMode === "object"
          ? nz >= groundCut
          : resolvedMode === "paint"
          ? Math.abs(nz - cz) <= paintZBand && (Math.hypot(rgb[no] / 255 - sr, rgb[no + 1] / 255 - sg, rgb[no + 2] / 255 - sb) <= colorThresh || Math.abs(inten[nb] - si) <= intThresh)
          : Math.abs(nz - cz) <= surfZStep;
      if (accept) {
        visited[nb] = 1; queue.push(nb); selected.push(nb);
        if (selected.length >= maxPts) break;
      }
    }
  }

  let minX = Infinity, minY = Infinity, minZ = Infinity, maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
  for (const idx of selected) {
    const o = idx * 3, x = pos[o], y = pos[o + 1], z = pos[o + 2];
    if (x < minX) minX = x; if (x > maxX) maxX = x;
    if (y < minY) minY = y; if (y > maxY) maxY = y;
    if (z < minZ) minZ = z; if (z > maxZ) maxZ = z;
  }
  return {
    indices: selected, resolvedMode,
    boundsMin: [minX, minY, minZ], boundsMax: [maxX, maxY, maxZ],
    center: [(minX + maxX) * 0.5, (minY + maxY) * 0.5, (minZ + maxZ) * 0.5],
    size: [Math.max(0.01, maxX - minX), Math.max(0.01, maxY - minY), Math.max(0.01, maxZ - minZ)],
  };
}

export function synthesizeGroundInfill(
  erasedIndices: number[], cloud: ParsedPointCloud, spatialIndex: SpatialIndex, erasedMask?: Uint8Array | null
): MagicInfillPatch | null {
  if (erasedIndices.length < 4) return null;
  const pos = cloud.positions, rgb = cloud.rgb, inten = cloud.intensity, cellStep = 0.12;
  const occupied = new Map<string, [number, number]>();
  let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity, minZ = Infinity;
  for (const idx of erasedIndices) {
    const o = idx * 3, x = pos[o], y = pos[o + 1], z = pos[o + 2];
    if (x < minX) minX = x; if (x > maxX) maxX = x;
    if (y < minY) minY = y; if (y > maxY) maxY = y;
    if (z < minZ) minZ = z;
    const gx = Math.floor(x / cellStep), gy = Math.floor(y / cellStep), key = `${gx},${gy}`;
    if (!occupied.has(key)) occupied.set(key, [(gx + 0.5) * cellStep, (gy + 0.5) * cellStep]);
  }
  if (occupied.size === 0) return null;

  const cx = (minX + maxX) * 0.5, cy = (minY + maxY) * 0.5;
  const queryR = Math.min(10.0, Math.max(maxX - minX, maxY - minY) * 0.65 + 2.2);
  const erasedSet = new Set<number>(erasedIndices);
  const cands: { x: number; y: number; z: number; r: number; g: number; b: number; inten: number }[] = [];
  for (const idx of spatialIndex.radiusQuery(cx, cy, minZ, queryR)) {
    if (erasedSet.has(idx) || erasedMask?.[idx]) continue;
    const o = idx * 3, x = pos[o], y = pos[o + 1];
    if (occupied.has(`${Math.floor(x / cellStep)},${Math.floor(y / cellStep)}`)) continue;
    if (x < minX - 1.9 || x > maxX + 1.9 || y < minY - 1.9 || y > maxY + 1.9) continue;
    cands.push({ x, y, z: pos[o + 2], r: rgb[o], g: rgb[o + 1], b: rgb[o + 2], inten: inten[idx] });
  }
  if (cands.length < 8) return null;

  cands.sort((a, b) => a.z - b.z);
  const ringPts = cands.slice(0, Math.max(8, Math.min(4000, Math.ceil(cands.length * 0.35))));
  let sxx = 1e-4, sxy = 0, sx1 = 0, syy = 1e-4, sy1 = 0, s11 = 1e-4, b0 = 0, b1 = 0, b2 = 0;
  for (const p of ringPts) {
    const dx = p.x - cx, dy = p.y - cy;
    sxx += dx * dx; sxy += dx * dy; sx1 += dx; syy += dy * dy; sy1 += dy; s11 += 1;
    b0 += dx * p.z; b1 += dy * p.z; b2 += p.z;
  }
  const mat = [[sxx, sxy, sx1, b0], [sxy, syy, sy1, b1], [sx1, sy1, s11, b2]];
  for (let col = 0; col < 3; col++) {
    let piv = col;
    for (let r = col + 1; r < 3; r++) if (Math.abs(mat[r][col]) > Math.abs(mat[piv][col])) piv = r;
    [mat[col], mat[piv]] = [mat[piv], mat[col]];
    const diag = mat[col][col];
    if (Math.abs(diag) < 1e-9) continue;
    for (let j = col; j < 4; j++) mat[col][j] /= diag;
    for (let r = 0; r < 3; r++) if (r !== col) { const f = mat[r][col]; for (let j = col; j < 4; j++) mat[r][j] -= f * mat[col][j]; }
  }
  const coefA = Number.isFinite(mat[0][3]) ? mat[0][3] : 0;
  const coefB = Number.isFinite(mat[1][3]) ? mat[1][3] : 0;
  const coefC = Number.isFinite(mat[2][3]) ? mat[2][3] : ringPts[0].z;
  const stride = Math.max(1, Math.floor(ringPts.length / 400));
  const colorRefs = ringPts.filter((_, i) => i % stride === 0);

  const cells = Array.from(occupied.values()), ptsPerCell = cells.length > 6000 ? 1 : 2;
  const outCount = Math.min(20_000, cells.length * ptsPerCell);
  const outPos = new Float32Array(outCount * 3), outRgb = new Uint8Array(outCount * 3);
  const outInt = new Float32Array(outCount), outCls = new Uint8Array(outCount), outConf = new Float32Array(outCount);
  const cellStepPick = Math.max(1, Math.floor((cells.length * ptsPerCell) / outCount));
  let wIdx = 0;

  for (let ci = 0; ci < cells.length && wIdx < outCount; ci += cellStepPick > 1 && ptsPerCell === 1 ? cellStepPick : 1) {
    const [bx, by] = cells[ci];
    for (let sub = 0; sub < ptsPerCell && wIdx < outCount; sub++) {
      const h1 = Math.sin(bx * 12.9898 + by * 78.233 + sub * 37.719) * 43758.5453;
      const h2 = Math.sin(bx * 93.989 + by * 67.345 + sub * 11.13) * 24634.6345;
      const fx = h1 - Math.floor(h1) - 0.5, fy = h2 - Math.floor(h2) - 0.5;
      const px = bx + fx * cellStep * 0.85, py = by + fy * cellStep * 0.85;
      let ws = 0, ra = 0, ga = 0, ba = 0, ia = 0;
      for (const rp of colorRefs) {
        const w = 1.0 / ((rp.x - px) ** 2 + (rp.y - py) ** 2 + 0.08);
        ws += w; ra += w * rp.r; ga += w * rp.g; ba += w * rp.b; ia += w * rp.inten;
      }
      const po = wIdx * 3;
      outPos[po] = px; outPos[po + 1] = py; outPos[po + 2] = coefA * (px - cx) + coefB * (py - cy) + coefC + (fx + fy) * 0.002;
      outRgb[po] = Math.max(0, Math.min(255, Math.round(ra / ws + fx * 6)));
      outRgb[po + 1] = Math.max(0, Math.min(255, Math.round(ga / ws + fx * 6)));
      outRgb[po + 2] = Math.max(0, Math.min(255, Math.round(ba / ws + fy * 6)));
      outInt[wIdx] = clamp01(ia / ws + fx * 0.02); outCls[wIdx] = 2; outConf[wIdx] = 0.65;
      wIdx++;
    }
  }
  return {
    id: `infill-${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
    erasedIndices: [...erasedIndices],
    positions: outPos.subarray(0, wIdx * 3), rgb: outRgb.subarray(0, wIdx * 3),
    intensity: outInt.subarray(0, wIdx), classification: outCls.subarray(0, wIdx), confidence: outConf.subarray(0, wIdx),
  };
}

export function fitOBBFromIndices(indices: number[], positions: Float32Array): { center: Vec3; size: Vec3; yaw: number } {
  if (indices.length === 0) return { center: [0, 0, 0], size: [0.5, 0.5, 0.5], yaw: 0 };
  const { mx, my, yaw, c, s } = pcaYawXY(indices, positions);
  let minU = Infinity, maxU = -Infinity, minV = Infinity, maxV = -Infinity, minZ = Infinity, maxZ = -Infinity;
  for (const idx of indices) {
    const o = idx * 3, dx = positions[o] - mx, dy = positions[o + 1] - my, z = positions[o + 2];
    const u = dx * c + dy * s, v = -dx * s + dy * c;
    if (u < minU) minU = u; if (u > maxU) maxU = u;
    if (v < minV) minV = v; if (v > maxV) maxV = v;
    if (z < minZ) minZ = z; if (z > maxZ) maxZ = z;
  }
  const cu = (minU + maxU) * 0.5, cv = (minV + maxV) * 0.5;
  return {
    center: [mx + cu * c - cv * s, my + cu * s + cv * c, (minZ + maxZ) * 0.5],
    size: [Math.max(0.15, maxU - minU), Math.max(0.15, maxV - minV), Math.max(0.15, maxZ - minZ)],
    yaw,
  };
}

export function fitPolygonFromIndices(indices: number[], positions: Float32Array): Vec3[] {
  if (indices.length < 3) return [];
  const step = Math.max(1, Math.floor(indices.length / 4000));
  const pts: Vec3[] = [];
  for (let i = 0; i < indices.length; i += step) {
    const o = indices[i] * 3;
    pts.push([positions[o], positions[o + 1], positions[o + 2]]);
  }
  pts.sort((a, b) => (a[0] === b[0] ? a[1] - b[1] : a[0] - b[0]));
  const cross = (o: Vec3, a: Vec3, b: Vec3) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
  const lower: Vec3[] = [], upper: Vec3[] = [];
  for (const p of pts) { while (lower.length >= 2 && cross(lower[lower.length - 2], lower[lower.length - 1], p) <= 0) lower.pop(); lower.push(p); }
  for (let i = pts.length - 1; i >= 0; i--) { while (upper.length >= 2 && cross(upper[upper.length - 2], upper[upper.length - 1], pts[i]) <= 0) upper.pop(); upper.push(pts[i]); }
  lower.pop(); upper.pop();
  const hull = lower.concat(upper);
  if (hull.length <= 16) return hull;
  const dec = Math.ceil(hull.length / 16);
  return hull.filter((_, i) => i % dec === 0).slice(0, 16);
}

export function fitPolylineFromIndices(indices: number[], positions: Float32Array): Vec3[] {
  const k = indices.length;
  if (k < 2) return [];
  const { mx, my, c, s } = pcaYawXY(indices, positions);
  let minU = Infinity, maxU = -Infinity;
  const proj = new Float32Array(k);
  for (let i = 0; i < k; i++) {
    const o = indices[i] * 3, u = (positions[o] - mx) * c + (positions[o + 1] - my) * s;
    proj[i] = u; if (u < minU) minU = u; if (u > maxU) maxU = u;
  }
  const span = maxU - minU;
  if (span < 0.05) return [fitOBBFromIndices(indices, positions).center];
  const bins = Math.min(14, Math.max(6, Math.round(span / 0.45)));
  const sx = new Float64Array(bins), sy = new Float64Array(bins), sz = new Float64Array(bins), cnt = new Int32Array(bins);
  for (let i = 0; i < k; i++) {
    const b = Math.min(bins - 1, Math.max(0, Math.floor(((proj[i] - minU) / span) * bins))), o = indices[i] * 3;
    sx[b] += positions[o]; sy[b] += positions[o + 1]; sz[b] += positions[o + 2]; cnt[b]++;
  }
  const out: Vec3[] = [];
  for (let b = 0; b < bins; b++) if (cnt[b] > 0) out.push([sx[b] / cnt[b], sy[b] / cnt[b], sz[b] / cnt[b]]);
  return out;
}
