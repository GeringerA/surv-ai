/**
 * Flat CSR Typed-Array 3D Spatial Hash Index for 2M+ points:
 * sub-millisecond point painting, nearest snapping, orthogonal corner snapping, and tight OBB auto-fitting.
 */

export type Vec3 = [number, number, number];

export class SpatialIndex {
  private readonly positions: Float32Array;
  private readonly count: number;
  public readonly cellSize: number;
  public readonly boundsMin: Vec3;
  public readonly boundsMax: Vec3;
  public readonly diagonal: number;

  private readonly minX: number;
  private readonly minY: number;
  private readonly minZ: number;
  private readonly bucketMap: Map<number, number>;
  private readonly bucketOffsets: Int32Array;
  private readonly sortedIndices: Int32Array;

  constructor(positions: Float32Array, requestedCellSize = 1.25, maxIndexedPoints = Infinity) {
    this.positions = positions;
    this.count = Math.floor(positions.length / 3);

    let minX = Infinity, minY = Infinity, minZ = Infinity;
    let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
    const step = this.count > 500_000 ? Math.max(1, Math.floor(this.count / 500_000)) : 1;
    for (let i = 0; i < this.count; i += step) {
      const o = i * 3, x = positions[o], y = positions[o + 1], z = positions[o + 2];
      if (x < minX) minX = x; if (x > maxX) maxX = x;
      if (y < minY) minY = y; if (y > maxY) maxY = y;
      if (z < minZ) minZ = z; if (z > maxZ) maxZ = z;
    }
    if (this.count === 0 || !Number.isFinite(minX)) { minX = minY = minZ = -10; maxX = maxY = maxZ = 10; }

    this.boundsMin = [minX, minY, minZ];
    this.boundsMax = [maxX, maxY, maxZ];
    this.minX = minX; this.minY = minY; this.minZ = minZ;
    const spanX = Math.max(1, maxX - minX), spanY = Math.max(1, maxY - minY), spanZ = Math.max(1, maxZ - minZ);
    this.diagonal = Math.hypot(spanX, spanY, spanZ);
    this.cellSize = Math.max(requestedCellSize, Math.max(spanX, spanY, spanZ) / 220);

    const indexStep = Number.isFinite(maxIndexedPoints) && this.count > maxIndexedPoints ? Math.max(1, Math.ceil(this.count / maxIndexedPoints)) : 1;
    const indexedCount = indexStep === 1 ? this.count : Math.ceil(this.count / indexStep);
    this.bucketMap = new Map();
    const sampled = new Int32Array(indexedCount), cellBuckets = new Int32Array(indexedCount), counts: number[] = [];

    let s = 0;
    for (let i = 0; i < this.count; i += indexStep) {
      const o = i * 3;
      const k = this.key(
        this.clampCoord(Math.floor((positions[o] - minX) / this.cellSize)),
        this.clampCoord(Math.floor((positions[o + 1] - minY) / this.cellSize)),
        this.clampCoord(Math.floor((positions[o + 2] - minZ) / this.cellSize))
      );
      sampled[s] = i;
      let bId = this.bucketMap.get(k);
      if (bId === undefined) { bId = counts.length; this.bucketMap.set(k, bId); counts.push(0); }
      counts[bId]++;
      cellBuckets[s++] = bId;
    }

    this.bucketOffsets = new Int32Array(counts.length + 1);
    for (let b = 0, run = 0; b < counts.length; b++) { this.bucketOffsets[b] = run; run += counts[b]; this.bucketOffsets[b + 1] = run; }
    const cursor = new Int32Array(this.bucketOffsets.subarray(0, counts.length));
    this.sortedIndices = new Int32Array(indexedCount);
    for (let j = 0; j < s; j++) this.sortedIndices[cursor[cellBuckets[j]]++] = sampled[j];
  }

  private clampCoord = (v: number) => (v < 0 ? 0 : v > 255 ? 255 : v);
  private key = (ix: number, iy: number, iz: number) => ((ix & 0xff) << 16) | ((iy & 0xff) << 8) | (iz & 0xff);
  private cellOf(x: number, y: number, z: number): [number, number, number] {
    return [Math.floor((x - this.minX) / this.cellSize), Math.floor((y - this.minY) / this.cellSize), Math.floor((z - this.minZ) / this.cellSize)];
  }
  getPoint(idx: number): Vec3 { const o = idx * 3; return [this.positions[o], this.positions[o + 1], this.positions[o + 2]]; }

  private forEachInBox(cx: number, cy: number, cz: number, span: number, cb: (idx: number, d2: number) => void) {
    const [bx, by, bz] = this.cellOf(cx, cy, cz), pos = this.positions;
    for (let dx = -span; dx <= span; dx++) {
      const ix = bx + dx; if (ix < 0 || ix > 255) continue;
      for (let dy = -span; dy <= span; dy++) {
        const iy = by + dy; if (iy < 0 || iy > 255) continue;
        for (let dz = -span; dz <= span; dz++) {
          const iz = bz + dz; if (iz < 0 || iz > 255) continue;
          const bId = this.bucketMap.get(this.key(ix, iy, iz));
          if (bId === undefined) continue;
          for (let p = this.bucketOffsets[bId], end = this.bucketOffsets[bId + 1]; p < end; p++) {
            const idx = this.sortedIndices[p], o = idx * 3;
            const px = pos[o] - cx, py = pos[o + 1] - cy, pz = pos[o + 2] - cz;
            cb(idx, px * px + py * py + pz * pz);
          }
        }
      }
    }
  }

  radiusQuery(cx: number, cy: number, cz: number, radius: number): number[] {
    const r2 = radius * radius, out: number[] = [];
    this.forEachInBox(cx, cy, cz, Math.ceil(radius / this.cellSize), (idx, d2) => { if (d2 <= r2) out.push(idx); });
    return out;
  }

  nearestPoint(
    x: number, y: number, z: number, maxDist = 2.0, classification?: Uint8Array, classFilter?: number | null
  ): { index: number; point: Vec3; dist: number } | null {
    let bestIdx = -1, bestD2 = maxDist * maxDist;
    this.forEachInBox(x, y, z, Math.min(8, Math.ceil(maxDist / this.cellSize)), (idx, d2) => {
      if (classFilter !== undefined && classFilter !== null && classification && classification[idx] !== classFilter) return;
      if (d2 < bestD2) { bestD2 = d2; bestIdx = idx; }
    });
    return bestIdx === -1 ? null : { index: bestIdx, point: this.getPoint(bestIdx), dist: Math.sqrt(bestD2) };
  }

  raycastPoint(
    origin: Vec3, dir: Vec3, maxDist = 200, hitRadius = 0.65, visibleClasses?: Record<number, boolean>,
    classification?: Uint8Array, clipZ?: [number, number], maxPointsPerBucket = 0
  ): { index: number; point: Vec3 } | null {
    let tMin = 0.004, tMax = maxDist;
    for (let a = 0; a < 3; a++) {
      const d = dir[a], o = origin[a], lo = this.boundsMin[a] - this.cellSize, hi = this.boundsMax[a] + this.cellSize;
      if (Math.abs(d) < 1e-8) { if (o < lo || o > hi) return null; }
      else {
        let t0 = (lo - o) / d, t1 = (hi - o) / d;
        if (t0 > t1) [t0, t1] = [t1, t0];
        if (t0 > tMin) tMin = t0; if (t1 < tMax) tMax = t1;
        if (tMax < tMin) return null;
      }
    }

    const step = Math.max(0.04, this.cellSize * 0.55);
    const effR = Math.max(hitRadius, this.cellSize * 0.35), pos = this.positions, visited = new Set<number>();
    let bestIdx = -1, bestRayDist = Infinity;

    for (let t = Math.max(0.004, tMin - this.cellSize), tEnd = Math.min(maxDist, tMax + this.cellSize); t <= tEnd; t += step) {
      const [bx, by, bz] = this.cellOf(origin[0] + dir[0] * t, origin[1] + dir[1] * t, origin[2] + dir[2] * t);
      if (bx < -2 || bx > 257 || by < -2 || by > 257 || bz < -2 || bz > 257) continue;

      for (let dx = -1; dx <= 1; dx++) {
        const ix = bx + dx; if (ix < 0 || ix > 255) continue;
        for (let dy = -1; dy <= 1; dy++) {
          const iy = by + dy; if (iy < 0 || iy > 255) continue;
          for (let dz = -1; dz <= 1; dz++) {
            const iz = bz + dz; if (iz < 0 || iz > 255) continue;
            const k = this.key(ix, iy, iz);
            if (visited.has(k)) continue;
            visited.add(k);
            const bId = this.bucketMap.get(k); if (bId === undefined) continue;
            const start = this.bucketOffsets[bId], end = this.bucketOffsets[bId + 1];
            const bStep = maxPointsPerBucket > 0 && end - start > maxPointsPerBucket ? Math.ceil((end - start) / maxPointsPerBucket) : 1;
            for (let p = start; p < end; p += bStep) {
              const idx = this.sortedIndices[p];
              if (classification && visibleClasses && visibleClasses[classification[idx]] === false) continue;
              const o = idx * 3, pz = pos[o + 2];
              if (clipZ && (pz < clipZ[0] || pz > clipZ[1])) continue;
              const vx = pos[o] - origin[0], vy = pos[o + 1] - origin[1], vz = pz - origin[2];
              const proj = vx * dir[0] + vy * dir[1] + vz * dir[2];
              if (proj <= 0.002) continue;
              const coneR = Math.min(effR, Math.max(0.008, proj * 0.025));
              if (vx * vx + vy * vy + vz * vz - proj * proj <= coneR * coneR && proj < bestRayDist) {
                bestRayDist = proj; bestIdx = idx;
              }
            }
          }
        }
      }
      if (bestIdx !== -1 && t > bestRayDist + this.cellSize * 2.0) break;
    }
    return bestIdx === -1 ? null : { index: bestIdx, point: this.getPoint(bestIdx) };
  }

  orthogonalSnap(prevPt: Vec3, currPt: Vec3, candidatePt: Vec3): Vec3 {
    const ux = currPt[0] - prevPt[0], uy = currPt[1] - prevPt[1], uLen = Math.hypot(ux, uy);
    if (uLen < 0.2) return candidatePt;
    const px = -uy / uLen, py = ux / uLen, vx = candidatePt[0] - currPt[0], vy = candidatePt[1] - currPt[1], vLen = Math.hypot(vx, vy);
    if (vLen < 0.2) return candidatePt;
    const dotPerp = vx * px + vy * py;
    return Math.abs(dotPerp) / vLen > 0.92 ? [currPt[0] + px * dotPerp, currPt[1] + py * dotPerp, candidatePt[2]] : candidatePt;
  }

  fitTightOBB(cx: number, cy: number, cz: number, radius = 2.2, classification?: Uint8Array, targetClass?: number): { center: Vec3; size: Vec3; yaw: number } {
    let indices = this.radiusQuery(cx, cy, cz, radius);
    if (classification && targetClass && targetClass > 0) {
      const f = indices.filter((i) => classification[i] === targetClass);
      if (f.length >= 6) indices = f;
    }
    if (indices.length < 4) return { center: [cx, cy, cz + 1.0], size: [1.0, 1.0, 2.5], yaw: 0 };

    let minZ = Infinity, maxZ = -Infinity, mx = 0, my = 0;
    for (const idx of indices) {
      const o = idx * 3, z = this.positions[o + 2];
      mx += this.positions[o]; my += this.positions[o + 1];
      if (z < minZ) minZ = z; if (z > maxZ) maxZ = z;
    }
    mx /= indices.length; my /= indices.length;
    let cxx = 0, cxy = 0, cyy = 0;
    for (const idx of indices) {
      const dx = this.positions[idx * 3] - mx, dy = this.positions[idx * 3 + 1] - my;
      cxx += dx * dx; cxy += dx * dy; cyy += dy * dy;
    }
    const yaw = 0.5 * Math.atan2(2 * cxy, cxx - cyy), ca = Math.cos(-yaw), sa = Math.sin(-yaw);
    let lminX = Infinity, lmaxX = -Infinity, lminY = Infinity, lmaxY = -Infinity;
    for (const idx of indices) {
      const dx = this.positions[idx * 3] - mx, dy = this.positions[idx * 3 + 1] - my;
      const lx = dx * ca - dy * sa, ly = dx * sa + dy * ca;
      if (lx < lminX) lminX = lx; if (lx > lmaxX) lmaxX = lx;
      if (ly < lminY) lminY = ly; if (ly > lmaxY) lmaxY = ly;
    }
    const lcx = (lminX + lmaxX) * 0.5, lcy = (lminY + lmaxY) * 0.5, cw = Math.cos(yaw), sw = Math.sin(yaw);
    return {
      center: [mx + lcx * cw - lcy * sw, my + lcx * sw + lcy * cw, (minZ + maxZ) * 0.5],
      size: [Math.max(0.35, lmaxX - lminX), Math.max(0.35, lmaxY - lminY), Math.max(0.4, maxZ - minZ)],
      yaw,
    };
  }
}
