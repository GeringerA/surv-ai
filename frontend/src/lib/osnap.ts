import { GeometricAnnotationDTO } from "@/lib/api";
import { Vec3 } from "@/lib/spatial";

export interface OsnapHit {
  point: Vec3;
  kind: "endpoint" | "midpoint";
  geomId: string;
  label: string;
}

export function findCadOsnap(
  rayOrigin: Vec3,
  rayDir: Vec3,
  geometries: GeometricAnnotationDTO[],
  maxPerpDist: number,
  excludeGeomId?: string
): OsnapHit | null {
  let bestHit: OsnapHit | null = null, bestScore = Infinity;
  const check = (pt: Vec3, kind: "endpoint" | "midpoint", geomId: string, label: string) => {
    const vx = pt[0] - rayOrigin[0], vy = pt[1] - rayOrigin[1], vz = pt[2] - rayOrigin[2];
    const proj = vx * rayDir[0] + vy * rayDir[1] + vz * rayDir[2];
    if (proj <= 0) return;
    const perp = Math.sqrt(Math.max(0, vx * vx + vy * vy + vz * vz - proj * proj));
    if (perp > maxPerpDist) return;
    const score = kind === "endpoint" ? perp : perp * 1.15;
    if (score < bestScore) { bestScore = score; bestHit = { point: pt, kind, geomId, label }; }
  };

  for (const g of geometries) {
    if (excludeGeomId && g.id === excludeGeomId) continue;
    if (g.annotation_type === "polyline" || g.annotation_type === "polygon") {
      const verts = g.geometry.vertices || [];
      for (const v of verts) check(v, "endpoint", g.id, g.label);
      const segs = g.annotation_type === "polygon" ? verts.length : verts.length - 1;
      for (let i = 0; i < segs; i++) {
        const a = verts[i], b = verts[(i + 1) % verts.length];
        check([(a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5, (a[2] + b[2]) * 0.5], "midpoint", g.id, g.label);
      }
    } else if (g.annotation_type === "obb" && g.geometry.center && g.geometry.size) {
      const c = g.geometry.center, s = g.geometry.size;
      check([c[0], c[1], c[2] - s[2] * 0.5], "endpoint", g.id, g.label);
      check(c, "midpoint", g.id, g.label);
    }
  }
  return bestHit;
}

export const applyOrthoConstraint = (anchor: Vec3, cand: Vec3): Vec3 =>
  Math.abs(cand[0] - anchor[0]) >= Math.abs(cand[1] - anchor[1])
    ? [cand[0], anchor[1], cand[2]]
    : [anchor[0], cand[1], cand[2]];
