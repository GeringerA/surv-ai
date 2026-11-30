import { GeometricAnnotationDTO } from "@/lib/api";
import { Vec3 } from "@/lib/spatial";

export interface OsnapHit {
  point: Vec3;
  kind: "endpoint" | "midpoint";
  geomId: string;
  label: string;
}

/**
 * Civil-3D-style Object Snap (OSNAP) against existing CAD vertices (END),
 * segment midpoints (MID), and OBB center anchors.
 */
export function findCadOsnap(
  rayOrigin: Vec3,
  rayDir: Vec3,
  geometries: GeometricAnnotationDTO[],
  maxPerpDist: number,
  excludeGeomId?: string
): OsnapHit | null {
  let bestHit: OsnapHit | null = null;
  let bestScore = Infinity;

  const checkCandidate = (
    pt: Vec3,
    kind: "endpoint" | "midpoint",
    geomId: string,
    label: string
  ) => {
    const vx = pt[0] - rayOrigin[0];
    const vy = pt[1] - rayOrigin[1];
    const vz = pt[2] - rayOrigin[2];
    const proj = vx * rayDir[0] + vy * rayDir[1] + vz * rayDir[2];
    if (proj <= 0) return;
    const d2 = Math.max(0, vx * vx + vy * vy + vz * vz - proj * proj);
    const perp = Math.sqrt(d2);
    if (perp > maxPerpDist) return;

    // Slight bias favoring END over MID when overlapping
    const score = kind === "endpoint" ? perp : perp * 1.15;
    if (score < bestScore) {
      bestScore = score;
      bestHit = { point: pt, kind, geomId, label };
    }
  };

  for (const g of geometries) {
    if (excludeGeomId && g.id === excludeGeomId) continue;

    if (g.annotation_type === "polyline" || g.annotation_type === "polygon") {
      const verts = g.geometry.vertices || [];
      for (const v of verts) {
        checkCandidate(v, "endpoint", g.id, g.label);
      }
      const segCount = g.annotation_type === "polygon" ? verts.length : verts.length - 1;
      for (let i = 0; i < segCount; i++) {
        const a = verts[i];
        const b = verts[(i + 1) % verts.length];
        checkCandidate(
          [(a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5, (a[2] + b[2]) * 0.5],
          "midpoint",
          g.id,
          g.label
        );
      }
    } else if (g.annotation_type === "obb" && g.geometry.center && g.geometry.size) {
      const c = g.geometry.center;
      const s = g.geometry.size;
      checkCandidate([c[0], c[1], c[2] - s[2] * 0.5], "endpoint", g.id, g.label);
      checkCandidate(c, "midpoint", g.id, g.label);
    }
  }

  return bestHit;
}

/**
 * Civil-3D ORTHO (F8) constraint: lock segment horizontally along East/West (+X)
 * or North/South (+Y) from anchor, preserving candidate elevation Z.
 */
export function applyOrthoConstraint(anchor: Vec3, candidate: Vec3): Vec3 {
  const dx = Math.abs(candidate[0] - anchor[0]);
  const dy = Math.abs(candidate[1] - anchor[1]);
  if (dx >= dy) {
    return [candidate[0], anchor[1], candidate[2]];
  }
  return [anchor[0], candidate[1], candidate[2]];
}
