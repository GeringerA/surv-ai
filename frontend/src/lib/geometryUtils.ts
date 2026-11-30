import { GeometricAnnotationDTO } from "@/lib/api";
import { Vec3 } from "@/lib/spatial";
import { useViewerStore } from "@/stores/viewerStore";

export function getGeometryCenterAndRadius(g: GeometricAnnotationDTO): {
  center: Vec3;
  radius: number;
  start: Vec3;
  end: Vec3;
} | null {
  if (g.annotation_type === "obb" && g.geometry.center && g.geometry.size) {
    const c = g.geometry.center;
    const s = g.geometry.size;
    const r = Math.max(2.5, Math.hypot(s[0], s[1], s[2]) * 0.6);
    const halfX = Math.max(3.5, s[0]);
    return {
      center: c,
      radius: r,
      start: [c[0] - halfX, c[1], c[2]],
      end: [c[0] + halfX, c[1], c[2]],
    };
  }
  const verts = g.geometry.vertices || [];
  if (verts.length === 0) return null;
  let minX = Infinity, minY = Infinity, minZ = Infinity;
  let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
  for (const v of verts) {
    if (v[0] < minX) minX = v[0];
    if (v[1] < minY) minY = v[1];
    if (v[2] < minZ) minZ = v[2];
    if (v[0] > maxX) maxX = v[0];
    if (v[1] > maxY) maxY = v[1];
    if (v[2] > maxZ) maxZ = v[2];
  }
  const center: Vec3 = [(minX + maxX) * 0.5, (minY + maxY) * 0.5, (minZ + maxZ) * 0.5];
  const radius = Math.max(3.5, Math.hypot(maxX - minX, maxY - minY, maxZ - minZ) * 0.55);
  return {
    center,
    radius,
    start: verts[0],
    end: verts[verts.length - 1],
  };
}

export function focusOnGeometry(g: GeometricAnnotationDTO): void {
  const bounds = getGeometryCenterAndRadius(g);
  if (!bounds) return;
  useViewerStore.getState().focusOnBounds(bounds.center, bounds.radius);
}

export function openProfileForGeometry(g: GeometricAnnotationDTO): void {
  const bounds = getGeometryCenterAndRadius(g);
  if (!bounds) return;
  useViewerStore.getState().openProfileSlice({
    start: bounds.start,
    end: bounds.end,
    label: g.label,
    geomId: g.id,
    mode: g.annotation_type === "obb" ? "cross" : "longitudinal",
    widthM: 1.6,
  });
}
