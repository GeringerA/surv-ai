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
    const c = g.geometry.center, s = g.geometry.size, hx = Math.max(3.5, s[0]);
    return { center: c, radius: Math.max(2.5, Math.hypot(s[0], s[1], s[2]) * 0.6), start: [c[0] - hx, c[1], c[2]], end: [c[0] + hx, c[1], c[2]] };
  }
  const verts = g.geometry.vertices || [];
  if (verts.length === 0) return null;
  let minX = Infinity, minY = Infinity, minZ = Infinity, maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
  for (const v of verts) {
    if (v[0] < minX) minX = v[0]; if (v[0] > maxX) maxX = v[0];
    if (v[1] < minY) minY = v[1]; if (v[1] > maxY) maxY = v[1];
    if (v[2] < minZ) minZ = v[2]; if (v[2] > maxZ) maxZ = v[2];
  }
  return {
    center: [(minX + maxX) * 0.5, (minY + maxY) * 0.5, (minZ + maxZ) * 0.5],
    radius: Math.max(3.5, Math.hypot(maxX - minX, maxY - minY, maxZ - minZ) * 0.55),
    start: verts[0],
    end: verts[verts.length - 1],
  };
}

export function focusOnGeometry(g: GeometricAnnotationDTO): void {
  const b = getGeometryCenterAndRadius(g);
  if (b) useViewerStore.getState().focusOnBounds(b.center, b.radius);
}

export function openProfileForGeometry(g: GeometricAnnotationDTO): void {
  const b = getGeometryCenterAndRadius(g);
  const ftype = g.geometry?.feature_type || "";
  const isCurbFamily = ["top_of_curb", "back_of_curb", "curb_flowline", "edge_of_pavement"].includes(ftype);
  if (b) {
    useViewerStore.getState().openProfileSlice({
      start: b.start, end: b.end, label: g.label, geomId: g.id,
      mode: g.annotation_type === "obb" || isCurbFamily ? "cross" : "longitudinal", widthM: isCurbFamily ? 1.0 : 1.6,
    });
  }
}
