"use client";

import React, { useMemo } from "react";
import { X } from "lucide-react";

import { CLASS_BY_ID } from "@/lib/classes";
import { Vec3 } from "@/lib/spatial";
import { fitGradeStyle, formatCoord, formatError, formatLength } from "@/lib/units";
import { useLabelStore } from "@/stores/labelStore";
import { useViewerStore } from "@/stores/viewerStore";

export function ProfileSliceDrawer() {
  const profileSlice = useViewerStore((s) => s.profileSlice);
  const closeProfileSlice = useViewerStore((s) => s.closeProfileSlice);
  const setProfileSliceMode = useViewerStore((s) => s.setProfileSliceMode);
  const setProfileSliceWidth = useViewerStore((s) => s.setProfileSliceWidth);
  const cloudData = useViewerStore((s) => s.cloudData);
  const displayUnit = useViewerStore((s) => s.displayUnit);
  const geometries = useLabelStore((s) => s.geometries);

  const sliceData = useMemo(() => {
    if (!profileSlice?.open || !cloudData) return null;

    const a = profileSlice.start;
    const b = profileSlice.end;
    let p0: Vec3 = a;
    let p1: Vec3 = b;

    if (profileSlice.mode === "cross") {
      const mx = (a[0] + b[0]) * 0.5;
      const my = (a[1] + b[1]) * 0.5;
      const mz = (a[2] + b[2]) * 0.5;
      const dx = b[0] - a[0];
      const dy = b[1] - a[1];
      const len = Math.hypot(dx, dy) || 1;
      const px = -dy / len;
      const py = dx / len;
      p0 = [mx - px * 6, my - py * 6, mz];
      p1 = [mx + px * 6, my + py * 6, mz];
    }

    const ux = p1[0] - p0[0];
    const uy = p1[1] - p0[1];
    const segLen = Math.max(0.5, Math.hypot(ux, uy));
    const dx = ux / segLen;
    const dy = uy / segLen;
    const halfW = profileSlice.widthM * 0.5;

    const pos = cloudData.positions;
    const cls = cloudData.classification;
    const pts: { s: number; z: number; color: string }[] = [];
    let minZ = Infinity;
    let maxZ = -Infinity;

    const step = cloudData.pointCount > 120000 ? 2 : 1;
    for (let i = 0; i < cloudData.pointCount; i += step) {
      const vx = pos[i * 3] - p0[0];
      const vy = pos[i * 3 + 1] - p0[1];
      const s = vx * dx + vy * dy;
      if (s < -0.5 || s > segLen + 0.5) continue;
      const perp = Math.abs(-vx * dy + vy * dx);
      if (perp > halfW) continue;
      const z = pos[i * 3 + 2];
      if (z < minZ) minZ = z;
      if (z > maxZ) maxZ = z;
      pts.push({
        s,
        z,
        color: CLASS_BY_ID[cls[i]]?.hexColor || "#64748b",
      });
      if (pts.length >= 2400) break;
    }

    const targetGeom = geometries.find((g) => g.id === profileSlice.geomId) || null;
    const cadCurve: { s: number; z: number }[] = [];
    if (targetGeom?.geometry.vertices) {
      for (const v of targetGeom.geometry.vertices) {
        const vx = v[0] - p0[0];
        const vy = v[1] - p0[1];
        const s = vx * dx + vy * dy;
        if (v[2] < minZ) minZ = v[2];
        if (v[2] > maxZ) maxZ = v[2];
        cadCurve.push({ s, z: v[2] });
      }
    } else if (targetGeom?.geometry.center && targetGeom.geometry.size) {
      const c = targetGeom.geometry.center;
      const sz = targetGeom.geometry.size;
      const vx = c[0] - p0[0];
      const vy = c[1] - p0[1];
      const s = vx * dx + vy * dy;
      const z0 = c[2] - sz[2] * 0.5;
      const z1 = c[2] + sz[2] * 0.5;
      if (z0 < minZ) minZ = z0;
      if (z1 > maxZ) maxZ = z1;
      cadCurve.push({ s, z: z0 }, { s, z: z1 });
    }

    if (!Number.isFinite(minZ)) {
      minZ = 0;
      maxZ = 10;
    }
    const zPad = Math.max(0.5, (maxZ - minZ) * 0.12);
    return {
      segLen,
      minZ: minZ - zPad,
      maxZ: maxZ + zPad,
      pts,
      cadCurve,
      targetFit: targetGeom?.attributes?.fit || null,
    };
  }, [profileSlice, cloudData, geometries]);

  if (!profileSlice?.open || !sliceData) return null;

  const W = 720;
  const H = 148;
  const padL = 52;
  const padR = 16;
  const padT = 10;
  const padB = 22;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  const toX = (s: number) => padL + ((s + 0.5) / (sliceData.segLen + 1.0)) * plotW;
  const toY = (z: number) =>
    padT + (1 - (z - sliceData.minZ) / Math.max(0.1, sliceData.maxZ - sliceData.minZ)) * plotH;

  const cadPath = sliceData.cadCurve.map((p) => `${toX(p.s).toFixed(1)},${toY(p.z).toFixed(1)}`).join(" ");
  const rmseZ = sliceData.targetFit?.rmse_z_m ?? 0;
  const cadUpperPath =
    rmseZ > 0.002 && sliceData.cadCurve.length >= 2
      ? sliceData.cadCurve.map((p) => `${toX(p.s).toFixed(1)},${toY(p.z + rmseZ).toFixed(1)}`).join(" ")
      : "";
  const cadLowerPath =
    rmseZ > 0.002 && sliceData.cadCurve.length >= 2
      ? sliceData.cadCurve.map((p) => `${toX(p.s).toFixed(1)},${toY(p.z - rmseZ).toFixed(1)}`).join(" ")
      : "";
  const fitGrade = sliceData.targetFit ? fitGradeStyle(sliceData.targetFit.quality_grade) : null;

  return (
    <div className="pointer-events-auto absolute right-2.5 bottom-2.5 left-2.5 z-30 rounded-sm border border-[#2e2e33] bg-[#0a0a0a] p-2.5">
      <div className="mb-2 flex flex-wrap items-center justify-between gap-2 text-xs">
        <div className="flex items-center gap-2.5">
          <span className="font-mono text-[11px] font-semibold uppercase text-amber-400">
            2D Elevation Profile
          </span>
          <span className="font-mono text-[11px] text-zinc-200">{profileSlice.label}</span>
          <span className="rounded-sm border border-[#222225] bg-[#111113] px-2 py-0.5 font-mono text-[10px] text-emerald-400 tabular-nums">
            {sliceData.pts.length} pts
          </span>
          {sliceData.targetFit && fitGrade && (
            <span className={`rounded-sm border px-2 py-0.5 font-mono text-[10px] tabular-nums ${fitGrade.badgeClass}`}>
              RMSE Z ±{formatError(sliceData.targetFit.rmse_z_m, displayUnit)} • Max{" "}
              {formatError(sliceData.targetFit.max_err_m, displayUnit)}
            </span>
          )}
        </div>

        <div className="flex items-center gap-3">
          <div className="flex rounded-sm border border-[#222225] bg-black p-0.5 font-mono text-[10px]">
            <button
              onClick={() => setProfileSliceMode("longitudinal")}
              className={`rounded-sm px-2 py-0.5 ${
                profileSlice.mode === "longitudinal" ? "bg-amber-600/20 text-amber-400" : "text-zinc-400"
              }`}
            >
              Along Feature
            </button>
            <button
              onClick={() => setProfileSliceMode("cross")}
              className={`rounded-sm px-2 py-0.5 ${
                profileSlice.mode === "cross" ? "bg-amber-600/20 text-amber-400" : "text-zinc-400"
              }`}
            >
              Cross-Section
            </button>
          </div>

          <label className="flex items-center gap-1.5 font-mono text-[10px] text-zinc-400">
            Width {formatLength(profileSlice.widthM, displayUnit, 1)}
            <input
              type="range"
              min={0.4}
              max={4.0}
              step={0.2}
              value={profileSlice.widthM}
              onChange={(e) => setProfileSliceWidth(parseFloat(e.target.value))}
              className="w-16 accent-amber-600"
            />
          </label>

          <button
            onClick={closeProfileSlice}
            className="rounded-sm p-1 text-zinc-400 hover:bg-[#141416] hover:text-zinc-100"
          >
            <X className="h-3.5 w-3.5" />
          </button>
        </div>
      </div>

      <svg viewBox={`0 0 ${W} ${H}`} className="h-36 w-full rounded-sm border border-[#222225] bg-black">
        {[0, 0.5, 1].map((frac) => {
          const zVal = sliceData.minZ + frac * (sliceData.maxZ - sliceData.minZ);
          const y = toY(zVal);
          return (
            <g key={frac}>
              <line x1={padL} y1={y} x2={W - padR} y2={y} stroke="#1f1f23" strokeDasharray="3,3" />
              <text x={4} y={y + 3} fill="#71717a" fontSize="9" fontFamily="monospace">
                {formatLength(zVal, displayUnit, 1)}
              </text>
            </g>
          );
        })}

        {sliceData.pts.map((p, idx) => (
          <circle key={idx} cx={toX(p.s)} cy={toY(p.z)} r={1.8} fill={p.color} opacity={0.85} />
        ))}

        {cadUpperPath && (
          <polyline
            points={cadUpperPath}
            fill="none"
            stroke="#fbbf24"
            strokeOpacity={0.45}
            strokeWidth={1}
            strokeDasharray="3,3"
          />
        )}
        {cadLowerPath && (
          <polyline
            points={cadLowerPath}
            fill="none"
            stroke="#fbbf24"
            strokeOpacity={0.45}
            strokeWidth={1}
            strokeDasharray="3,3"
          />
        )}

        {sliceData.cadCurve.length >= 2 && (
          <polyline points={cadPath} fill="none" stroke="#f59e0b" strokeWidth={2.2} />
        )}
        {sliceData.cadCurve.map((p, idx) => (
          <circle
            key={`cad-${idx}`}
            cx={toX(p.s)}
            cy={toY(p.z)}
            r={3.5}
            fill="#ffffff"
            stroke="#d97706"
            strokeWidth={1.5}
          />
        ))}

        <text x={padL} y={H - 5} fill="#71717a" fontSize="9" fontFamily="monospace">
          {formatCoord(0, displayUnit, 1)}
        </text>
        <text x={W - padR - 46} y={H - 5} fill="#71717a" fontSize="9" fontFamily="monospace">
          {formatLength(sliceData.segLen, displayUnit, 1)}
        </text>
      </svg>
    </div>
  );
}
