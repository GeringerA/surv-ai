export type SurveyUnit = "m" | "us_ft" | "intl_ft";

export const METERS_PER_UNIT: Record<SurveyUnit, number> = { m: 1.0, us_ft: 1200 / 3937, intl_ft: 0.3048 };

export const UNIT_META: Record<SurveyUnit, { short: string; label: string; tooltip: string }> = {
  m: { short: "m", label: "Meters", tooltip: "SI Meters (1.0000 m)" },
  us_ft: { short: "sft", label: "US Survey Foot", tooltip: "US Survey Foot (1 sft = 1200/3937 m ≈ 0.30480061 m)" },
  intl_ft: { short: "ft", label: "International Foot", tooltip: "International Foot (1 ft = 0.3048 m exact)" },
};

export const normalizeSurveyUnit = (unit?: string | null): SurveyUnit =>
  unit === "us_ft" || unit === "intl_ft" || unit === "m" ? unit : "m";
export const fromMeters = (meters: number, unit: SurveyUnit) => meters / METERS_PER_UNIT[unit];
export const toMeters = (value: number, unit: SurveyUnit) => value * METERS_PER_UNIT[unit];
export const formatLength = (meters: number, unit: SurveyUnit, decimals = 2) =>
  `${fromMeters(meters, unit).toFixed(decimals)} ${UNIT_META[unit].short}`;
export const formatError = (meters: number, unit: SurveyUnit) => formatLength(meters, unit, 3);
export const formatCoord = (meters: number, unit: SurveyUnit, decimals = 3) => fromMeters(meters, unit).toFixed(decimals);
export const formatArea = (m2: number, unit: SurveyUnit) =>
  `${(m2 / METERS_PER_UNIT[unit] ** 2).toFixed(1)} ${UNIT_META[unit].short}²`;

export type FitQualityGrade = "tight" | "acceptable" | "loose" | "unverified";

const GRADE_MAP: Record<string, { label: string; badgeClass: string; textClass: string }> = {
  tight: { label: "TIGHT", badgeClass: "border-emerald-600/50 bg-emerald-600/15 text-emerald-400", textClass: "text-emerald-400" },
  acceptable: { label: "OK", badgeClass: "border-amber-600/50 bg-amber-600/15 text-amber-400", textClass: "text-amber-400" },
  loose: { label: "LOOSE", badgeClass: "border-rose-500/50 bg-rose-500/15 text-rose-400", textClass: "text-rose-400" },
};

export const fitGradeStyle = (grade?: string) =>
  GRADE_MAP[grade || ""] || { label: "UNVERIFIED", badgeClass: "border-[#323238] bg-[#141416] text-zinc-400", textClass: "text-zinc-400" };

export function formatBearing(dx: number, dy: number): string {
  if (Math.hypot(dx, dy) < 1e-6) return `N 00°00'00" E`;
  const az = ((Math.atan2(dx, dy) * 180) / Math.PI + 360) % 360;
  const ns = az <= 90 || az > 270 ? "N" : "S";
  const ew = az <= 180 ? "E" : "W";
  const qd = az <= 90 ? az : az <= 180 ? 180 - az : az <= 270 ? az - 180 : 360 - az;
  let d = Math.floor(qd), m = Math.floor((qd - d) * 60), s = Math.round(((qd - d) * 60 - m) * 60);
  if (s >= 60) { s = 0; m++; }
  if (m >= 60) { m = 0; d++; }
  const p2 = (n: number) => String(n).padStart(2, "0");
  return `${ns} ${p2(d)}°${p2(m)}'${p2(s)}" ${ew}`;
}
