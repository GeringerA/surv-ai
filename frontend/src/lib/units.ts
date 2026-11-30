export type SurveyUnit = "m" | "us_ft" | "intl_ft";

// Exact geodetic definitions:
// US Survey Foot = 1200 / 3937 m (~0.3048006096012192 m, 3.2808333333... sft/m)
// International Foot = 0.3048 m exact (3.2808398950... ft/m)
export const METERS_PER_UNIT: Record<SurveyUnit, number> = {
  m: 1.0,
  us_ft: 1200 / 3937,
  intl_ft: 0.3048,
};

export const UNIT_META: Record<
  SurveyUnit,
  { short: string; label: string; tooltip: string }
> = {
  m: {
    short: "m",
    label: "Meters",
    tooltip: "SI Meters (1.0000 m)",
  },
  us_ft: {
    short: "sft",
    label: "US Survey Foot",
    tooltip: "US Survey Foot (1 sft = 1200/3937 m ≈ 0.30480061 m)",
  },
  intl_ft: {
    short: "ft",
    label: "International Foot",
    tooltip: "International Foot (1 ft = 0.3048 m exact)",
  },
};

export function normalizeSurveyUnit(unit?: string | null): SurveyUnit {
  if (unit === "us_ft" || unit === "intl_ft" || unit === "m") return unit;
  return "m";
}

export function fromMeters(meters: number, unit: SurveyUnit): number {
  return meters / METERS_PER_UNIT[unit];
}

export function toMeters(value: number, unit: SurveyUnit): number {
  return value * METERS_PER_UNIT[unit];
}

export function formatLength(meters: number, unit: SurveyUnit, decimals = 2): string {
  const val = fromMeters(meters, unit);
  return `${val.toFixed(decimals)} ${UNIT_META[unit].short}`;
}

export function formatError(meters: number, unit: SurveyUnit): string {
  const val = fromMeters(meters, unit);
  return `${val.toFixed(3)} ${UNIT_META[unit].short}`;
}

export function formatCoord(meters: number, unit: SurveyUnit, decimals = 3): string {
  return fromMeters(meters, unit).toFixed(decimals);
}

export function formatArea(m2: number, unit: SurveyUnit): string {
  const f = METERS_PER_UNIT[unit];
  const converted = m2 / (f * f);
  const unitLabel = unit === "m" ? "m²" : unit === "us_ft" ? "sft²" : "ft²";
  return `${converted.toFixed(1)} ${unitLabel}`;
}

export type FitQualityGrade = "tight" | "acceptable" | "loose" | "unverified";

export function fitGradeStyle(grade?: string): {
  label: string;
  badgeClass: string;
  textClass: string;
} {
  switch (grade) {
    case "tight":
      return {
        label: "TIGHT",
        badgeClass: "border-emerald-600/50 bg-emerald-600/15 text-emerald-400",
        textClass: "text-emerald-400",
      };
    case "acceptable":
      return {
        label: "OK",
        badgeClass: "border-amber-600/50 bg-amber-600/15 text-amber-400",
        textClass: "text-amber-400",
      };
    case "loose":
      return {
        label: "LOOSE",
        badgeClass: "border-rose-500/50 bg-rose-500/15 text-rose-400",
        textClass: "text-rose-400",
      };
    default:
      return {
        label: "UNVERIFIED",
        badgeClass: "border-[#323238] bg-[#141416] text-zinc-400",
        textClass: "text-zinc-400",
      };
  }
}

/**
 * Convert horizontal vector (dx = Easting delta, dy = Northing delta)
 * into a surveyor quadrant bearing (e.g. N 45°12'30" E).
 */
export function formatBearing(dx: number, dy: number): string {
  const horiz = Math.hypot(dx, dy);
  if (horiz < 1e-6) return "N 00°00'00\" E";

  // Azimuth clockwise from North (+Y)
  let azDeg = (Math.atan2(dx, dy) * 180) / Math.PI;
  if (azDeg < 0) azDeg += 360;

  let ns: "N" | "S" = "N";
  let ew: "E" | "W" = "E";
  let quadDeg = azDeg;

  if (azDeg <= 90) {
    ns = "N";
    ew = "E";
    quadDeg = azDeg;
  } else if (azDeg <= 180) {
    ns = "S";
    ew = "E";
    quadDeg = 180 - azDeg;
  } else if (azDeg <= 270) {
    ns = "S";
    ew = "W";
    quadDeg = azDeg - 180;
  } else {
    ns = "N";
    ew = "W";
    quadDeg = 360 - azDeg;
  }

  let d = Math.floor(quadDeg);
  const minFloat = (quadDeg - d) * 60;
  let m = Math.floor(minFloat);
  let s = Math.round((minFloat - m) * 60);
  if (s >= 60) {
    s = 0;
    m += 1;
  }
  if (m >= 60) {
    m = 0;
    d += 1;
  }
  const pad2 = (n: number) => String(n).padStart(2, "0");
  return `${ns} ${pad2(d)}°${pad2(m)}'${pad2(s)}" ${ew}`;
}

