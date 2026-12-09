export const MAX_CLASSES = 32;

export interface ClassDefinition {
  id: number;
  name: string;
  shortcut: string;
  hexColor: string;
  rgbFloat: [number, number, number];
  cadLayer: string;
  isCustom?: boolean;
}

export function hexToRgbFloat(hex: string): [number, number, number] {
  const clean = hex.replace("#", "");
  if (clean.length !== 6) return [0.96, 0.45, 0.09];
  const r = parseInt(clean.slice(0, 2), 16) / 255;
  const g = parseInt(clean.slice(2, 4), 16) / 255;
  const b = parseInt(clean.slice(4, 6), 16) / 255;
  return [
    Number.isFinite(r) ? r : 0.96,
    Number.isFinite(g) ? g : 0.45,
    Number.isFinite(b) ? b : 0.09,
  ];
}

export const CLASS_DEFINITIONS: ClassDefinition[] = [
  { id: 0, name: "Unclassified", shortcut: "0", hexColor: "#64748b", rgbFloat: hexToRgbFloat("#64748b"), cadLayer: "V-MISC-UNCL" },
  { id: 1, name: "Ground", shortcut: "1", hexColor: "#a16207", rgbFloat: hexToRgbFloat("#a16207"), cadLayer: "V-TOPO-GRND" },
  { id: 2, name: "Road Surface", shortcut: "2", hexColor: "#475569", rgbFloat: hexToRgbFloat("#475569"), cadLayer: "V-ROAD-ASPH" },
  { id: 3, name: "Curb", shortcut: "3", hexColor: "#f59e0b", rgbFloat: hexToRgbFloat("#f59e0b"), cadLayer: "V-ROAD-CURB-FL" },
  { id: 4, name: "Sidewalk", shortcut: "4", hexColor: "#94a3b8", rgbFloat: hexToRgbFloat("#94a3b8"), cadLayer: "V-ROAD-SWLK" },
  { id: 5, name: "Building", shortcut: "5", hexColor: "#06b6d4", rgbFloat: hexToRgbFloat("#06b6d4"), cadLayer: "V-BLDG-OTLN" },
  { id: 6, name: "Vegetation", shortcut: "6", hexColor: "#22c55e", rgbFloat: hexToRgbFloat("#22c55e"), cadLayer: "V-SITE-VEGE" },
  { id: 7, name: "Utility Pole", shortcut: "7", hexColor: "#ec4899", rgbFloat: hexToRgbFloat("#ec4899"), cadLayer: "V-UTIL-POLE" },
  { id: 8, name: "Overhead Wire", shortcut: "8", hexColor: "#ef4444", rgbFloat: hexToRgbFloat("#ef4444"), cadLayer: "V-UTIL-OHWR" },
  { id: 9, name: "Traffic Sign", shortcut: "9", hexColor: "#eab308", rgbFloat: hexToRgbFloat("#eab308"), cadLayer: "V-ROAD-SIGN" },
  { id: 10, name: "Vehicle", shortcut: "-", hexColor: "#8b5cf6", rgbFloat: hexToRgbFloat("#8b5cf6"), cadLayer: "V-MISC-VEHC" },
];

export const CLASS_BY_ID: Record<number, ClassDefinition> = Object.fromEntries(
  CLASS_DEFINITIONS.map((c) => [c.id, c])
);

export function findClassDef(
  classes: ClassDefinition[],
  id: number
): ClassDefinition | undefined {
  return classes.find((c) => c.id === id) || CLASS_BY_ID[id];
}
