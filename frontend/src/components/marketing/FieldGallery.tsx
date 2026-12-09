"use client";

import React, { useState } from "react";

const GALLERY_ITEMS = [
  {
    id: "xnw_hero",
    tab: "X_NW_02 4-Line",
    src: "/demo/X_NW_02_hero.png",
    title: "Held-Out Urban Curb Tile (X_NW_02)",
    caption: "4-line extraction (EOP amber, FL cyan, TOC emerald, BOC magenta) overlaid on dense mobile SLAM LiDAR. Note: g72-bayes-46 V3 pipeline preview; Gen-8 g8-bayes-110 reaches 80.9% F1 @ 0.49 ft (0.49 sft · 15 cm).",
  },
  {
    id: "xnw_profile",
    tab: "1:1 Curb Cut",
    src: "/demo/X_NW_02_side_profile.png",
    title: "1:1 True-Scale Transverse Section",
    caption: "Vertical curb reveal (0.512 ft · 0.512 sft · 15.6 cm) and head thickness (0.538 ft · 0.538 sft · 16.4 cm) resolved before committing CAD polylines.",
  },
  {
    id: "xnw_sem",
    tab: "2-Stage Semantic",
    src: "/demo/X_NW_01_semantic_pipeline.png",
    title: "PTv3 + Bare-Earth DTM Feature Separation",
    caption: "Stage 1 semantic segmentation + MDSFormer height-above-bare-earth isolates pavement, gutter flowline, curb head, and sidewalk surfaces.",
  },
  {
    id: "vw03_hero",
    tab: "V_W_03 Unseen",
    src: "/demo/V_W_03_hero.png",
    title: "Unseen Multi-Driveway Tile (V_W_03)",
    caption: "Clean breakline termination across driveway aprons without spurious gutter bridges.",
  },
  {
    id: "alta_sheet",
    tab: "ALTA 48m Corridor",
    src: "/demo/co_springs_48m_corridor_alta_sheet.png",
    title: "ALTA/NSPS Topo Plan Sheet (157.5 ft · 157.5 sft · 48 m)",
    caption: "157.5 ft (157.5 sft · 48 m) corridor vectorized into National CAD Standard layers (V-TOPO-CURB-*, V-TOPO-DRVW, C-TOPO-MAJR/MINR, V-VEGE-TREE).",
  },
] as const;

export function FieldGallery() {
  const [activeId, setActiveId] = useState<string>(GALLERY_ITEMS[0].id);
  const current = GALLERY_ITEMS.find((item) => item.id === activeId) || GALLERY_ITEMS[0];

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap gap-2">
        {GALLERY_ITEMS.map((item) => (
          <button
            key={item.id}
            type="button"
            onClick={() => setActiveId(item.id)}
            className={`rounded-md border px-3 py-1.5 font-mono text-xs font-medium transition-colors ${
              activeId === item.id
                ? "border-emerald-400/60 bg-emerald-400/15 text-emerald-300"
                : "border-white/10 bg-[#0d1017] text-zinc-400 hover:border-white/25 hover:text-zinc-200"
            }`}
          >
            {item.tab}
          </button>
        ))}
      </div>

      <div className="overflow-hidden rounded-xl border border-white/[0.1] bg-[#0a0d13]">
        <div className="aspect-[16/9] w-full overflow-hidden bg-black">
          <img src={current.src} alt={current.title} className="h-full w-full object-contain" />
        </div>
        <div className="flex flex-col justify-between gap-2 border-t border-white/[0.08] px-5 py-4 sm:flex-row sm:items-center">
          <div>
            <h3 className="text-sm font-semibold text-zinc-100">{current.title}</h3>
            <p className="mt-1 max-w-3xl text-xs leading-relaxed text-zinc-400">{current.caption}</p>
          </div>
          <span className="shrink-0 rounded border border-white/10 bg-black/50 px-2.5 py-1 font-mono text-[10px] text-zinc-400">
            Local SLAM (ft · sft · m)
          </span>
        </div>
      </div>
    </div>
  );
}
