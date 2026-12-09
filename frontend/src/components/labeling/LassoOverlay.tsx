"use client";

import React, { useEffect, useRef, useState } from "react";
import { useShallow } from "zustand/react/shallow";

import { runLassoSelection } from "@/lib/lassoBridge";
import { useLabelStore } from "@/stores/labelStore";
import { useViewerStore } from "@/stores/viewerStore";

export function LassoOverlay() {
  const activeTool = useViewerStore((s) => s.activeTool);
  const { activeClass, brushMode, applyPointLabels } = useLabelStore(
    useShallow((s) => ({ activeClass: s.activeClass, brushMode: s.brushMode, applyPointLabels: s.applyPointLabels }))
  );

  const [pts, setPts] = useState<[number, number][]>([]);
  const drawingRef = useRef(false);
  const svgRef = useRef<SVGSVGElement | null>(null);

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape" && drawingRef.current) {
        e.preventDefault(); e.stopImmediatePropagation(); e.stopPropagation();
        drawingRef.current = false; setPts([]);
        useLabelStore.getState().showHistoryToast("Cancelled lasso");
      }
    };
    window.addEventListener("keydown", onKeyDown, true);
    return () => window.removeEventListener("keydown", onKeyDown, true);
  }, []);

  if (activeTool !== "lasso") return null;

  const getLocalXY = (e: React.PointerEvent): [number, number] => {
    const rect = svgRef.current?.getBoundingClientRect();
    return rect ? [e.clientX - rect.left, e.clientY - rect.top] : [e.clientX, e.clientY];
  };

  return (
    <svg
      ref={svgRef}
      onPointerDown={(e) => {
        if (e.button !== 0) return;
        drawingRef.current = true;
        setPts([getLocalXY(e)]);
      }}
      onPointerMove={(e) => {
        if (drawingRef.current) setPts((prev) => [...prev, getLocalXY(e)]);
      }}
      onPointerUp={() => {
        if (!drawingRef.current) return;
        drawingRef.current = false;
        if (pts.length >= 3) {
          const selected = runLassoSelection(pts);
          if (selected.length > 0) applyPointLabels(selected, brushMode === "erase" ? 0 : activeClass, true);
        }
        setPts([]);
      }}
      className="absolute inset-0 z-20 h-full w-full cursor-crosshair"
    >
      {pts.length >= 2 && (
        <polygon points={pts.map((p) => `${p[0]},${p[1]}`).join(" ")} fill="rgba(217, 119, 6, 0.16)" stroke="#f59e0b" strokeWidth={1.8} strokeDasharray="5,4" />
      )}
    </svg>
  );
}
