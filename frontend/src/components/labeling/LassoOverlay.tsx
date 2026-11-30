"use client";

import React, { useRef, useState } from "react";
import { runLassoSelection } from "@/lib/lassoBridge";
import { useLabelStore } from "@/stores/labelStore";
import { useViewerStore } from "@/stores/viewerStore";

export function LassoOverlay() {
  const activeTool = useViewerStore((s) => s.activeTool);
  const activeClass = useLabelStore((s) => s.activeClass);
  const brushMode = useLabelStore((s) => s.brushMode);
  const applyPointLabels = useLabelStore((s) => s.applyPointLabels);

  const [pts, setPts] = useState<[number, number][]>([]);
  const drawingRef = useRef(false);
  const svgRef = useRef<SVGSVGElement | null>(null);

  if (activeTool !== "lasso") return null;

  const getLocalXY = (e: React.PointerEvent): [number, number] => {
    const rect = svgRef.current?.getBoundingClientRect();
    if (!rect) return [e.clientX, e.clientY];
    return [e.clientX - rect.left, e.clientY - rect.top];
  };

  const onDown = (e: React.PointerEvent) => {
    if (e.button !== 0) return;
    drawingRef.current = true;
    setPts([getLocalXY(e)]);
  };

  const onMove = (e: React.PointerEvent) => {
    if (!drawingRef.current) return;
    setPts((prev) => [...prev, getLocalXY(e)]);
  };

  const onUp = () => {
    if (!drawingRef.current) return;
    drawingRef.current = false;
    if (pts.length >= 3) {
      const selected = runLassoSelection(pts);
      if (selected.length > 0) {
        applyPointLabels(selected, brushMode === "erase" ? 0 : activeClass, true);
      }
    }
    setPts([]);
  };

  const polyStr = pts.map((p) => `${p[0]},${p[1]}`).join(" ");

  return (
    <svg
      ref={svgRef}
      onPointerDown={onDown}
      onPointerMove={onMove}
      onPointerUp={onUp}
      className="absolute inset-0 z-20 h-full w-full cursor-crosshair"
    >
      {pts.length >= 2 && (
        <polygon
          points={polyStr}
          fill="rgba(217, 119, 6, 0.16)"
          stroke="#f59e0b"
          strokeWidth={1.8}
          strokeDasharray="5,4"
        />
      )}
    </svg>
  );
}
