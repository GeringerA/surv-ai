"use client";

import React from "react";
import { useViewerStore } from "@/stores/viewerStore";

export function ScanPlaneFX() {
  const running = useViewerStore((s) => s.inference.running);
  const scanX = useViewerStore((s) => s.inference.scanX);

  if (!running || scanX === null) return null;

  return (
    <mesh position={[scanX, 0, 5.5]}>
      <boxGeometry args={[0.22, 46, 14]} />
      <meshBasicMaterial color="#d97706" transparent opacity={0.32} depthWrite={false} />
    </mesh>
  );
}
