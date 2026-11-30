"use client";

import React, { useEffect, useMemo } from "react";
import * as THREE from "three";

import { useViewerStore } from "@/stores/viewerStore";

export function SurfaceMeshLayer() {
  const surfaceMesh = useViewerStore((s) => s.surfaceMesh);
  const meshVisible = useViewerStore((s) => s.meshVisible);
  const meshWireframe = useViewerStore((s) => s.meshWireframe);
  const flattenToGround = useViewerStore((s) => s.flattenToGround);
  const cloudMinZ = useViewerStore((s) => s.cloudData?.minZ ?? 0);

  const geometry = useMemo(() => {
    if (!surfaceMesh || surfaceMesh.vertexCount === 0 || surfaceMesh.triangleCount === 0) {
      return null;
    }
    const geom = new THREE.BufferGeometry();
    geom.setAttribute("position", new THREE.BufferAttribute(surfaceMesh.positions, 3));
    geom.setAttribute("normal", new THREE.BufferAttribute(surfaceMesh.normals, 3));
    geom.setAttribute("color", new THREE.BufferAttribute(surfaceMesh.colors, 3, true));
    geom.setIndex(new THREE.BufferAttribute(surfaceMesh.indices, 1));
    geom.computeBoundingSphere();
    return geom;
  }, [surfaceMesh]);

  useEffect(() => {
    return () => {
      geometry?.dispose();
    };
  }, [geometry]);

  if (!meshVisible || !geometry) return null;

  return (
    <group
      position={flattenToGround ? [0, 0, cloudMinZ] : [0, 0, 0]}
      scale={flattenToGround ? [1, 1, 0.001] : [1, 1, 1]}
    >
      <mesh
        geometry={geometry}
        position={flattenToGround ? [0, 0, -cloudMinZ] : [0, 0, 0]}
        frustumCulled={false}
      >
        <meshStandardMaterial
          vertexColors
          roughness={0.86}
          metalness={0.04}
          side={THREE.DoubleSide}
          wireframe={meshWireframe}
          polygonOffset
          polygonOffsetFactor={1}
          polygonOffsetUnits={1}
        />
      </mesh>
    </group>
  );
}
