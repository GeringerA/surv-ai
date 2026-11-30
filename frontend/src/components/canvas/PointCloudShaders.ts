import * as THREE from "three";
import { CLASS_DEFINITIONS } from "@/lib/classes";

export const POINT_CLOUD_VERTEX_SHADER = /* glsl */ `
  attribute vec3 aRgb;
  attribute float aIntensity;
  attribute float aClass;
  attribute float aConfidence;
  attribute float aDisagree;

  uniform float uPointSize;
  uniform float uPixelRatio;
  uniform float uClipMinZ;
  uniform float uClipMaxZ;
  uniform float uMinZ;
  uniform float uMaxZ;
  uniform int uColorMode;
  uniform float uClassVisible[11];
  uniform vec3 uClassPalette[11];
  uniform int uScanActive;
  uniform float uScanX;
  uniform float uCloudDim;
  uniform int uLimitBoxActive;
  uniform vec3 uLimitBoxMin;
  uniform vec3 uLimitBoxMax;
  uniform int uFlattenActive;
  uniform float uFlattenZ;

  varying vec3 vColor;
  varying float vDiscard;
  varying float vPtSize;

  // Turbo-inspired elevation colormap
  vec3 turboColormap(float t) {
    t = clamp(t, 0.0, 1.0);
    vec3 c0 = vec3(0.19, 0.07, 0.23);
    vec3 c1 = vec3(0.12, 0.56, 0.89);
    vec3 c2 = vec3(0.16, 0.84, 0.53);
    vec3 c3 = vec3(0.96, 0.78, 0.14);
    vec3 c4 = vec3(0.86, 0.18, 0.12);
    if (t < 0.25) return mix(c0, c1, t / 0.25);
    if (t < 0.50) return mix(c1, c2, (t - 0.25) / 0.25);
    if (t < 0.75) return mix(c2, c3, (t - 0.50) / 0.25);
    return mix(c3, c4, (t - 0.75) / 0.25);
  }

  vec3 infernoColormap(float t) {
    t = clamp(t, 0.0, 1.0);
    vec3 a = vec3(0.08, 0.05, 0.18);
    vec3 b = vec3(0.68, 0.18, 0.36);
    vec3 c = vec3(0.98, 0.72, 0.16);
    if (t < 0.5) return mix(a, b, t * 2.0);
    return mix(b, c, (t - 0.5) * 2.0);
  }

  void main() {
    vDiscard = 0.0;
    vPtSize = 1.5;

    if (position.z < uClipMinZ || position.z > uClipMaxZ) {
      vDiscard = 1.0;
      gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
      gl_PointSize = 0.0;
      return;
    }

    if (
      uLimitBoxActive == 1 &&
      (position.x < uLimitBoxMin.x ||
        position.x > uLimitBoxMax.x ||
        position.y < uLimitBoxMin.y ||
        position.y > uLimitBoxMax.y ||
        position.z < uLimitBoxMin.z ||
        position.z > uLimitBoxMax.z)
    ) {
      vDiscard = 1.0;
      gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
      gl_PointSize = 0.0;
      return;
    }

    int cid = int(clamp(aClass + 0.5, 0.0, 10.0));
    if (uClassVisible[cid] < 0.5) {
      vDiscard = 1.0;
      gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
      gl_PointSize = 0.0;
      return;
    }

    if (uColorMode == 0) {
      // RGB
      vColor = aRgb;
    } else if (uColorMode == 1) {
      // Elevation
      float normZ = (position.z - uMinZ) / max(0.01, uMaxZ - uMinZ);
      vColor = turboColormap(normZ);
    } else if (uColorMode == 2) {
      // Intensity
      vColor = infernoColormap(aIntensity);
    } else if (uColorMode == 3) {
      // Classification
      vColor = uClassPalette[cid];
    } else if (uColorMode == 4) {
      // Confidence heatmap (red = low, cyan = high)
      vColor = mix(vec3(0.94, 0.22, 0.22), vec3(0.06, 0.85, 0.92), clamp(aConfidence, 0.0, 1.0));
    } else {
      // Consensus disagreement mode (0=unlabeled slate, 1=agree emerald/dim, 2=conflict hot magenta/red)
      if (aDisagree > 1.5) {
        vColor = vec3(1.0, 0.16, 0.42);
      } else if (aDisagree > 0.5) {
        vColor = vec3(0.10, 0.52, 0.36);
      } else {
        vColor = vec3(0.24, 0.28, 0.36);
      }
    }

    // Highlight active inference scan line
    if (uScanActive == 1) {
      float dx = abs(position.x - uScanX);
      if (dx < 1.8) {
        float glow = 1.0 - (dx / 1.8);
        vColor = mix(vColor, vec3(0.96, 0.62, 0.04), glow * 0.85);
      }
    }

    vColor *= uCloudDim;

    vec3 renderPos = position;
    if (uFlattenActive == 1) {
      renderPos.z = uFlattenZ + clamp((position.z - uMinZ) * 0.0005, 0.0, 0.02);
    }

    vec4 mvPosition = modelViewMatrix * vec4(renderPos, 1.0);
    gl_Position = projectionMatrix * mvPosition;
    float dist = max(1.0, -mvPosition.z);
    vPtSize = clamp((uPointSize * uPixelRatio * 24.0) / dist, 1.4, 10.0);
    gl_PointSize = vPtSize;
  }
`;

export const POINT_CLOUD_FRAGMENT_SHADER = /* glsl */ `
  varying vec3 vColor;
  varying float vDiscard;
  varying float vPtSize;

  void main() {
    if (vDiscard > 0.5) discard;
    if (vPtSize <= 2.2) {
      gl_FragColor = vec4(vColor, 1.0);
      return;
    }
    vec2 coord = gl_PointCoord - vec2(0.5);
    float r2 = dot(coord, coord);
    if (r2 > 0.25) discard;
    float shade = 1.0 - r2 * 0.65;
    gl_FragColor = vec4(vColor * shade, 1.0);
  }
`;

export function createPointCloudMaterial(): THREE.ShaderMaterial {
  const palette = CLASS_DEFINITIONS.map(
    (c) => new THREE.Vector3(c.rgbFloat[0], c.rgbFloat[1], c.rgbFloat[2])
  );
  const visible = CLASS_DEFINITIONS.map(() => 1.0);

  return new THREE.ShaderMaterial({
    vertexShader: POINT_CLOUD_VERTEX_SHADER,
    fragmentShader: POINT_CLOUD_FRAGMENT_SHADER,
    uniforms: {
      uPointSize: { value: 3.2 },
      uPixelRatio: { value: typeof window !== "undefined" ? Math.min(window.devicePixelRatio, 1.5) : 1.0 },
      uClipMinZ: { value: -50.0 },
      uClipMaxZ: { value: 100.0 },
      uMinZ: { value: 0.0 },
      uMaxZ: { value: 12.0 },
      uColorMode: { value: 3 },
      uClassVisible: { value: visible },
      uClassPalette: { value: palette },
      uScanActive: { value: 0 },
      uScanX: { value: 0.0 },
      uCloudDim: { value: 1.0 },
      uLimitBoxActive: { value: 0 },
      uLimitBoxMin: { value: new THREE.Vector3(-1e6, -1e6, -1e6) },
      uLimitBoxMax: { value: new THREE.Vector3(1e6, 1e6, 1e6) },
      uFlattenActive: { value: 0 },
      uFlattenZ: { value: 0.0 },
    },
  });
}
