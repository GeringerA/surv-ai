import * as THREE from "three";
import { CLASS_DEFINITIONS, MAX_CLASSES } from "@/lib/classes";

export const POINT_CLOUD_VERTEX_SHADER = /* glsl */ `
  attribute vec3 aRgb;
  attribute float aIntensity;
  attribute float aClass;
  attribute float aConfidence;
  attribute float aDisagree;
  attribute float aCluster;
  attribute float aMagic;

  uniform float uPointSize;
  uniform float uPixelRatio;
  uniform float uClipMinZ;
  uniform float uClipMaxZ;
  uniform float uMinZ;
  uniform float uMaxZ;
  uniform int uColorMode;
  uniform float uClassVisible[32];
  uniform vec3 uClassPalette[32];
  uniform float uLabelOverlay;
  uniform int uBrushActive;
  uniform vec3 uBrushPos;
  uniform float uBrushRadius;
  uniform vec3 uBrushColor;
  uniform int uScanActive;
  uniform float uScanX;
  uniform float uCloudDim;
  uniform int uLimitBoxActive;
  uniform vec3 uLimitBoxMin;
  uniform vec3 uLimitBoxMax;
  uniform int uFlattenActive;
  uniform float uFlattenZ;
  uniform int uIsOrtho;
  uniform float uOrthoZoom;
  uniform int uSelClusterCount;
  uniform float uSelClusters[16];
  uniform int uCrispMode;
  uniform int uHyperZoom;
  uniform float uCrackContrast;
  uniform int uIsInterpolated;
  uniform int uShowSynthesized;
  uniform float uLodSizeBoost;

  varying vec3 vColor;
  varying float vDiscard;
  varying float vPtSize;
  varying float vHyperZoom;

  vec3 hsv2rgb(vec3 c) {
    vec4 K = vec4(1.0, 2.0 / 3.0, 1.0 / 3.0, 3.0);
    vec3 p = abs(fract(c.xxx + K.xyz) * 6.0 - K.www);
    return c.z * mix(K.xxx, clamp(p - K.xxx, 0.0, 1.0), c.y);
  }

  vec3 turboColormap(float t) {
    t = clamp(t, 0.0, 1.0);
    if (t < 0.25) return mix(vec3(0.19, 0.07, 0.23), vec3(0.12, 0.56, 0.89), t * 4.0);
    if (t < 0.50) return mix(vec3(0.12, 0.56, 0.89), vec3(0.16, 0.84, 0.53), (t - 0.25) * 4.0);
    if (t < 0.75) return mix(vec3(0.16, 0.84, 0.53), vec3(0.96, 0.78, 0.14), (t - 0.50) * 4.0);
    return mix(vec3(0.96, 0.78, 0.14), vec3(0.86, 0.18, 0.12), (t - 0.75) * 4.0);
  }

  vec3 infernoColormap(float t) {
    t = clamp(t, 0.0, 1.0);
    return t < 0.5
      ? mix(vec3(0.08, 0.05, 0.18), vec3(0.68, 0.18, 0.36), t * 2.0)
      : mix(vec3(0.68, 0.18, 0.36), vec3(0.98, 0.72, 0.16), (t - 0.5) * 2.0);
  }

  void discardPt() {
    vDiscard = 1.0;
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    gl_PointSize = 0.0;
  }

  void main() {
    vDiscard = 0.0;
    vPtSize = 1.5;
    vHyperZoom = float(uHyperZoom);

    if (aMagic > 1.5 || (uIsInterpolated == 1 && uShowSynthesized == 0 && aConfidence < 0.995) || position.z < uClipMinZ || position.z > uClipMaxZ) {
      discardPt();
      return;
    }
    if (uLimitBoxActive == 1 && (position.x < uLimitBoxMin.x || position.x > uLimitBoxMax.x || position.y < uLimitBoxMin.y || position.y > uLimitBoxMax.y || position.z < uLimitBoxMin.z || position.z > uLimitBoxMax.z)) {
      discardPt();
      return;
    }

    int cid = int(clamp(aClass + 0.5, 0.0, 31.0));
    if (uClassVisible[cid] < 0.5) {
      discardPt();
      return;
    }

    if (uColorMode == 0) vColor = min(vec3(1.0), pow(max(aRgb, vec3(0.001)), vec3(0.84)) * 1.16);
    else if (uColorMode == 1) vColor = turboColormap((position.z - uMinZ) / max(0.5, uMaxZ - uMinZ));
    else if (uColorMode == 2) vColor = infernoColormap(aIntensity);
    else if (uColorMode == 3) vColor = uClassPalette[cid];
    else if (uColorMode == 4) vColor = mix(vec3(0.94, 0.22, 0.22), vec3(0.06, 0.85, 0.92), clamp(aConfidence, 0.0, 1.0));
    else if (uColorMode == 5) vColor = aDisagree > 1.5 ? vec3(1.0, 0.16, 0.42) : aDisagree > 0.5 ? vec3(0.10, 0.52, 0.36) : vec3(0.24, 0.28, 0.36);
    else if (uColorMode == 6) {
      vColor = aCluster < 0.5 ? vec3(0.18, 0.20, 0.25) : hsv2rgb(vec3(fract(aCluster * 0.61803398875), 0.78, 0.94));
      if (uSelClusterCount > 0) {
        bool hit = false;
        for (int ci = 0; ci < 16; ci++) {
          if (ci < uSelClusterCount && abs(aCluster - uSelClusters[ci]) < 0.25) { hit = true; break; }
        }
        vColor = hit ? min(vColor * 1.18, vec3(1.0)) : vColor * 0.22;
      }
    } else {
      float relZ = clamp((position.z - uMinZ) / max(0.35, min(2.5, uMaxZ - uMinZ)), 0.0, 1.0);
      float lum = dot(aRgb, vec3(0.299, 0.587, 0.114));
      float micro = smoothstep(0.03, 0.22, fract(position.z * 5.0));
      float curbBand = smoothstep(0.01, 0.22, position.z - uMinZ);
      vec3 baseTone = mix(vec3(0.16, 0.22, 0.30), vec3(0.72, 0.86, 0.94), curbBand * 0.65 + relZ * 0.35);
      vColor = baseTone * (0.62 + 0.38 * lum) * (0.86 + 0.14 * micro);
    }

    if ((uColorMode == 0 || uColorMode == 1 || uColorMode == 2) && uLabelOverlay > 0.01 && cid > 0) {
      vColor = mix(vColor, uClassPalette[cid], uLabelOverlay);
    }
    if (uScanActive == 1) {
      float dx = abs(position.x - uScanX);
      if (dx < 1.8) vColor = mix(vColor, vec3(0.96, 0.62, 0.04), (1.0 - dx / 1.8) * 0.85);
    }
    if (uCrackContrast > 0.01 && (uColorMode == 0 || uColorMode == 2)) {
      vec3 boosted = clamp((vColor - 0.5) * (1.0 + uCrackContrast * 1.45) + 0.5, 0.0, 1.0);
      vColor = clamp(boosted * mix(1.0, 0.72 + 0.35 * clamp(aIntensity, 0.0, 1.0), uCrackContrast * 0.65), 0.0, 1.0);
    }
    vColor *= uCloudDim;
    if (aMagic > 0.5 && aMagic < 1.5) vColor = mix(vColor, vec3(1.0, 0.24, 0.78), 0.72);

    bool inBrush = false;
    if (uBrushActive == 1) {
      float bDist = distance(position, uBrushPos);
      if (bDist <= uBrushRadius) {
        inBrush = true;
        vColor = mix(vColor, uBrushColor, 0.58 + smoothstep(uBrushRadius * 0.72, uBrushRadius, bDist) * 0.35);
      }
    }

    vec3 renderPos = position;
    if (uFlattenActive == 1) renderPos.z = uFlattenZ + clamp((position.z - uMinZ) * 0.0005, 0.0, 0.02);
    vec4 mvPosition = modelViewMatrix * vec4(renderPos, 1.0);
    gl_Position = projectionMatrix * mvPosition;

    float maxPt = uHyperZoom == 1 ? 8.5 : (uCrispMode == 1 ? 6.5 : 10.0);
    if (uCrispMode == 1 && uHyperZoom == 0) {
      vPtSize = clamp(uPointSize * uPixelRatio * uLodSizeBoost * 0.65, 1.0, maxPt);
    } else if (uIsOrtho == 1) {
      float zb = uHyperZoom == 1 ? (1.0 + clamp((uOrthoZoom - 10.0) * 0.015, 0.0, 1.1)) : 1.0;
      vPtSize = clamp(uPointSize * uPixelRatio * uLodSizeBoost * (0.45 + sqrt(max(1.0, uOrthoZoom)) * 0.14) * zb, 1.2, maxPt);
    } else if (uHyperZoom == 1) {
      float dist = max(1.0, -mvPosition.z);
      float raw = (uPointSize * uPixelRatio * uLodSizeBoost * 13.5) / pow(dist, 0.72);
      vPtSize = clamp(raw, 3.4, maxPt);
    } else {
      float dist = max(0.008, -mvPosition.z);
      float raw = (uPointSize * uPixelRatio * uLodSizeBoost * 9.5) / pow(dist, 0.72);
      vPtSize = clamp(raw, 1.2, maxPt);
    }
    if (aMagic > 0.5 && aMagic < 1.5) vPtSize = min(maxPt, vPtSize + 1.8);
    if (inBrush) vPtSize = min(maxPt, vPtSize + 2.2);
    else if (uLabelOverlay > 0.01 && cid > 0 && uColorMode == 0) vPtSize = min(maxPt, vPtSize + 0.6);
    gl_PointSize = vPtSize;
  }
`;

export const POINT_CLOUD_FRAGMENT_SHADER = /* glsl */ `
  varying vec3 vColor;
  varying float vDiscard;
  varying float vPtSize;
  varying float vHyperZoom;

  void main() {
    if (vDiscard > 0.5) discard;
    if (vPtSize <= 3.5) { gl_FragColor = vec4(vColor, 1.0); return; }
    vec2 coord = gl_PointCoord - vec2(0.5);
    float r2 = dot(coord, coord);
    if (r2 > 0.25) discard;
    float shade = (vHyperZoom > 0.5 && vPtSize > 4.0) ? (1.0 - r2 * 0.25) : (1.0 - r2 * 0.20);
    float rim = smoothstep(0.14, 0.25, r2) * 0.08;
    gl_FragColor = vec4(vColor * (shade - rim), 1.0);
  }
`;

export function buildClassUniforms(): { palette: THREE.Vector3[]; visible: number[] } {
  const palette: THREE.Vector3[] = [];
  const visible: number[] = [];
  for (let i = 0; i < MAX_CLASSES; i++) {
    const def = CLASS_DEFINITIONS[i];
    palette.push(def ? new THREE.Vector3(...def.rgbFloat) : new THREE.Vector3(0.96, 0.45, 0.09));
    visible.push(1.0);
  }
  return { palette, visible };
}

export function buildPointCloudShaderArgs() {
  const { palette, visible } = buildClassUniforms();
  return {
    vertexShader: POINT_CLOUD_VERTEX_SHADER,
    fragmentShader: POINT_CLOUD_FRAGMENT_SHADER,
    uniforms: {
      uPointSize: { value: 2.4 },
      uPixelRatio: { value: typeof window !== "undefined" ? Math.min(window.devicePixelRatio, 1.5) : 1.0 },
      uClipMinZ: { value: -50.0 },
      uClipMaxZ: { value: 100.0 },
      uMinZ: { value: 0.0 },
      uMaxZ: { value: 12.0 },
      uColorMode: { value: 3 },
      uClassVisible: { value: visible },
      uClassPalette: { value: palette },
      uLabelOverlay: { value: 0.65 },
      uBrushActive: { value: 0 },
      uBrushPos: { value: new THREE.Vector3() },
      uBrushRadius: { value: 0.65 },
      uBrushColor: { value: new THREE.Vector3(0.96, 0.62, 0.04) },
      uScanActive: { value: 0 },
      uScanX: { value: 0.0 },
      uCloudDim: { value: 1.0 },
      uLimitBoxActive: { value: 0 },
      uLimitBoxMin: { value: new THREE.Vector3(-1e6, -1e6, -1e6) },
      uLimitBoxMax: { value: new THREE.Vector3(1e6, 1e6, 1e6) },
      uFlattenActive: { value: 0 },
      uFlattenZ: { value: 0.0 },
      uIsOrtho: { value: 0 },
      uOrthoZoom: { value: 12.0 },
      uSelClusterCount: { value: 0 },
      uSelClusters: { value: new Array(16).fill(0.0) },
      uCrispMode: { value: 1 },
      uHyperZoom: { value: 0 },
      uCrackContrast: { value: 0.0 },
      uIsInterpolated: { value: 0 },
      uShowSynthesized: { value: 1 },
      uLodSizeBoost: { value: 1.0 },
    },
  };
}
