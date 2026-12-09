/**
 * Lightweight camera-interaction pub/sub so WebGL LOD can drop draw count
 * during orbit/pan/zoom/fly frames with zero React state re-renders.
 */

type Listener = (interacting: boolean) => void;

let _interacting = false;
let _settleTimer: ReturnType<typeof setTimeout> | null = null;
const _listeners = new Set<Listener>();
let _cameraPivot: [number, number, number] | null = null;

export function setCurrentCameraPivot(pt: [number, number, number]): void {
  _cameraPivot = [pt[0], pt[1], pt[2]];
}

export function getCurrentCameraPivot(): [number, number, number] | null {
  return _cameraPivot;
}

export function isCameraInteracting(): boolean {
  return _interacting;
}

export function subscribeCameraInteraction(cb: Listener): () => void {
  _listeners.add(cb);
  return () => {
    _listeners.delete(cb);
  };
}

export function notifyCameraInteraction(settleMs = 140): void {
  if (!_interacting) {
    _interacting = true;
    _listeners.forEach((cb) => cb(true));
  }
  if (_settleTimer !== null) {
    clearTimeout(_settleTimer);
  }
  _settleTimer = setTimeout(() => {
    _settleTimer = null;
    if (_interacting) {
      _interacting = false;
      _listeners.forEach((cb) => cb(false));
    }
  }, settleMs);
}
