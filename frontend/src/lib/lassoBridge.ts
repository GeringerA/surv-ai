export type LassoSelectorFn = (polygonScreenPts: [number, number][]) => number[];

let registeredSelector: LassoSelectorFn | null = null;

export function registerLassoSelector(fn: LassoSelectorFn | null): void {
  registeredSelector = fn;
}

export function runLassoSelection(polygonScreenPts: [number, number][]): number[] {
  if (!registeredSelector) return [];
  return registeredSelector(polygonScreenPts);
}
