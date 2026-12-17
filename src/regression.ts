/** Core math for simple linear regression fitted with gradient descent. */

export interface Point {
  x: number;
  y: number;
}

/** Model parameters: ŷ = ω0 + ω1·x */
export interface Params {
  w0: number;
  w1: number;
}

/** Partial derivatives ∂J/∂ω0 and ∂J/∂ω1. */
export interface Gradient {
  d0: number;
  d1: number;
}

/** ŷ = ω0 + ω1·x */
export const predict = (p: Params, x: number): number => p.w0 + p.w1 * x;

/** J(ω0, ω1) = (1/n) Σ_{i=1}^{n} (ω1·x_i + ω0 − y_i)² */
export function cost(points: readonly Point[], p: Params): number {
  if (points.length === 0) return 0;
  let sum = 0;
  for (const { x, y } of points) {
    const r = p.w1 * x + p.w0 - y;
    sum += r * r;
  }
  return sum / points.length;
}

/**
 * ∂J/∂ω0 = (2/n) Σ (ω1·x_i + ω0 − y_i)
 * ∂J/∂ω1 = (2/n) Σ (ω1·x_i + ω0 − y_i)·x_i
 */
export function gradient(points: readonly Point[], p: Params): Gradient {
  const n = points.length;
  if (n === 0) return { d0: 0, d1: 0 };
  let d0 = 0;
  let d1 = 0;
  for (const { x, y } of points) {
    const r = p.w1 * x + p.w0 - y;
    d0 += r;
    d1 += r * x;
  }
  return { d0: (2 * d0) / n, d1: (2 * d1) / n };
}

/** One gradient-descent update: ω ← ω − α·∇J(ω). */
export function descentStep(points: readonly Point[], p: Params, alpha: number): Params {
  const g = gradient(points, p);
  return { w0: p.w0 - alpha * g.d0, w1: p.w1 - alpha * g.d1 };
}

/** Closed-form least-squares solution (the true minimum of J), for reference. */
export function leastSquares(points: readonly Point[]): Params {
  const n = points.length;
  if (n === 0) return { w0: 0, w1: 0 };
  let mx = 0;
  let my = 0;
  for (const { x, y } of points) {
    mx += x;
    my += y;
  }
  mx /= n;
  my /= n;
  let sxx = 0;
  let sxy = 0;
  for (const { x, y } of points) {
    sxx += (x - mx) * (x - mx);
    sxy += (x - mx) * (y - my);
  }
  const w1 = sxx === 0 ? 0 : sxy / sxx;
  return { w0: my - w1 * mx, w1 };
}

/**
 * J expanded as a quadratic in (ω0, ω1) so it can be evaluated in O(1) per grid cell:
 * J = ω0² + ω1²·E[x²] + 2·ω0·ω1·E[x] − 2·ω0·E[y] − 2·ω1·E[xy] + E[y²]
 */
export function costSurface(points: readonly Point[]): (w0: number, w1: number) => number {
  const n = points.length || 1;
  let mx = 0, my = 0, mxx = 0, mxy = 0, myy = 0;
  for (const { x, y } of points) {
    mx += x;
    my += y;
    mxx += x * x;
    mxy += x * y;
    myy += y * y;
  }
  mx /= n; my /= n; mxx /= n; mxy /= n; myy /= n;
  return (w0, w1) =>
    w0 * w0 + w1 * w1 * mxx + 2 * w0 * w1 * mx - 2 * w0 * my - 2 * w1 * mxy + myy;
}

function gaussian(rng: () => number): number {
  let u = 0;
  while (u === 0) u = rng();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * rng());
}

const round2 = (v: number): number => Math.round(v * 100) / 100;

/** n noisy points scattered around a random line, x ∈ [0, 5], sorted by x. */
export function generatePoints(n: number, rng: () => number = Math.random): Point[] {
  const trueW0 = -1 + 4 * rng();
  const trueW1 = 0.5 + 2 * rng();
  const noise = 0.6;
  return Array.from({ length: n }, () => {
    const x = round2(5 * rng());
    return { x, y: round2(trueW0 + trueW1 * x + noise * gaussian(rng)) };
  }).sort((a, b) => a.x - b.x);
}
