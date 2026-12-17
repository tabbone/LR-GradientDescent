import './style.css';
import {
  type Params,
  type Point,
  cost,
  costSurface,
  generatePoints,
  gradient,
  leastSquares,
  predict,
} from './regression';
import { Plot, viridis } from './plot';

const MAX_N = 200;
const MAX_ITER = 10_000;

function byId<T extends HTMLElement>(id: string): T {
  const el = document.getElementById(id);
  if (!el) throw new Error(`Missing element #${id}`);
  return el as T;
}

const ui = {
  n: byId<HTMLInputElement>('n'),
  generate: byId<HTMLButtonElement>('generate'),
  lr: byId<HTMLInputElement>('lr'),
  w0: byId<HTMLInputElement>('w0'),
  w1: byId<HTMLInputElement>('w1'),
  step: byId<HTMLButtonElement>('step'),
  run: byId<HTMLButtonElement>('run'),
  reset: byId<HTMLButtonElement>('reset'),
  speed: byId<HTMLInputElement>('speed'),
  iter: byId<HTMLElement>('iter'),
  status: byId<HTMLElement>('status'),
  formula: byId<HTMLElement>('formula'),
  contourTip: byId<HTMLElement>('contour-tip'),
  tbody: byId<HTMLTableSectionElement>('tbody'),
  tfoot: byId<HTMLTableSectionElement>('tfoot'),
};

const dataPlot = new Plot(byId<HTMLCanvasElement>('data-plot'));
const contourPlot = new Plot(byId<HTMLCanvasElement>('contour-plot'));
const historyPlot = new Plot(byId<HTMLCanvasElement>('history-plot'));

const state = {
  points: [] as Point[],
  optimum: { w0: 0, w1: 0 } as Params,
  params: { w0: 0, w1: 0 } as Params,
  path: [] as Params[],
  history: [] as number[],
  iter: 0,
  running: false,
};

let contourRange = { w0min: -1, w0max: 1, w1min: -1, w1max: 1 };
let heatmap: HTMLCanvasElement | null = null;
/** Mouse position over the cost-surface canvas (CSS px), or null when not hovering. */
let contourMouse: { x: number; y: number } | null = null;

// ---------- formatting ----------

const W0 = '<i>ω</i><sub>0</sub>';
const W1 = '<i>ω</i><sub>1</sub>';
const XI = '<i>x</i><sub>i</sub>';
const YI = '<i>y</i><sub>i</sub>';
const YHAT = '<i>ŷ</i><sub>i</sub>';
const frac = (a: string, b: string): string =>
  `<span class="frac"><span>${a}</span><span>${b}</span></span>`;
const SUM = '<span class="sum"><small><i>n</i></small><span class="op">Σ</span><small><i>i</i>=1</small></span>';

function fmt(v: number, digits = 2): string {
  if (!Number.isFinite(v)) return v > 0 ? '∞' : v < 0 ? '−∞' : 'NaN';
  const a = Math.abs(v);
  const s = a !== 0 && (a >= 1e6 || a < 10 ** -digits) ? v.toExponential(2) : v.toFixed(digits);
  return s.replace('-', '−');
}
/** Wrap negative numbers in parentheses when they follow a multiplication sign. */
const paren = (v: number, d = 2): string => (v < 0 ? `(${fmt(v, d)})` : fmt(v, d));
/** "+ 3.00" or "− 3.00" */
const plus = (v: number, d = 2): string => (v < 0 ? `− ${fmt(-v, d)}` : `+ ${fmt(v, d)}`);
/** "− y" rendered with the sign folded in. */
const minus = (v: number, d = 2): string => (v < 0 ? `+ ${fmt(-v, d)}` : `− ${fmt(v, d)}`);

function readNumber(input: HTMLInputElement, fallback: number): number {
  const v = parseFloat(input.value);
  return Number.isFinite(v) ? v : fallback;
}

function setStatus(text: string, kind: '' | 'good' | 'bad' = ''): void {
  ui.status.textContent = text;
  ui.status.className = `status-msg ${kind}`;
}

// ---------- actions ----------

function newData(): void {
  const n = Math.min(MAX_N, Math.max(1, Math.round(readNumber(ui.n, 8))));
  ui.n.value = String(n);
  state.points = generatePoints(n);
  state.optimum = leastSquares(state.points);
  updateContourRange();
  resetDescent();
}

function readStart(): Params {
  return { w0: readNumber(ui.w0, 0), w1: readNumber(ui.w1, 0) };
}

/** Frame the cost surface around both the minimum and the starting point. */
function updateContourRange(): void {
  const opt = state.optimum;
  const s = readStart();
  const h0 = Math.max(Math.abs(s.w0 - opt.w0), 1) * 1.5;
  const h1 = Math.max(Math.abs(s.w1 - opt.w1), 0.5) * 1.5;
  contourRange = { w0min: opt.w0 - h0, w0max: opt.w0 + h0, w1min: opt.w1 - h1, w1max: opt.w1 + h1 };
  heatmap = null;
}

function resetDescent(): void {
  stop();
  state.params = readStart();
  state.path = [{ ...state.params }];
  state.history = [cost(state.points, state.params)];
  state.iter = 0;
  setStatus('');
  render();
}

/** Performs one update. Returns false when descent should stop. */
function doStep(): boolean {
  const alpha = Math.max(0, readNumber(ui.lr, 0.05));
  const g = gradient(state.points, state.params);
  if (Math.hypot(g.d0, g.d1) < 1e-6) {
    setStatus('Converged: ‖∇J‖ < 10⁻⁶', 'good');
    return false;
  }
  const next = { w0: state.params.w0 - alpha * g.d0, w1: state.params.w1 - alpha * g.d1 };
  const J = cost(state.points, next);
  if (!Number.isFinite(J) || J > 1e12) {
    setStatus('Diverged: try a smaller learning rate α', 'bad');
    return false;
  }
  state.params = next;
  state.iter++;
  state.path.push(next);
  state.history.push(J);
  if (state.iter >= MAX_ITER) {
    setStatus(`Stopped after ${MAX_ITER.toLocaleString()} iterations`);
    return false;
  }
  return true;
}

function frame(): void {
  if (!state.running) return;
  const k = Number(ui.speed.value);
  for (let i = 0; i < k; i++) {
    if (!doStep()) {
      stop();
      break;
    }
  }
  render();
  if (state.running) requestAnimationFrame(frame);
}

function start(): void {
  if (state.running) return;
  state.running = true;
  ui.run.textContent = 'Pause';
  requestAnimationFrame(frame);
}

function stop(): void {
  state.running = false;
  ui.run.textContent = 'Run';
}

// ---------- rendering ----------

function render(): void {
  ui.iter.textContent = String(state.iter);
  renderData();
  renderContour();
  renderHistory();
  renderFormula();
  renderTable();
}

function drawModelLine(p: Plot, params: Params, color: string, width: number, dash: number[] = []): void {
  const { ctx } = p;
  ctx.save();
  ctx.strokeStyle = color;
  ctx.lineWidth = width;
  ctx.setLineDash(dash);
  ctx.beginPath();
  ctx.moveTo(p.sx(p.xmin), p.sy(predict(params, p.xmin)));
  ctx.lineTo(p.sx(p.xmax), p.sy(predict(params, p.xmax)));
  ctx.stroke();
  ctx.restore();
}

function renderData(): void {
  const p = dataPlot;
  const { ctx } = p;
  const pts = state.points;
  const xs = pts.map((q) => q.x);
  const ys = pts.map((q) => q.y);
  const x0 = Math.min(0, ...xs), x1 = Math.max(1, ...xs);
  const y0 = Math.min(0, ...ys), y1 = Math.max(1, ...ys);
  const px = (x1 - x0) * 0.08, py = (y1 - y0) * 0.12;
  p.setRange(x0 - px, x1 + px, y0 - py, y1 + py);
  p.clear();
  p.axes('x', 'y');

  p.clip(() => {
    drawModelLine(p, state.optimum, '#94a3b8', 1.5, [6, 4]);
    // Residuals ŷ_i − y_i
    ctx.save();
    ctx.strokeStyle = 'rgba(220, 38, 38, 0.7)';
    ctx.setLineDash([3, 3]);
    for (const q of pts) {
      ctx.beginPath();
      ctx.moveTo(p.sx(q.x), p.sy(q.y));
      ctx.lineTo(p.sx(q.x), p.sy(predict(state.params, q.x)));
      ctx.stroke();
    }
    ctx.restore();
    drawModelLine(p, state.params, '#2563eb', 2.5);
  });

  ctx.save();
  for (const q of pts) {
    ctx.beginPath();
    ctx.arc(p.sx(q.x), p.sy(q.y), 4.5, 0, Math.PI * 2);
    ctx.fillStyle = '#f97316';
    ctx.fill();
    ctx.strokeStyle = '#fff';
    ctx.lineWidth = 1.5;
    ctx.stroke();
  }
  ctx.font = '12px system-ui, sans-serif';
  ctx.fillStyle = '#1e3a8a';
  ctx.textAlign = 'left';
  ctx.textBaseline = 'top';
  const { w0, w1 } = state.params;
  ctx.fillText(`ŷ = ${fmt(w0, 3)} ${plus(w1, 3)}·x`, p.pad.l + 8, p.pad.t + 6);
  ctx.restore();
}

/** Heatmap + iso-cost lines of J over the (ω0, ω1) plane, cached until data/range/size change. */
function buildHeatmap(p: Plot): HTMLCanvasElement {
  const dpr = window.devicePixelRatio || 1;
  const W = Math.max(1, Math.round(p.plotW * dpr));
  const H = Math.max(1, Math.round(p.plotH * dpr));
  const J = costSurface(state.points);
  const jmin = cost(state.points, state.optimum);
  const r = contourRange;

  // sqrt(J − J*) makes the elliptical contours evenly spaced.
  const vals = new Float32Array(W * H);
  let vmax = 0;
  for (let j = 0; j < H; j++) {
    const w1 = r.w1max - ((j + 0.5) / H) * (r.w1max - r.w1min);
    for (let i = 0; i < W; i++) {
      const w0 = r.w0min + ((i + 0.5) / W) * (r.w0max - r.w0min);
      const v = Math.sqrt(Math.max(0, J(w0, w1) - jmin));
      vals[j * W + i] = v;
      if (v > vmax) vmax = v;
    }
  }

  const LEVELS = 16;
  const level = new Int16Array(W * H);
  for (let k = 0; k < vals.length; k++) level[k] = Math.floor((vals[k] / (vmax || 1)) * LEVELS);

  const off = document.createElement('canvas');
  off.width = W;
  off.height = H;
  const octx = off.getContext('2d')!;
  const img = octx.createImageData(W, H);
  for (let j = 0; j < H; j++) {
    for (let i = 0; i < W; i++) {
      const k = j * W + i;
      const t = vals[k] / (vmax || 1);
      let [cr, cg, cb] = viridis(Math.pow(t, 0.8));
      const edge =
        (i + 1 < W && level[k + 1] !== level[k]) || (j + 1 < H && level[k + W] !== level[k]);
      if (edge) {
        cr = cr * 0.55 + 255 * 0.45;
        cg = cg * 0.55 + 255 * 0.45;
        cb = cb * 0.55 + 255 * 0.45;
      }
      img.data[k * 4] = cr;
      img.data[k * 4 + 1] = cg;
      img.data[k * 4 + 2] = cb;
      img.data[k * 4 + 3] = 255;
    }
  }
  octx.putImageData(img, 0, 0);
  return off;
}

function renderContour(): void {
  const p = contourPlot;
  const { ctx } = p;
  const r = contourRange;
  p.setRange(r.w0min, r.w0max, r.w1min, r.w1max);
  p.clear();
  if (!heatmap) heatmap = buildHeatmap(p);
  ctx.drawImage(heatmap, p.pad.l, p.pad.t, p.plotW, p.plotH);
  p.axes('ω₀', 'ω₁', false);

  p.clip(() => {
    // Descent path
    const path = state.path;
    ctx.save();
    ctx.lineJoin = 'round';
    for (const [color, width] of [['#fff', 4], ['#ef4444', 2]] as const) {
      ctx.strokeStyle = color;
      ctx.lineWidth = width;
      ctx.beginPath();
      path.forEach((q, i) => (i ? ctx.lineTo(p.sx(q.w0), p.sy(q.w1)) : ctx.moveTo(p.sx(q.w0), p.sy(q.w1))));
      ctx.stroke();
    }
    // Iterate dots (only when sparse enough to read)
    if (path.length <= 150) {
      ctx.fillStyle = '#ef4444';
      for (const q of path) {
        ctx.beginPath();
        ctx.arc(p.sx(q.w0), p.sy(q.w1), 2.5, 0, Math.PI * 2);
        ctx.fill();
      }
    }

    // Start (hollow circle)
    const s = path[0];
    ctx.strokeStyle = '#fff';
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.arc(p.sx(s.w0), p.sy(s.w1), 6, 0, Math.PI * 2);
    ctx.stroke();

    // Minimum (×)
    const ox = p.sx(state.optimum.w0), oy = p.sy(state.optimum.w1);
    ctx.strokeStyle = '#fde047';
    ctx.lineWidth = 3;
    ctx.beginPath();
    ctx.moveTo(ox - 7, oy - 7); ctx.lineTo(ox + 7, oy + 7);
    ctx.moveTo(ox + 7, oy - 7); ctx.lineTo(ox - 7, oy + 7);
    ctx.stroke();

    // −∇J arrow at the current point (direction of steepest descent)
    const cur = state.params;
    const cx = p.sx(cur.w0), cy = p.sy(cur.w1);
    const g = gradient(state.points, cur);
    const dx = (-g.d0 * p.plotW) / (r.w0max - r.w0min);
    const dy = (g.d1 * p.plotH) / (r.w1max - r.w1min);
    const len = Math.hypot(dx, dy);
    if (len > 1e-9 && Math.hypot(g.d0, g.d1) > 1e-4) {
      const L = 42;
      const ux = dx / len, uy = dy / len;
      const ex = cx + ux * L, ey = cy + uy * L;
      ctx.strokeStyle = '#fff';
      ctx.fillStyle = '#fff';
      ctx.lineWidth = 2.5;
      ctx.beginPath();
      ctx.moveTo(cx, cy);
      ctx.lineTo(ex, ey);
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(ex + ux * 4, ey + uy * 4);
      ctx.lineTo(ex - ux * 8 - uy * 6, ey - uy * 8 + ux * 6);
      ctx.lineTo(ex - ux * 8 + uy * 6, ey - uy * 8 - ux * 6);
      ctx.closePath();
      ctx.fill();
      ctx.font = 'bold 12px system-ui, sans-serif';
      ctx.fillText('−∇J', ex + ux * 10 + 4, ey + uy * 10);
    }

    // Current point
    ctx.fillStyle = '#ef4444';
    ctx.strokeStyle = '#fff';
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.arc(cx, cy, 5.5, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
    ctx.restore();
  });

  updateContourHover();
}

const HOVER_RADIUS = 9;

type HoverTarget =
  | { kind: 'iterate'; index: number; at: Params }
  | { kind: 'optimum'; at: Params }
  | { kind: 'cursor'; at: Params };

/** Nearest path point or the minimum within HOVER_RADIUS px, else the raw cursor position. */
function findHoverTarget(mx: number, my: number): HoverTarget {
  const p = contourPlot;
  let best: HoverTarget | null = null;
  let bestD = HOVER_RADIUS;
  for (let index = 0; index < state.path.length; index++) {
    const q = state.path[index];
    const d = Math.hypot(p.sx(q.w0) - mx, p.sy(q.w1) - my);
    // "<=" so that, when iterates overlap near convergence, the latest one wins.
    if (d <= bestD) {
      bestD = d;
      best = { kind: 'iterate', index, at: q };
    }
  }
  const opt = state.optimum;
  if (Math.hypot(p.sx(opt.w0) - mx, p.sy(opt.w1) - my) < bestD) {
    best = { kind: 'optimum', at: opt };
  }
  if (best) return best;
  const { x, y } = p.invert(mx, my);
  return { kind: 'cursor', at: { w0: x, w1: y } };
}

function tipRow(label: string, value: string): string {
  return `<div class="tt-row"><span>${label}</span><span>${value}</span></div>`;
}

/** Draws the hover highlight and fills in / positions the tooltip. */
function updateContourHover(): void {
  const tip = ui.contourTip;
  const p = contourPlot;
  if (!contourMouse || !p.inside(contourMouse.x, contourMouse.y)) {
    tip.hidden = true;
    return;
  }
  const target = findHoverTarget(contourMouse.x, contourMouse.y);
  const { w0, w1 } = target.at;
  const J = cost(state.points, target.at);
  const g = gradient(state.points, target.at);
  const last = state.path.length - 1;

  let title: string;
  if (target.kind === 'iterate') {
    const i = target.index;
    title = i === 0 ? 'Start (iteration 0)' : i === last ? `Current (iteration ${i})` : `Iteration ${i}`;
  } else if (target.kind === 'optimum') {
    title = 'Minimum (least squares)';
  } else {
    title = 'Cost at cursor';
  }

  let html = `<div class="tt-title">${title}</div>`;
  html += tipRow('ω₀', fmt(w0, 4)) + tipRow('ω₁', fmt(w1, 4)) + tipRow('J(ω₀, ω₁)', fmt(J, 4));
  if (target.kind !== 'cursor') {
    html += tipRow('∂J/∂ω₀', fmt(g.d0, 4)) + tipRow('∂J/∂ω₁', fmt(g.d1, 4));
  }
  if (target.kind === 'iterate') {
    const i = target.index;
    if (i > 0) {
      const dJ = state.history[i] - state.history[i - 1];
      html += tipRow('ΔJ from previous', fmt(dJ, 4));
    }
    if (i < last) {
      const next = state.path[i + 1];
      html += tipRow('next ω₀, ω₁', `${fmt(next.w0, 4)}, ${fmt(next.w1, 4)}`);
    }
  }
  tip.innerHTML = html;
  tip.hidden = false;

  // Highlight ring around the hovered marker.
  if (target.kind !== 'cursor') {
    const { ctx } = p;
    ctx.save();
    ctx.strokeStyle = '#fde047';
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.arc(p.sx(w0), p.sy(w1), 9, 0, Math.PI * 2);
    ctx.stroke();
    ctx.restore();
  }

  // Keep the tooltip inside the canvas: flip to the left/top near the edges.
  const offset = 14;
  const tw = tip.offsetWidth;
  const th = tip.offsetHeight;
  let left = contourMouse.x + offset;
  let top = contourMouse.y + offset;
  if (left + tw > p.width) left = contourMouse.x - offset - tw;
  if (top + th > p.height) top = contourMouse.y - offset - th;
  tip.style.left = `${Math.max(0, left)}px`;
  tip.style.top = `${Math.max(0, top)}px`;
}

function renderHistory(): void {
  const p = historyPlot;
  const { ctx } = p;
  const h = state.history;
  const ymax = Math.max(...h, 1e-9) * 1.05;
  p.setRange(0, Math.max(10, h.length - 1), 0, ymax);
  p.clear();
  p.axes('iteration', 'J(ω₀, ω₁)');

  // Minimum achievable cost J*
  const jmin = cost(state.points, state.optimum);
  p.clip(() => {
    ctx.save();
    ctx.strokeStyle = '#94a3b8';
    ctx.setLineDash([6, 4]);
    ctx.beginPath();
    ctx.moveTo(p.pad.l, p.sy(jmin));
    ctx.lineTo(p.pad.l + p.plotW, p.sy(jmin));
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.strokeStyle = '#7c3aed';
    ctx.lineWidth = 2;
    ctx.beginPath();
    h.forEach((v, i) => (i ? ctx.lineTo(p.sx(i), p.sy(v)) : ctx.moveTo(p.sx(i), p.sy(v))));
    ctx.stroke();
    ctx.restore();
  });

  ctx.save();
  ctx.font = '12px system-ui, sans-serif';
  ctx.textAlign = 'right';
  ctx.textBaseline = 'top';
  ctx.fillStyle = '#5b21b6';
  ctx.fillText(`J = ${fmt(h[h.length - 1], 4)}`, p.pad.l + p.plotW - 8, p.pad.t + 6);
  ctx.fillStyle = '#64748b';
  ctx.fillText(`min J* = ${fmt(jmin, 4)}`, p.pad.l + p.plotW - 8, p.pad.t + 22);
  ctx.restore();
}

function renderFormula(): void {
  const pts = state.points;
  const n = pts.length;
  const { w0, w1 } = state.params;
  const J = cost(pts, state.params);
  const g = gradient(pts, state.params);
  const alpha = Math.max(0, readNumber(ui.lr, 0.05));
  const opt = state.optimum;
  let sumR = 0;
  let sumRX = 0;
  for (const q of pts) {
    const r = predict(state.params, q.x) - q.y;
    sumR += r;
    sumRX += r * q.x;
  }

  const shown = pts.slice(0, 3)
    .map((q) => `(${fmt(w1, 3)}·${paren(q.x)} ${plus(w0, 3)} ${minus(q.y)})<sup>2</sup>`)
    .join(' + ');
  const more = n > 3 ? ` + … <span class="muted">(${n - 3} more)</span>` : '';

  ui.formula.innerHTML = `
    <h3>Cost function</h3>
    <div class="eq big"><i>J</i>(${W0}, ${W1}) = ${frac('1', '<i>n</i>')} ${SUM} (${W1}${XI} + ${W0} − ${YI})<sup>2</sup></div>
    <div class="eq">= ${frac('1', String(n))} [ ${shown}${more} ]</div>
    <div class="eq">= ${frac('1', String(n))} × ${fmt(J * n, 4)} = <b class="hl">${fmt(J, 4)}</b></div>

    <h3>How −∇<i>J</i> is calculated</h3>
    <p class="explain"><b>1. The gradient is the vector of partial derivatives.</b> It points in the direction
      in which <i>J</i> increases fastest:</p>
    <div class="eq">∇<i>J</i> = ( ${frac('∂<i>J</i>', `∂${W0}`)} , ${frac('∂<i>J</i>', `∂${W1}`)} )</div>

    <p class="explain"><b>2. Differentiate each squared error with the chain rule.</b> Let
      <i>r</i><sub>i</sub> = ${W1}${XI} + ${W0} − ${YI} be the residual (${YHAT} − ${YI}). Then
      ${frac('∂', `∂${W0}`)}<i>r</i><sub>i</sub><sup>2</sup> = 2<i>r</i><sub>i</sub>·${frac('∂<i>r</i><sub>i</sub>', `∂${W0}`)} = 2<i>r</i><sub>i</sub>·1
      and
      ${frac('∂', `∂${W1}`)}<i>r</i><sub>i</sub><sup>2</sup> = 2<i>r</i><sub>i</sub>·${frac('∂<i>r</i><sub>i</sub>', `∂${W1}`)} = 2<i>r</i><sub>i</sub>·${XI}.</p>

    <p class="explain"><b>3. Average over all <i>n</i> points</b> (the derivative of a sum is the sum of the derivatives):</p>
    <div class="eq">${frac('∂<i>J</i>', `∂${W0}`)} = ${frac('2', '<i>n</i>')} ${SUM} (${W1}${XI} + ${W0} − ${YI})
      = ${frac('2', String(n))} × ${paren(sumR, 4)} = <b>${fmt(g.d0, 4)}</b></div>
    <div class="eq">${frac('∂<i>J</i>', `∂${W1}`)} = ${frac('2', '<i>n</i>')} ${SUM} (${W1}${XI} + ${W0} − ${YI})·${XI}
      = ${frac('2', String(n))} × ${paren(sumRX, 4)} = <b>${fmt(g.d1, 4)}</b></div>
    <p class="explain muted">Here Σ<i>r</i><sub>i</sub> = ${fmt(sumR, 4)} (column “${YHAT} − ${YI}” in the table) and
      Σ<i>r</i><sub>i</sub>${XI} = ${fmt(sumRX, 4)}.</p>

    <p class="explain"><b>4. Negate it.</b> Since ∇<i>J</i> points uphill, the steepest <em>downhill</em>
      direction is its negative:</p>
    <div class="eq">−∇<i>J</i> = ( ${fmt(-g.d0, 4)} , ${fmt(-g.d1, 4)} ),
      &nbsp; ‖∇<i>J</i>‖ = ${fmt(Math.hypot(g.d0, g.d1), 4)}</div>
    <p class="explain muted">Intuition: if the line sits too high on average (Σ<i>r</i><sub>i</sub> &gt; 0),
      −∂<i>J</i>/∂${W0} is negative and the intercept moves down. If the errors grow with <i>x</i>
      (Σ<i>r</i><sub>i</sub>${XI} &gt; 0), the slope moves down. The white arrow on the cost map is
      −∇<i>J</i> at the current point. Its length on the map is fixed; only its direction is shown.</p>

    <h3>Update step (α = ${fmt(alpha, 4)})</h3>
    <div class="eq">${W0} ← ${W0} − α ${frac('∂<i>J</i>', `∂${W0}`)} = ${fmt(w0, 4)} − ${fmt(alpha, 4)}·${paren(g.d0, 4)} = <b>${fmt(w0 - alpha * g.d0, 4)}</b></div>
    <div class="eq">${W1} ← ${W1} − α ${frac('∂<i>J</i>', `∂${W1}`)} = ${fmt(w1, 4)} − ${fmt(alpha, 4)}·${paren(g.d1, 4)} = <b>${fmt(w1 - alpha * g.d1, 4)}</b></div>

    <p class="muted small">Exact minimum (least squares): ${W0}* = ${fmt(opt.w0, 4)}, ${W1}* = ${fmt(opt.w1, 4)},
      <i>J</i>* = ${fmt(cost(pts, opt), 4)}</p>`;
}

function renderTable(): void {
  const { w0, w1 } = state.params;
  const n = state.points.length;
  const c = 2 / n;
  let sumR = 0;
  let sumSq = 0;
  let d0 = 0;
  let d1 = 0;
  const rows = state.points.map((q, idx) => {
    const i = idx + 1;
    const yhat = predict(state.params, q.x);
    const r = yhat - q.y;
    const t0 = c * r;
    const t1 = c * r * q.x;
    sumR += r;
    sumSq += r * r;
    d0 += t0;
    d1 += t1;
    return `<tr>
      <td>${i}</td>
      <td class="pt"><span class="muted">(<i>x</i><sub>${i}</sub>, <i>y</i><sub>${i}</sub>) =</span> (${fmt(q.x)}, ${fmt(q.y)})</td>
      <td><span class="muted">${fmt(w0, 3)} ${plus(w1, 3)}·${paren(q.x)} =</span> <b>${fmt(yhat, 3)}</b></td>
      <td class="${r < 0 ? 'neg' : 'pos'}">${fmt(r, 3)}</td>
      <td>${fmt(r * r, 3)}</td>
      <td class="grad"><span class="muted">${frac('2', String(n))}·${paren(r, 3)} =</span> ${fmt(t0, 4)}</td>
      <td class="grad"><span class="muted">${frac('2', String(n))}·${paren(r, 3)}·${paren(q.x)} =</span> ${fmt(t1, 4)}</td>
    </tr>`;
  });
  ui.tbody.innerHTML = rows.join('');
  ui.tfoot.innerHTML = `
    <tr>
      <td colspan="3">Column sums ${SUM}</td>
      <td>${fmt(sumR, 3)}</td>
      <td>${fmt(sumSq, 3)}</td>
      <td class="grad">∂<i>J</i>/∂${W0} = <b>${fmt(d0, 4)}</b></td>
      <td class="grad">∂<i>J</i>/∂${W1} = <b>${fmt(d1, 4)}</b></td>
    </tr>
    <tr>
      <td colspan="4"><i>J</i>(${W0}, ${W1}) = ${frac('1', String(n))} ${SUM} (${YHAT} − ${YI})<sup>2</sup></td>
      <td><b>${fmt(sumSq / n, 4)}</b></td>
      <td colspan="2" class="grad">∇<i>J</i> = ( ${fmt(d0, 4)} , ${fmt(d1, 4)} )</td>
    </tr>
    <tr>
      <td colspan="5" class="muted">Steepest-descent direction (negated gradient)</td>
      <td colspan="2" class="grad">−∇<i>J</i> = ( <b>${fmt(-d0, 4)}</b> , <b>${fmt(-d1, 4)}</b> )</td>
    </tr>`;
}

// ---------- events ----------

ui.generate.addEventListener('click', newData);
ui.n.addEventListener('keydown', (e) => {
  if (e.key === 'Enter') newData();
});
ui.step.addEventListener('click', () => {
  stop();
  doStep();
  render();
});
ui.run.addEventListener('click', () => (state.running ? stop() : start()));
ui.reset.addEventListener('click', resetDescent);
ui.lr.addEventListener('input', () => {
  if (!state.running) renderFormula();
});
for (const input of [ui.w0, ui.w1]) {
  input.addEventListener('change', () => {
    updateContourRange();
    resetDescent();
  });
}

// Click on the cost surface to pick a new starting point.
contourPlot.canvas.addEventListener('click', (e) => {
  const rect = contourPlot.canvas.getBoundingClientRect();
  const px = e.clientX - rect.left;
  const py = e.clientY - rect.top;
  if (!contourPlot.inside(px, py)) return;
  const { x, y } = contourPlot.invert(px, py);
  ui.w0.value = x.toFixed(2);
  ui.w1.value = y.toFixed(2);
  resetDescent();
});

contourPlot.canvas.addEventListener('mousemove', (e) => {
  const rect = contourPlot.canvas.getBoundingClientRect();
  contourMouse = { x: e.clientX - rect.left, y: e.clientY - rect.top };
  if (!state.running) renderContour(); // while running, the next frame redraws it anyway
});
contourPlot.canvas.addEventListener('mouseleave', () => {
  contourMouse = null;
  renderContour();
});

let resizeTimer = 0;
window.addEventListener('resize', () => {
  clearTimeout(resizeTimer);
  resizeTimer = window.setTimeout(() => {
    for (const p of [dataPlot, contourPlot, historyPlot]) p.resize();
    heatmap = null;
    render();
  }, 100);
});

newData();
