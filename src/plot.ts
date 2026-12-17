/** Minimal HiDPI canvas plotting helper: data↔pixel transforms, axes, clipping. */

export class Plot {
  readonly ctx: CanvasRenderingContext2D;
  width = 0;
  height = 0;
  readonly pad = { l: 52, r: 14, t: 12, b: 40 };
  xmin = 0;
  xmax = 1;
  ymin = 0;
  ymax = 1;

  constructor(readonly canvas: HTMLCanvasElement) {
    const ctx = canvas.getContext('2d');
    if (!ctx) throw new Error('Canvas 2D context unavailable');
    this.ctx = ctx;
    this.resize();
  }

  resize(): void {
    const rect = this.canvas.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    this.width = rect.width;
    this.height = rect.height;
    this.canvas.width = Math.round(rect.width * dpr);
    this.canvas.height = Math.round(rect.height * dpr);
    this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  }

  get plotW(): number {
    return Math.max(1, this.width - this.pad.l - this.pad.r);
  }

  get plotH(): number {
    return Math.max(1, this.height - this.pad.t - this.pad.b);
  }

  setRange(xmin: number, xmax: number, ymin: number, ymax: number): void {
    this.xmin = xmin;
    this.xmax = xmax > xmin ? xmax : xmin + 1;
    this.ymin = ymin;
    this.ymax = ymax > ymin ? ymax : ymin + 1;
  }

  sx(x: number): number {
    return this.pad.l + ((x - this.xmin) / (this.xmax - this.xmin)) * this.plotW;
  }

  sy(y: number): number {
    return this.pad.t + (1 - (y - this.ymin) / (this.ymax - this.ymin)) * this.plotH;
  }

  /** Pixel (CSS px, relative to canvas) → data coordinates. */
  invert(px: number, py: number): { x: number; y: number } {
    return {
      x: this.xmin + ((px - this.pad.l) / this.plotW) * (this.xmax - this.xmin),
      y: this.ymin + (1 - (py - this.pad.t) / this.plotH) * (this.ymax - this.ymin),
    };
  }

  inside(px: number, py: number): boolean {
    return (
      px >= this.pad.l && px <= this.pad.l + this.plotW &&
      py >= this.pad.t && py <= this.pad.t + this.plotH
    );
  }

  clear(): void {
    this.ctx.clearRect(0, 0, this.width, this.height);
  }

  clip(draw: () => void): void {
    const { ctx, pad } = this;
    ctx.save();
    ctx.beginPath();
    ctx.rect(pad.l, pad.t, this.plotW, this.plotH);
    ctx.clip();
    draw();
    ctx.restore();
  }

  axes(xLabel: string, yLabel: string, grid = true): void {
    const { ctx, pad } = this;
    const bottom = pad.t + this.plotH;
    const right = pad.l + this.plotW;
    ctx.save();
    ctx.font = '11px system-ui, -apple-system, sans-serif';
    ctx.fillStyle = '#64748b';
    ctx.strokeStyle = '#e2e8f0';
    ctx.lineWidth = 1;

    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    for (const t of niceTicks(this.xmin, this.xmax, 6)) {
      const x = Math.round(this.sx(t)) + 0.5;
      if (grid) line(ctx, x, pad.t, x, bottom);
      ctx.fillText(fmtTick(t), x, bottom + 6);
    }
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    for (const t of niceTicks(this.ymin, this.ymax, 5)) {
      const y = Math.round(this.sy(t)) + 0.5;
      if (grid) line(ctx, pad.l, y, right, y);
      ctx.fillText(fmtTick(t), pad.l - 6, y);
    }

    ctx.strokeStyle = '#94a3b8';
    ctx.strokeRect(pad.l + 0.5, pad.t + 0.5, this.plotW, this.plotH);

    ctx.fillStyle = '#334155';
    ctx.font = 'italic 12px system-ui, -apple-system, sans-serif';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'bottom';
    ctx.fillText(xLabel, pad.l + this.plotW / 2, this.height - 2);
    ctx.translate(12, pad.t + this.plotH / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.textBaseline = 'middle';
    ctx.fillText(yLabel, 0, 0);
    ctx.restore();
  }
}

function line(ctx: CanvasRenderingContext2D, x1: number, y1: number, x2: number, y2: number): void {
  ctx.beginPath();
  ctx.moveTo(x1, y1);
  ctx.lineTo(x2, y2);
  ctx.stroke();
}

export function niceTicks(min: number, max: number, count: number): number[] {
  const span = max - min;
  if (!(span > 0) || !Number.isFinite(span)) return [min];
  const raw = span / count;
  const mag = 10 ** Math.floor(Math.log10(raw));
  const norm = raw / mag;
  const step = (norm < 1.5 ? 1 : norm < 3 ? 2 : norm < 7 ? 5 : 10) * mag;
  const ticks: number[] = [];
  for (let v = Math.ceil(min / step) * step; v <= max + step * 1e-9; v += step) {
    ticks.push(Math.abs(v) < step * 1e-9 ? 0 : v);
  }
  return ticks;
}

function fmtTick(v: number): string {
  if (Math.abs(v) >= 1e5) return v.toExponential(1);
  return String(+v.toFixed(6));
}

const VIRIDIS: readonly [number, number, number][] = [
  [68, 1, 84],
  [59, 82, 139],
  [33, 145, 140],
  [94, 201, 98],
  [253, 231, 37],
];

/** Viridis colour for t ∈ [0, 1]. */
export function viridis(t: number): [number, number, number] {
  const c = Math.min(1, Math.max(0, t)) * (VIRIDIS.length - 1);
  const i = Math.min(VIRIDIS.length - 2, Math.floor(c));
  const f = c - i;
  const a = VIRIDIS[i];
  const b = VIRIDIS[i + 1];
  return [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f];
}
