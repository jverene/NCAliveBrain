export interface LineSeries {
  values: number[];
  color: string;
  label?: string;
}

function prepCanvas(canvas: HTMLCanvasElement): { ctx: CanvasRenderingContext2D; w: number; h: number } | null {
  const rect = canvas.getBoundingClientRect();
  const w = Math.max(60, Math.floor(rect.width || canvas.parentElement?.clientWidth || 280));
  const h = Math.max(40, Math.floor(Number(canvas.getAttribute('height')) || rect.height || 100));
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  if (canvas.width !== Math.floor(w * dpr) || canvas.height !== Math.floor(h * dpr)) {
    canvas.width = Math.floor(w * dpr);
    canvas.height = Math.floor(h * dpr);
  }
  const ctx = canvas.getContext('2d');
  if (!ctx) return null;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = '#090e18';
  ctx.fillRect(0, 0, w, h);
  return { ctx, w, h };
}

export function drawLineChart(
  canvas: HTMLCanvasElement,
  series: LineSeries[],
  opts: { minY?: number; maxY?: number; hline?: number; hlineColor?: string; xLabel?: string } = {},
): void {
  const prep = prepCanvas(canvas);
  if (!prep) return;
  const { ctx, w, h } = prep;
  const padL = 34, padR = 8, padT = 14, padB = 18;
  const pw = w - padL - padR;
  const ph = h - padT - padB;

  let lo = opts.minY ?? Infinity;
  let hi = opts.maxY ?? -Infinity;
  if (opts.minY === undefined || opts.maxY === undefined) {
    for (const s of series) {
      for (const v of s.values) {
        if (!Number.isFinite(v)) continue;
        if (opts.minY === undefined && v < lo) lo = v;
        if (opts.maxY === undefined && v > hi) hi = v;
      }
    }
    if (opts.hline !== undefined) {
      if (opts.minY === undefined) lo = Math.min(lo, opts.hline);
      if (opts.maxY === undefined) hi = Math.max(hi, opts.hline);
    }
    if (!Number.isFinite(lo) || !Number.isFinite(hi)) { lo = 0; hi = 1; }
    if (hi - lo < 1e-4) { lo -= 0.1; hi += 0.1; }
    const margin = (hi - lo) * 0.08;
    if (opts.minY === undefined) lo -= margin;
    if (opts.maxY === undefined) hi += margin;
  }

  // grid lines
  ctx.strokeStyle = '#152236';
  ctx.lineWidth = 1;
  ctx.font = '9px ui-monospace, monospace';
  ctx.fillStyle = '#64748b';
  for (let i = 0; i <= 3; i++) {
    const y = padT + (ph * i) / 3;
    ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(w - padR, y); ctx.stroke();
    const val = hi - ((hi - lo) * i) / 3;
    ctx.fillText(val.toFixed(2), 2, y + 3);
  }

  if (opts.hline !== undefined) {
    const t = (hi - opts.hline) / (hi - lo || 1);
    if (t >= -0.05 && t <= 1.05) {
      const y = padT + ph * t;
      ctx.save();
      ctx.setLineDash([4, 3]);
      ctx.strokeStyle = opts.hlineColor || '#94a3b8';
      ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(w - padR, y); ctx.stroke();
      ctx.restore();
    }
  }

  let maxLen = 2;
  for (const s of series) maxLen = Math.max(maxLen, s.values.length);

  for (const s of series) {
    const vals = s.values;
    if (vals.length === 0) continue;
    ctx.strokeStyle = s.color;
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    for (let i = 0; i < vals.length; i++) {
      const x = padL + (pw * i) / Math.max(maxLen - 1, 1);
      const v = Math.max(lo, Math.min(hi, vals[i]));
      const y = padT + ph * (1 - (v - lo) / (hi - lo || 1));
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    }
    ctx.stroke();
  }

  // Legend
  let lx = padL + 4;
  ctx.font = '9px sans-serif';
  for (const s of series) {
    if (!s.label) continue;
    ctx.fillStyle = s.color;
    ctx.fillRect(lx, 3, 7, 7);
    ctx.fillStyle = '#b6c7de';
    ctx.fillText(s.label, lx + 10, 10);
    lx += ctx.measureText(s.label).width + 22;
  }
}

export function drawHiddenBars(canvas: HTMLCanvasElement, values: number[]): void {
  const prep = prepCanvas(canvas);
  if (!prep) return;
  const { ctx, w, h } = prep;
  const n = Math.max(values.length, 1);
  const padB = 14, padT = 8;
  const bw = (w - 10) / n;
  const mid = padT + (h - padB - padT) / 2;
  ctx.strokeStyle = '#1e2d44';
  ctx.beginPath(); ctx.moveTo(4, mid); ctx.lineTo(w - 4, mid); ctx.stroke();
  for (let i = 0; i < values.length; i++) {
    const v = Math.max(-1, Math.min(1, values[i]));
    const bh = Math.abs(v) * ((h - padB - padT) / 2);
    ctx.fillStyle = v >= 0 ? '#fb923c' : '#38bdf8';
    ctx.fillRect(5 + i * bw, v >= 0 ? mid - bh : mid, Math.max(1, bw - 2), bh);
    ctx.fillStyle = '#64748b';
    ctx.font = '8px ui-monospace, monospace';
    if (i % 2 === 0) ctx.fillText(String(i), 6 + i * bw, h - 3);
  }
}

export function drawHBarChart(canvas: HTMLCanvasElement, labels: string[], values: number[], colors: string[]): void {
  const prep = prepCanvas(canvas);
  if (!prep) return;
  const { ctx, w, h } = prep;
  const n = Math.max(labels.length, 1);
  const rowH = (h - 6) / n;
  const maxAbs = Math.max(0.05, ...values.map((v) => Math.abs(v)));
  const labelW = Math.min(88, w * 0.36);
  const barArea = w - labelW - 40;
  ctx.font = '10px sans-serif';
  for (let i = 0; i < labels.length; i++) {
    const y = 3 + i * rowH + rowH * 0.5;
    ctx.fillStyle = '#9fb3cc';
    ctx.fillText(labels[i].slice(0, 14), 4, y + 3);
    const v = values[i] || 0;
    const bw = (Math.abs(v) / maxAbs) * barArea;
    ctx.fillStyle = colors[i] || '#38bdf8';
    ctx.fillRect(labelW, y - rowH * 0.3, bw, rowH * 0.6);
    ctx.fillStyle = '#dbe7f5';
    ctx.font = '9px ui-monospace, monospace';
    ctx.fillText(v.toFixed(2), labelW + bw + 3, y + 3);
    ctx.font = '10px sans-serif';
  }
}
