export type RGB = [number, number, number];

function hslToRgb(h: number, s: number, l: number): RGB {
  const c = (1 - Math.abs(2 * l - 1)) * s;
  const hp = (((h % 360) + 360) % 360) / 60;
  const x = c * (1 - Math.abs((hp % 2) - 1));
  let r = 0, g = 0, b = 0;
  if (hp < 1) [r, g, b] = [c, x, 0];
  else if (hp < 2) [r, g, b] = [x, c, 0];
  else if (hp < 3) [r, g, b] = [0, c, x];
  else if (hp < 4) [r, g, b] = [0, x, c];
  else if (hp < 5) [r, g, b] = [x, 0, c];
  else [r, g, b] = [c, 0, x];
  const m = l - c / 2;
  return [r + m, g + m, b + m];
}

const HUES = [205, 145, 30, 275, 350, 180, 85, 245, 18, 120, 315, 55];

export function regionColor(idx: number, total = 10): RGB {
  // Carefully spaced distinct hues for coarse regions
  const palette: RGB[] = [
    [0.29, 0.62, 0.98],
    [0.18, 0.82, 0.68],
    [0.98, 0.62, 0.24],
    [0.68, 0.42, 0.98],
    [0.98, 0.36, 0.46],
    [0.22, 0.80, 0.86],
    [0.58, 0.86, 0.25],
    [0.38, 0.50, 0.99],
    [0.98, 0.45, 0.18],
    [0.45, 0.90, 0.45],
  ];
  if (idx >= 0 && idx < palette.length) return palette[idx];
  return hslToRgb(HUES[idx % HUES.length] + idx * 7, 0.72, 0.6);
}

export function rgbToCss(c: RGB): string {
  const to255 = (x: number) => Math.round(Math.max(0, Math.min(1, x)) * 255);
  return `rgb(${to255(c[0])}, ${to255(c[1])}, ${to255(c[2])})`;
}

export function rgbToHex(c: RGB): string {
  const to255 = (x: number) => Math.round(Math.max(0, Math.min(1, x)) * 255);
  return '#' + [c[0], c[1], c[2]].map((v) => to255(v).toString(16).padStart(2, '0')).join('');
}

// Diverging activity colormap: negative blue -> neutral dark slate -> positive amber/orange
export function activityColor(a: number): RGB {
  const t = Math.max(-1, Math.min(1, a));
  const neutral: RGB = [0.10, 0.15, 0.23];
  if (t < 0) {
    const k = Math.pow(-t, 0.7);
    const cold: RGB = [0.22, 0.62, 1.0];
    return [neutral[0] + (cold[0] - neutral[0]) * k, neutral[1] + (cold[1] - neutral[1]) * k, neutral[2] + (cold[2] - neutral[2]) * k];
  }
  const k = Math.pow(t, 0.7);
  const warm: RGB = [1.0, 0.56, 0.18];
  return [neutral[0] + (warm[0] - neutral[0]) * k, neutral[1] + (warm[1] - neutral[1]) * k, neutral[2] + (warm[2] - neutral[2]) * k];
}

export function heatColor(tIn: number): RGB {
  const t = Math.max(0, Math.min(1, tIn));
  // dark -> blue -> cyan -> yellow
  if (t < 0.33) {
    const k = t / 0.33;
    return [0.05 + 0.05 * k, 0.08 + 0.35 * k, 0.16 + 0.65 * k];
  }
  if (t < 0.66) {
    const k = (t - 0.33) / 0.33;
    return [0.10 + 0.85 * k, 0.43 + 0.45 * k, 0.81 - 0.55 * k];
  }
  const k = (t - 0.66) / 0.34;
  return [0.95, 0.88 + 0.08 * k, 0.26 - 0.1 * k];
}

export const EVENT_COLORS: Record<string, string> = {
  synapse_creation: '#2dd4bf',
  synapse_pruning: '#f472b6',
  weight_change: '#facc15',
  stimulation: '#38bdf8',
  task_transition: '#a78bfa',
  lesion: '#ef4444',
  cell_birth: '#4ade80',
  cell_death: '#94a3b8',
  checkpoint: '#60a5fa',
  numerical_warning: '#f87171',
  command: '#94a3b8',
  phase_transition: '#22d3ee',
  snapshot: '#818cf8',
  eval: '#c084fc',
  control: '#fb923c',
};
