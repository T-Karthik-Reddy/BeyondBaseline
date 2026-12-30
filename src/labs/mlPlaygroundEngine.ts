export type DatasetKind = 'moons' | 'circles' | 'xor' | 'blobs';
export type ActivationKind = 'tanh' | 'relu';

export interface DataPoint {
  x: number;
  y: number;
  label: 0 | 1;
}

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function gaussian(rng: () => number): number {
  const u1 = Math.max(1e-7, rng());
  const u2 = rng();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

export function generateDataset(kind: DatasetKind, n: number, noise: number, seed: number): DataPoint[] {
  const rng = mulberry32(seed);
  const pts: DataPoint[] = [];
  const half = Math.floor(n / 2);

  if (kind === 'moons') {
    for (let i = 0; i < half; i += 1) {
      const a = (Math.PI * i) / Math.max(1, half - 1);
      pts.push({
        x: Math.cos(a) * 0.9 - 0.35 + gaussian(rng) * noise,
        y: Math.sin(a) * 0.9 - 0.2 + gaussian(rng) * noise,
        label: 0,
      });
    }
    for (let i = 0; i < n - half; i += 1) {
      const a = (Math.PI * i) / Math.max(1, n - half - 1);
      pts.push({
        x: 1 - Math.cos(a) * 0.9 - 0.15 + gaussian(rng) * noise,
        y: 0.5 - Math.sin(a) * 0.9 - 0.2 + gaussian(rng) * noise,
        label: 1,
      });
    }
  } else if (kind === 'circles') {
    for (let i = 0; i < n; i += 1) {
      const label: 0 | 1 = i < half ? 0 : 1;
      const r = (label === 0 ? 0.5 : 1.15) + gaussian(rng) * noise * 0.6;
      const a = rng() * Math.PI * 2;
      pts.push({ x: Math.cos(a) * r, y: Math.sin(a) * r, label });
    }
  } else if (kind === 'xor') {
    for (let i = 0; i < n; i += 1) {
      const qx = rng() < 0.5 ? -0.75 : 0.75;
      const qy = rng() < 0.5 ? -0.75 : 0.75;
      const label: 0 | 1 = qx * qy > 0 ? 1 : 0;
      pts.push({
        x: qx + gaussian(rng) * (0.28 + noise * 0.8),
        y: qy + gaussian(rng) * (0.28 + noise * 0.8),
        label,
      });
    }
  } else {
    for (let i = 0; i < n; i += 1) {
      const label: 0 | 1 = i < half ? 0 : 1;
      const cx = label === 0 ? -0.7 : 0.7;
      const cy = label === 0 ? -0.5 : 0.5;
      pts.push({
        x: cx + gaussian(rng) * (0.35 + noise * 0.9),
        y: cy + gaussian(rng) * (0.35 + noise * 0.9),
        label,
      });
    }
  }
  return pts;
}

export interface TinyMlp {
  hidden: number;
  activation: ActivationKind;
  w1: Float64Array; // [hidden * 2]
  b1: Float64Array; // [hidden]
  w2: Float64Array; // [hidden]
  b2: number;
}

export function initMlp(hidden: number, activation: ActivationKind, seed: number): TinyMlp {
  const rng = mulberry32(seed + 1337);
  const scale1 = Math.sqrt(2 / (2 + hidden)) * 1.4;
  const scale2 = Math.sqrt(2 / (hidden + 1)) * 1.4;
  const w1 = new Float64Array(hidden * 2);
  const b1 = new Float64Array(hidden);
  const w2 = new Float64Array(hidden);
  for (let i = 0; i < w1.length; i += 1) w1[i] = gaussian(rng) * scale1;
  for (let i = 0; i < hidden; i += 1) w2[i] = gaussian(rng) * scale2;
  return { hidden, activation, w1, b1, w2, b2: 0 };
}

function act(z: number, kind: ActivationKind): number {
  return kind === 'tanh' ? Math.tanh(z) : z > 0 ? z : 0;
}

function actDeriv(z: number, h: number, kind: ActivationKind): number {
  return kind === 'tanh' ? 1 - h * h : z > 0 ? 1 : 0;
}

function sigmoid(z: number): number {
  if (z >= 0) return 1 / (1 + Math.exp(-z));
  const e = Math.exp(z);
  return e / (1 + e);
}

export function predictProb(m: TinyMlp, x: number, y: number): number {
  let logit = m.b2;
  for (let j = 0; j < m.hidden; j += 1) {
    const z = m.w1[j * 2] * x + m.w1[j * 2 + 1] * y + m.b1[j];
    logit += m.w2[j] * act(z, m.activation);
  }
  return sigmoid(logit);
}

export function trainEpoch(
  m: TinyMlp,
  pts: DataPoint[],
  lr: number,
  l2: number
): { loss: number; accuracy: number } {
  const n = pts.length;
  const hCount = m.hidden;
  const dw1 = new Float64Array(hCount * 2);
  const db1 = new Float64Array(hCount);
  const dw2 = new Float64Array(hCount);
  let db2 = 0;
  let lossSum = 0;
  let correct = 0;

  const zs = new Float64Array(hCount);
  const hs = new Float64Array(hCount);

  for (let i = 0; i < n; i += 1) {
    const p = pts[i];
    let logit = m.b2;
    for (let j = 0; j < hCount; j += 1) {
      const z = m.w1[j * 2] * p.x + m.w1[j * 2 + 1] * p.y + m.b1[j];
      const h = act(z, m.activation);
      zs[j] = z;
      hs[j] = h;
      logit += m.w2[j] * h;
    }
    const prob = sigmoid(logit);
    const err = prob - p.label;
    lossSum += Math.max(logit, 0) - logit * p.label + Math.log1p(Math.exp(-Math.abs(logit)));
    if ((prob >= 0.5 ? 1 : 0) === p.label) correct += 1;

    db2 += err;
    for (let j = 0; j < hCount; j += 1) {
      dw2[j] += err * hs[j];
      const dz = err * m.w2[j] * actDeriv(zs[j], hs[j], m.activation);
      db1[j] += dz;
      dw1[j * 2] += dz * p.x;
      dw1[j * 2 + 1] += dz * p.y;
    }
  }

  let reg = 0;
  for (let j = 0; j < hCount; j += 1) {
    const w0 = m.w1[j * 2];
    const w1 = m.w1[j * 2 + 1];
    reg += w0 * w0 + w1 * w1 + m.w2[j] * m.w2[j];
    m.w1[j * 2] -= lr * (dw1[j * 2] / n + l2 * w0);
    m.w1[j * 2 + 1] -= lr * (dw1[j * 2 + 1] / n + l2 * w1);
    m.b1[j] -= lr * (db1[j] / n);
    m.w2[j] -= lr * (dw2[j] / n + l2 * m.w2[j]);
  }
  m.b2 -= lr * (db2 / n);

  return {
    loss: lossSum / n + 0.5 * l2 * reg,
    accuracy: correct / Math.max(1, n),
  };
}
