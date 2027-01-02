import React, { useEffect, useMemo, useRef, useState } from 'react';
import { Pause, Play, RotateCcw, StepForward } from 'lucide-react';
import {
  generateDataset,
  initMlp,
  predictProb,
  trainEpoch,
  type ActivationKind,
  type DatasetKind,
  type TinyMlp,
} from './mlPlaygroundEngine';

interface HistoryPoint {
  epoch: number;
  loss: number;
  acc: number;
}

export const MlPlayground: React.FC = () => {
  const [dataset, setDataset] = useState<DatasetKind>('moons');
  const [noise, setNoise] = useState(0.14);
  const [seed, setSeed] = useState(42);
  const [hidden, setHidden] = useState(8);
  const [activation, setActivation] = useState<ActivationKind>('tanh');
  const [lr, setLr] = useState(0.24);
  const [l2, setL2] = useState(0.002);
  const [running, setRunning] = useState(false);
  const [speedMs, setSpeedMs] = useState<number>(120);
  const [history, setHistory] = useState<HistoryPoint[]>([]);
  const [epoch, setEpoch] = useState(0);

  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const modelRef = useRef<TinyMlp>(initMlp(hidden, activation, seed));

  const points = useMemo(() => generateDataset(dataset, 160, noise, seed), [dataset, noise, seed]);

  const draw = () => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    const size = 300;
    const cells = 44;
    const cellPx = size / cells;
    const minX = -2.05;
    const maxX = 2.05;
    const range = maxX - minX;

    ctx.clearRect(0, 0, size, size);
    const m = modelRef.current;

    for (let gy = 0; gy < cells; gy += 1) {
      const y = maxX - ((gy + 0.5) / cells) * range;
      for (let gx = 0; gx < cells; gx += 1) {
        const x = minX + ((gx + 0.5) / cells) * range;
        const p = predictProb(m, x, y);
        // Teal for class 1, amber/orange for class 0
        const r = Math.round(234 * (1 - p) + 15 * p);
        const g = Math.round(138 * (1 - p) + 118 * p);
        const b = Math.round(62 * (1 - p) + 110 * p);
        ctx.fillStyle = `rgba(${r}, ${g}, ${b}, ${0.14 + Math.abs(p - 0.5) * 0.55})`;
        ctx.fillRect(gx * cellPx, gy * cellPx, cellPx + 0.6, cellPx + 0.6);
      }
    }

    // Axes + numeric ticks (-2, 0, +2)
    ctx.strokeStyle = 'rgba(100, 116, 139, 0.55)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(size / 2, 0);
    ctx.lineTo(size / 2, size);
    ctx.moveTo(0, size / 2);
    ctx.lineTo(size, size / 2);
    ctx.stroke();

    ctx.font = '11px ui-monospace, SFMono-Regular, monospace';
    ctx.fillStyle = 'rgba(15, 23, 42, 0.72)';
    ctx.fillText('-2', 6, size / 2 - 4);
    ctx.fillText('+2', size - 20, size / 2 - 4);
    ctx.fillText('+2', size / 2 + 5, 13);
    ctx.fillText('-2', size / 2 + 5, size - 6);
    ctx.fillText('0', size / 2 + 4, size / 2 - 4);

    // Points
    for (const pt of points) {
      const px = ((pt.x - minX) / range) * size;
      const py = ((maxX - pt.y) / range) * size;
      ctx.beginPath();
      ctx.arc(px, py, 4.2, 0, Math.PI * 2);
      ctx.fillStyle = pt.label === 1 ? '#0f766e' : '#d97706';
      ctx.fill();
      ctx.lineWidth = 1.25;
      ctx.strokeStyle = '#ffffff';
      ctx.stroke();
    }
  };

  const resetModel = () => {
    setRunning(false);
    modelRef.current = initMlp(hidden, activation, seed);
    const { loss, accuracy } = trainEpoch(modelRef.current, points, 0, l2);
    setEpoch(0);
    setHistory([{ epoch: 0, loss, acc: accuracy }]);
    requestAnimationFrame(draw);
  };

  useEffect(() => {
    resetModel();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [dataset, noise, seed, hidden, activation]);

  useEffect(() => {
    draw();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [history]);

  const stepBatch = (steps = 5) => {
    let last = { loss: 0, accuracy: 0 };
    const newEntries: HistoryPoint[] = [];
    let ep = epoch;
    for (let i = 0; i < steps; i += 1) {
      ep += 1;
      last = trainEpoch(modelRef.current, points, lr, l2);
      newEntries.push({ epoch: ep, loss: last.loss, acc: last.accuracy });
    }
    setEpoch(ep);
    setHistory((prev) => [...prev, ...newEntries].slice(-240));
  };

  useEffect(() => {
    if (!running) return;
    const id = window.setInterval(() => stepBatch(speedMs >= 250 ? 1 : speedMs >= 100 ? 2 : 4), speedMs);
    return () => window.clearInterval(id);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [running, epoch, lr, l2, points, speedMs]);

  const latest = history[history.length - 1];
  const maxLoss = Math.max(0.8, ...history.map((h) => h.loss)) * 1.1;

  return (
    <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
      <div className="lg:col-span-4 rounded-xl border p-4 space-y-3" style={{ background: 'var(--surface)', borderColor: 'var(--border)' }}>
        <div className="flex flex-wrap gap-2">
          <button
            type="button"
            onClick={() => setRunning((r) => !r)}
            className="text-xs font-semibold px-3.5 py-2 rounded-lg flex items-center gap-1.5 cursor-pointer"
            style={{ background: 'var(--accent)', color: 'var(--accent-text)' }}
          >
            {running ? <Pause size={13} /> : <Play size={13} />}
            {running ? 'Pause' : 'Train'}
          </button>
          <button
            type="button"
            onClick={() => stepBatch(10)}
            className="text-xs font-medium px-3 py-2 rounded-lg border flex items-center gap-1 cursor-pointer"
            style={{ background: 'var(--surface-2)', borderColor: 'var(--border)' }}
          >
            <StepForward size={13} /> +10 Epochs
          </button>
          <button
            type="button"
            onClick={resetModel}
            className="text-xs font-medium px-3 py-2 rounded-lg border flex items-center gap-1 cursor-pointer"
            style={{ background: 'var(--surface)', borderColor: 'var(--border)' }}
          >
            <RotateCcw size={13} /> Reset
          </button>
        </div>

        <div className="grid grid-cols-2 gap-3 text-xs">
          <label className="space-y-1">
            <span className="font-medium">Dataset</span>
            <select id="ml-dataset" name="ml-dataset" value={dataset} onChange={(e) => setDataset(e.target.value as DatasetKind)} className="w-full px-2 py-1.5 rounded-lg border" style={{ background: 'var(--surface-2)', borderColor: 'var(--border)' }}>
              <option value="moons">Two Moons</option>
              <option value="circles">Circles</option>
              <option value="xor">XOR</option>
              <option value="blobs">Linear Blobs</option>
            </select>
          </label>
          <label className="space-y-1">
            <span className="font-medium">Activation</span>
            <select id="ml-activation" name="ml-activation" value={activation} onChange={(e) => setActivation(e.target.value as ActivationKind)} className="w-full px-2 py-1.5 rounded-lg border" style={{ background: 'var(--surface-2)', borderColor: 'var(--border)' }}>
              <option value="tanh">tanh</option>
              <option value="relu">ReLU</option>
            </select>
          </label>
        </div>

        <div className="space-y-2.5 text-xs">
          <label className="block space-y-1">
            <div className="flex justify-between"><span>Learning Rate</span><span className="font-mono font-semibold">{lr.toFixed(2)}</span></div>
            <input id="ml-lr" name="ml-lr" type="range" min={0.02} max={1.0} step={0.02} value={lr} onChange={(e) => setLr(Number(e.target.value))} className="w-full" />
          </label>
          <label className="block space-y-1">
            <div className="flex justify-between"><span>Hidden Units</span><span className="font-mono font-semibold">{hidden}</span></div>
            <input id="ml-hidden" name="ml-hidden" type="range" min={2} max={16} step={1} value={hidden} onChange={(e) => setHidden(Number(e.target.value))} className="w-full" />
          </label>
          <label className="block space-y-1">
            <div className="flex justify-between"><span>L2 Regularization</span><span className="font-mono font-semibold">{l2.toFixed(4)}</span></div>
            <input id="ml-l2" name="ml-l2" type="range" min={0} max={0.05} step={0.001} value={l2} onChange={(e) => setL2(Number(e.target.value))} className="w-full" />
          </label>
          <label className="block space-y-1">
            <div className="flex justify-between"><span>Noise</span><span className="font-mono font-semibold">{noise.toFixed(2)}</span></div>
            <input id="ml-noise" name="ml-noise" type="range" min={0.02} max={0.4} step={0.02} value={noise} onChange={(e) => setNoise(Number(e.target.value))} className="w-full" />
          </label>
          <label className="flex items-center justify-between gap-2">
            <span>Speed</span>
            <select
              id="ml-speed"
              name="ml-speed"
              value={speedMs}
              onChange={(e) => setSpeedMs(Number(e.target.value))}
              className="w-28 px-2 py-1 rounded border text-xs"
              style={{ background: 'var(--surface-2)', borderColor: 'var(--border)' }}
            >
              <option value={280}>Slow (1 ep)</option>
              <option value={120}>Normal (2 ep)</option>
              <option value={50}>Fast (4 ep)</option>
            </select>
          </label>
          <label className="flex items-center justify-between gap-2">
            <span>Seed</span>
            <input id="ml-seed" name="ml-seed" type="number" value={seed} onChange={(e) => setSeed(Number(e.target.value) || 0)} className="w-24 px-2 py-1 rounded border font-mono text-xs" style={{ background: 'var(--surface-2)', borderColor: 'var(--border)' }} />
          </label>
        </div>

        <div className="grid grid-cols-3 gap-2 pt-2 border-t text-center" style={{ borderColor: 'var(--border)' }}>
          <div className="p-2 rounded-lg" style={{ background: 'var(--surface-2)' }}>
            <div className="text-xs" style={{ color: 'var(--muted)' }}>Epoch</div>
            <div className="font-mono font-bold text-sm">{epoch}</div>
          </div>
          <div className="p-2 rounded-lg" style={{ background: 'var(--surface-2)' }}>
            <div className="text-xs" style={{ color: 'var(--muted)' }}>BCE Loss</div>
            <div className="font-mono font-bold text-sm">{latest ? latest.loss.toFixed(3) : '—'}</div>
          </div>
          <div className="p-2 rounded-lg" style={{ background: 'var(--surface-2)' }}>
            <div className="text-xs" style={{ color: 'var(--muted)' }}>Accuracy</div>
            <div className="font-mono font-bold text-sm">{latest ? `${(latest.acc * 100).toFixed(1)}%` : '—'}</div>
          </div>
        </div>
        <p className="text-xs" style={{ color: 'var(--muted)' }}>
          Epoch 0 starts with random weights before any gradient step.
        </p>
      </div>

      <div className="lg:col-span-8 grid grid-cols-1 md:grid-cols-2 gap-4">
        <div className="rounded-xl border p-4 space-y-2 flex flex-col items-center" style={{ background: 'var(--surface)', borderColor: 'var(--border)' }}>
          <h3 className="text-xs font-semibold w-full">Live Decision Boundary (2-Layer MLP)</h3>
          <div className="relative flex flex-col items-center gap-1">
            <div className="flex items-center gap-1.5">
              <span className="font-mono text-xs" style={{ color: 'var(--muted)' }}>x₂</span>
              <canvas ref={canvasRef} width={300} height={300} className="w-full max-w-[280px] aspect-square rounded-[4px] border" style={{ borderColor: 'var(--border)' }} />
            </div>
            <span className="font-mono text-xs" style={{ color: 'var(--muted)' }}>x₁ (feature 1, −2.05 to +2.05)</span>
          </div>
          <p className="text-xs text-center" style={{ color: 'var(--muted)' }}>
            Real batch gradient descent on 160 points running locally in TypeScript.
          </p>
        </div>

        <div className="rounded-[6px] border p-4 space-y-2" style={{ background: 'var(--surface)', borderColor: 'var(--border)' }}>
          <h3 className="text-xs font-semibold">Loss &amp; Accuracy Curve (dual Y-axes)</h3>
          <svg viewBox="0 0 360 230" className="w-full" role="img" aria-label="Training loss and accuracy curve with dual Y axes">
            {/* Axes */}
            <line x1={46} y1={16} x2={46} y2={176} stroke="var(--danger)" strokeWidth={1} />
            <line x1={314} y1={16} x2={314} y2={176} stroke="var(--accent)" strokeWidth={1} />
            <line x1={46} y1={176} x2={314} y2={176} stroke="var(--border-strong)" strokeWidth={1} />
            {[0, 0.5, 1].map((f) => {
              const y = 16 + f * 160;
              const lossTick = ((1 - f) * maxLoss).toFixed(2);
              const accTick = `${Math.round((1 - f) * 100)}%`;
              return (
                <g key={f}>
                  <line x1={46} y1={y} x2={314} y2={y} stroke="var(--border)" strokeWidth={0.8} strokeDasharray="2 3" />
                  <text x={40} y={y + 4} fontSize="12" fill="var(--danger)" textAnchor="end" className="font-mono">
                    {lossTick}
                  </text>
                  <text x={320} y={y + 4} fontSize="12" fill="var(--accent)" textAnchor="start" className="font-mono">
                    {accTick}
                  </text>
                </g>
              );
            })}
            {/* X-axis epoch ticks */}
            <text x={46} y={194} fontSize="12" fill="var(--muted)" textAnchor="start" className="font-mono">0</text>
            <text x={180} y={194} fontSize="12" fill="var(--muted)" textAnchor="middle" className="font-mono">
              {history.length > 1 ? `epoch ${Math.floor((history.length - 1) / 2)}` : 'epochs'}
            </text>
            <text x={314} y={194} fontSize="12" fill="var(--muted)" textAnchor="end" className="font-mono">
              {history.length > 1 ? history.length - 1 : ''}
            </text>
            {history.length <= 1 ? (
              <text x={180} y={100} fontSize="12" fill="var(--muted)" textAnchor="middle">
                Click +10 Epochs or Train to plot live curves
              </text>
            ) : (
              <>
                <polyline
                  fill="none"
                  stroke="var(--danger)"
                  strokeWidth={2}
                  points={history
                    .map((h, i) => {
                      const x = 46 + (i / Math.max(1, history.length - 1)) * 268;
                      const y = 16 + (1 - Math.min(1, h.loss / maxLoss)) * 160;
                      return `${x},${y}`;
                    })
                    .join(' ')}
                />
                <polyline
                  fill="none"
                  stroke="var(--accent)"
                  strokeWidth={2}
                  points={history
                    .map((h, i) => {
                      const x = 46 + (i / Math.max(1, history.length - 1)) * 268;
                      const y = 16 + (1 - h.acc) * 160;
                      return `${x},${y}`;
                    })
                    .join(' ')}
                />
              </>
            )}
            <text x={46} y={218} fontSize="12" fill="var(--danger)" fontWeight="600">● Loss (left axis)</text>
            <text x={314} y={218} fontSize="12" fill="var(--accent)" fontWeight="600" textAnchor="end">● Accuracy % (right axis)</text>
          </svg>
        </div>
      </div>
    </div>
  );
};
