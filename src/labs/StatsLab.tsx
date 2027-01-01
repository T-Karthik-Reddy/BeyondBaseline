import React, { useMemo, useState } from 'react';
import { RefreshCw } from 'lucide-react';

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
  return Math.sqrt(-2 * Math.log(Math.max(1e-8, rng()))) * Math.cos(2 * Math.PI * rng());
}

/** Abramowitz & Stegun approximation for erfc(x), x >= 0 (max err < 1.5e-7). */
function erfc(x: number): number {
  const z = Math.abs(x);
  const t = 1 / (1 + 0.5 * z);
  const ans =
    t *
    Math.exp(
      -z * z -
        1.26551223 +
        t *
          (1.00002368 +
            t *
              (0.37409196 +
                t *
                  (0.09678418 +
                    t *
                      (-0.18628806 +
                        t *
                          (0.27886807 +
                            t *
                              (-1.13520398 +
                                t * (1.48851587 + t * (-0.82215223 + t * 0.17087277))))))))
    );
  return x >= 0 ? ans : 2 - ans;
}

type CalibMode = 'calibrated' | 'overconfident' | 'underconfident';

export const StatsLab: React.FC = () => {
  // 1. Bootstrap CI
  const [nSamples, setNSamples] = useState(120);
  const [trueLift, setTrueLift] = useState(0.025);
  const [resamples, setResamples] = useState(400);
  const [bootSeed, setBootSeed] = useState(17);

  // 2. McNemar paired test
  const [mcB, setMcB] = useState(28);
  const [mcC, setMcC] = useState(14);

  // 3. p-Hacking / multiple comparisons
  const [numTests, setNumTests] = useState(20);
  const [alpha, setAlpha] = useState(0.05);

  // 5. Statistical Power & Sample-Size Analysis (two-proportion z-test)
  const [baseRate, setBaseRate] = useState(0.12);
  const [mdePp, setMdePp] = useState(0.03);
  const [powerTarget, setPowerTarget] = useState(0.8);

  const powerCalc = useMemo(() => {
    const p1 = baseRate;
    const p2 = Math.min(0.99, p1 + mdePp);
    const pBar = 0.5 * (p1 + p2);
    const zAlpha = 1.95996; // two-sided alpha=0.05
    const zBeta = powerTarget >= 0.9 ? 1.28155 : powerTarget >= 0.85 ? 1.03643 : 0.84162;
    const num = Math.pow(
      zAlpha * Math.sqrt(2 * pBar * (1 - pBar)) + zBeta * Math.sqrt(p1 * (1 - p1) + p2 * (1 - p2)),
      2
    );
    const nPerArm = Math.ceil(num / Math.max(1e-6, Math.pow(p2 - p1, 2)));
    const curve = [0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08].map((d) => {
      const q2 = Math.min(0.99, p1 + d);
      const qBar = 0.5 * (p1 + q2);
      const se = Math.sqrt(qBar * (1 - qBar) * (2 / nPerArm));
      const z = Math.abs(q2 - p1) / Math.max(1e-6, se) - zAlpha;
      const pwr = 0.5 * erfc(-z / Math.SQRT2);
      return { mde: d, power: Math.max(0.02, Math.min(0.999, pwr)) };
    });
    return { nPerArm, totalN: nPerArm * 2, curve, p2 };
  }, [baseRate, mdePp, powerTarget]);
  const [hackSeed, setHackSeed] = useState(9);

  // 4. Calibration
  const [calibMode, setCalibMode] = useState<CalibMode>('overconfident');

  const boot = useMemo(() => {
    const rng = mulberry32(bootSeed);
    const diffs = Array.from({ length: nSamples }, () => trueLift + gaussian(rng) * 0.12);
    const obsMean = diffs.reduce((a, b) => a + b, 0) / nSamples;

    const means: number[] = [];
    for (let b = 0; b < resamples; b += 1) {
      let s = 0;
      for (let i = 0; i < nSamples; i += 1) s += diffs[Math.floor(rng() * nSamples)];
      means.push(s / nSamples);
    }
    means.sort((a, b) => a - b);
    const lo = means[Math.floor(resamples * 0.025)];
    const hi = means[Math.min(resamples - 1, Math.floor(resamples * 0.975))];

    const minV = means[0];
    const maxV = means[means.length - 1];
    const bins = 18;
    const counts = new Array<number>(bins).fill(0);
    const span = Math.max(1e-6, maxV - minV);
    for (const v of means) {
      const idx = Math.min(bins - 1, Math.floor(((v - minV) / span) * bins));
      counts[idx] += 1;
    }
    return { obsMean, lo, hi, minV, maxV, counts, maxCount: Math.max(...counts, 1), excludesZero: lo > 0 || hi < 0 };
  }, [nSamples, trueLift, resamples, bootSeed]);

  const mcnemar = useMemo(() => {
    const total = mcB + mcC;
    if (total === 0) return { chi2: 0, p: 1, z: 0 };
    const chi2 = ((Math.abs(mcB - mcC) - 1) ** 2) / total;
    const z = Math.sqrt(Math.max(0, chi2));
    const p = erfc(z / Math.SQRT2);
    return { chi2: Math.max(0, chi2), p: Math.min(1, p), z };
  }, [mcB, mcC]);

  const hack = useMemo(() => {
    const rng = mulberry32(hackSeed + numTests * 31);
    const pvals = Array.from({ length: numTests }, () => rng()); // Uniform(0,1) under true H0!
    const bonf = alpha / numTests;
    const falsePos = pvals.filter((p) => p < alpha).length;
    const bonfFP = pvals.filter((p) => p < bonf).length;
    const fwer = 1 - (1 - alpha) ** numTests;
    return { pvals, bonf, falsePos, bonfFP, fwer, minP: Math.min(...pvals) };
  }, [numTests, alpha, hackSeed]);

  const calib = useMemo(() => {
    const confs = [0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95];
    const empirical = confs.map((c) => {
      if (calibMode === 'calibrated') return c;
      if (calibMode === 'overconfident') return 0.5 + (c - 0.5) * 0.55;
      return Math.min(0.99, Math.max(0.01, 0.5 + (c - 0.5) * 1.45));
    });
    const ece = confs.reduce((s, c, i) => s + Math.abs(c - empirical[i]), 0) / confs.length;
    const brier = confs.reduce((s, c, i) => {
      const y = empirical[i];
      return s + y * (1 - c) ** 2 + (1 - y) * c ** 2;
    }, 0) / confs.length;
    return { confs, empirical, ece, brier };
  }, [calibMode]);

  return (
    <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
      {/* 1. Bootstrap CI */}
      <section className="rounded-xl border p-4 space-y-3" style={{ background: 'var(--surface)', borderColor: 'var(--border)' }}>
        <div className="flex items-center justify-between gap-2">
          <h2 className="text-sm font-bold">1. Bootstrap 95% Confidence Interval</h2>
          <button
            type="button"
            onClick={() => setBootSeed((s) => s + 1)}
            className="text-xs px-2.5 py-1 rounded-lg border flex items-center gap-1 cursor-pointer"
            style={{ background: 'var(--surface-2)', borderColor: 'var(--border)' }}
          >
            <RefreshCw size={12} /> Resample
          </button>
        </div>
        <div className="grid grid-cols-3 gap-2 text-xs">
          <label className="space-y-1">
            <span className="block" style={{ color: 'var(--muted)' }}>n={nSamples}</span>
            <input id="st-n" name="st-n" type="range" min={30} max={400} step={10} value={nSamples} onChange={(e) => setNSamples(Number(e.target.value))} className="w-full" />
          </label>
          <label className="space-y-1">
            <span className="block" style={{ color: 'var(--muted)' }}>Lift {(trueLift * 100).toFixed(1)}%</span>
            <input id="st-lift" name="st-lift" type="range" min={-0.02} max={0.08} step={0.005} value={trueLift} onChange={(e) => setTrueLift(Number(e.target.value))} className="w-full" />
          </label>
          <label className="space-y-1">
            <span className="block" style={{ color: 'var(--muted)' }}>B={resamples}</span>
            <input id="st-b" name="st-b" type="range" min={100} max={1000} step={100} value={resamples} onChange={(e) => setResamples(Number(e.target.value))} className="w-full" />
          </label>
        </div>
        <svg viewBox="0 0 340 120" className="w-full" role="img" aria-label="Bootstrap mean difference histogram">
          {boot.counts.map((c, i) => {
            const x = 16 + (i / boot.counts.length) * 308;
            const bw = 308 / boot.counts.length - 1.5;
            const bh = (c / boot.maxCount) * 80;
            const val = boot.minV + ((i + 0.5) / boot.counts.length) * (boot.maxV - boot.minV);
            const inCi = val >= boot.lo && val <= boot.hi;
            return (
              <rect
                key={i}
                x={x}
                y={96 - bh}
                width={Math.max(2, bw)}
                height={bh}
                rx={2}
                fill={inCi ? 'var(--accent)' : 'var(--border)'}
              />
            );
          })}
          {boot.minV <= 0 && boot.maxV >= 0 && (
            <line
              x1={16 + ((0 - boot.minV) / Math.max(1e-6, boot.maxV - boot.minV)) * 308}
              x2={16 + ((0 - boot.minV) / Math.max(1e-6, boot.maxV - boot.minV)) * 308}
              y1={8}
              y2={98}
              stroke="var(--danger)"
              strokeDasharray="3 2"
              strokeWidth={1.5}
            />
          )}
          <text x={16} y={112} fontSize="9.5" fill="var(--muted)">{`${(boot.minV * 100).toFixed(1)}%`}</text>
          <text x={324} y={112} fontSize="9.5" fill="var(--muted)" textAnchor="end">{`${(boot.maxV * 100).toFixed(1)}%`}</text>
        </svg>
        <div className="text-xs font-mono flex flex-wrap justify-between gap-2 px-3 py-2 rounded-lg" style={{ background: 'var(--surface-2)' }}>
          <span>Mean: <strong>{(boot.obsMean * 100).toFixed(2)}%</strong> · 95% CI: [{(boot.lo * 100).toFixed(2)}%, {(boot.hi * 100).toFixed(2)}%]</span>
          <span style={{ color: boot.excludesZero ? 'var(--ok)' : 'var(--warn)' }}>
            {boot.excludesZero ? 'Excludes 0' : 'Overlaps 0 (inconclusive)'}
          </span>
        </div>
      </section>

      {/* 2. McNemar Paired Test */}
      <section className="rounded-xl border p-4 space-y-3" style={{ background: 'var(--surface)', borderColor: 'var(--border)' }}>
        <h2 className="text-sm font-bold">2. Paired Significance Test (McNemar)</h2>
        <p className="text-xs" style={{ color: 'var(--muted)' }}>
          Compare two classifiers evaluated on the <strong>exact same validation set</strong> using only their discordant predictions:
        </p>
        <div className="grid grid-cols-2 gap-3 text-xs">
          <label className="space-y-1">
            <span className="font-medium block">b: Model A right, B wrong</span>
            <input id="st-mcb" name="st-mcb" type="number" min={0} max={500} value={mcB} onChange={(e) => setMcB(Math.max(0, Number(e.target.value) || 0))} className="w-full px-3 py-2 rounded-lg border font-mono" style={{ background: 'var(--surface-2)', borderColor: 'var(--border)' }} />
          </label>
          <label className="space-y-1">
            <span className="font-medium block">c: Model A wrong, B right</span>
            <input id="st-mcc" name="st-mcc" type="number" min={0} max={500} value={mcC} onChange={(e) => setMcC(Math.max(0, Number(e.target.value) || 0))} className="w-full px-3 py-2 rounded-lg border font-mono" style={{ background: 'var(--surface-2)', borderColor: 'var(--border)' }} />
          </label>
        </div>
        <div className="grid grid-cols-3 gap-2 text-center pt-1">
          <div className="p-2.5 rounded-lg" style={{ background: 'var(--surface-2)' }}>
            <div className="text-[10px]" style={{ color: 'var(--muted)' }}>χ² (corr.)</div>
            <div className="font-mono font-bold text-sm">{mcnemar.chi2.toFixed(2)}</div>
          </div>
          <div className="p-2.5 rounded-lg" style={{ background: 'var(--surface-2)' }}>
            <div className="text-[10px]" style={{ color: 'var(--muted)' }}>p-value</div>
            <div className="font-mono font-bold text-sm">{mcnemar.p < 0.0001 ? '<0.0001' : mcnemar.p.toFixed(4)}</div>
          </div>
          <div className="p-2.5 rounded-lg" style={{ background: mcnemar.p < 0.05 ? 'var(--ok-bg)' : 'var(--warn-bg)' }}>
            <div className="text-[10px]" style={{ color: 'var(--muted)' }}>At α = 0.05</div>
            <div className="font-bold text-xs pt-0.5" style={{ color: mcnemar.p < 0.05 ? 'var(--ok)' : 'var(--warn)' }}>
              {mcnemar.p < 0.05 ? 'Significant' : 'Not sig.'}
            </div>
          </div>
        </div>
        <p className="text-[11px] font-mono" style={{ color: 'var(--muted)' }}>
          Formula: χ² = (|b − c| − 1)² / (b + c) · Uses Edwards continuity correction.
        </p>
      </section>

      {/* 3. Multiple Comparisons / p-Hacking */}
      <section className="rounded-xl border p-4 space-y-3" style={{ background: 'var(--surface)', borderColor: 'var(--border)' }}>
        <div className="flex items-center justify-between gap-2">
          <h2 className="text-sm font-bold">3. p-Hacking &amp; Multiple Comparisons</h2>
          <button
            type="button"
            onClick={() => setHackSeed((s) => s + 1)}
            className="text-xs px-2.5 py-1 rounded-lg border flex items-center gap-1 cursor-pointer"
            style={{ background: 'var(--surface-2)', borderColor: 'var(--border)' }}
          >
            <RefreshCw size={12} /> Re-run
          </button>
        </div>
        <div className="grid grid-cols-2 gap-3 text-xs">
          <label className="space-y-1">
            <span className="block" style={{ color: 'var(--muted)' }}>Null trials tried: {numTests}</span>
            <input id="st-m" name="st-m" type="range" min={1} max={50} value={numTests} onChange={(e) => setNumTests(Number(e.target.value))} className="w-full" />
          </label>
          <label className="space-y-1">
            <span className="block" style={{ color: 'var(--muted)' }}>Significance α: {alpha.toFixed(2)}</span>
            <input id="st-alpha" name="st-alpha" type="range" min={0.01} max={0.1} step={0.01} value={alpha} onChange={(e) => setAlpha(Number(e.target.value))} className="w-full" />
          </label>
        </div>
        <div className="grid grid-cols-3 gap-2 text-center text-xs">
          <div className="p-2.5 rounded-lg" style={{ background: 'var(--danger-bg)' }}>
            <div className="text-[10px]" style={{ color: 'var(--muted)' }}>FWER (theory)</div>
            <div className="font-mono font-bold text-sm" style={{ color: 'var(--danger)' }}>{(hack.fwer * 100).toFixed(1)}%</div>
          </div>
          <div className="p-2.5 rounded-lg" style={{ background: 'var(--surface-2)' }}>
            <div className="text-[10px]" style={{ color: 'var(--muted)' }}>Naive false +</div>
            <div className="font-mono font-bold text-sm">{hack.falsePos} / {numTests}</div>
          </div>
          <div className="p-2.5 rounded-lg" style={{ background: 'var(--ok-bg)' }}>
            <div className="text-[10px]" style={{ color: 'var(--muted)' }}>Bonferroni FP</div>
            <div className="font-mono font-bold text-sm" style={{ color: 'var(--ok)' }}>{hack.bonfFP} / {numTests}</div>
          </div>
        </div>
        <p className="text-[11px] leading-relaxed" style={{ color: 'var(--muted)' }}>
          All {numTests} trials have <strong>zero real effect</strong> (p ~ Uniform(0,1)). Trying {numTests} hyperparameter tweaks raises false-positive risk to {(hack.fwer * 100).toFixed(1)}%; Bonferroni tightens threshold to <code>α/m = {hack.bonf.toFixed(4)}</code>.
        </p>
      </section>

      {/* 4. Probability Calibration */}
      <section className="rounded-xl border p-4 space-y-3" style={{ background: 'var(--surface)', borderColor: 'var(--border)' }}>
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h2 className="text-sm font-bold">4. Reliability Diagram &amp; Calibration</h2>
          <select id="st-calib" name="st-calib" aria-label="Calibration profile" value={calibMode} onChange={(e) => setCalibMode(e.target.value as CalibMode)} className="text-xs px-2.5 py-1 rounded-lg border" style={{ background: 'var(--surface-2)', borderColor: 'var(--border)' }}>
            <option value="overconfident">Overconfident (uncalibrated)</option>
            <option value="calibrated">Well-Calibrated</option>
            <option value="underconfident">Underconfident</option>
          </select>
        </div>
        <svg viewBox="0 0 300 165" className="w-full max-w-[340px] mx-auto" role="img" aria-label="Calibration reliability diagram">
          <line x1="36" y1="140" x2="276" y2="140" stroke="var(--border)" strokeWidth="1" />
          <line x1="36" y1="14" x2="36" y2="140" stroke="var(--border)" strokeWidth="1" />
          <line x1="36" y1="140" x2="276" y2="14" stroke="var(--muted)" strokeDasharray="3 3" strokeWidth="1" />
          <polyline
            fill="none"
            stroke="var(--accent)"
            strokeWidth="2.5"
            points={calib.confs.map((c, i) => `${36 + c * 240},${140 - calib.empirical[i] * 126}`).join(' ')}
          />
          {calib.confs.map((c, i) => (
            <circle key={c} cx={36 + c * 240} cy={140 - calib.empirical[i] * 126} r="3.5" fill="var(--accent)" />
          ))}
          <text x="156" y="158" fontSize="9.5" fill="var(--muted)" textAnchor="middle">Mean Predicted Probability</text>
          <text x="12" y="78" fontSize="9.5" fill="var(--muted)" textAnchor="middle" transform="rotate(-90 12 78)">Actual Freq.</text>
        </svg>
        <div className="text-xs font-mono flex justify-between px-3 py-2 rounded-lg" style={{ background: 'var(--surface-2)' }}>
          <span>ECE: <strong>{calib.ece.toFixed(3)}</strong></span>
          <span>Brier Score: <strong>{calib.brier.toFixed(3)}</strong></span>
        </div>
      </section>

      {/* 5. Statistical Power & Sample-Size Analysis */}
      <section className="lg:col-span-2 rounded-xl border p-4 space-y-3" style={{ background: 'var(--surface)', borderColor: 'var(--border)' }}>
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h2 className="text-sm font-bold">5. Statistical Power &amp; A/B Sample-Size Calculator</h2>
          <div className="flex gap-2 text-[11px] font-mono">
            <span className="px-2.5 py-1 rounded border" style={{ background: 'var(--accent-soft)', borderColor: 'var(--accent)', color: 'var(--accent)' }}>
              n / arm: <strong>{powerCalc.nPerArm.toLocaleString()}</strong>
            </span>
            <span className="px-2.5 py-1 rounded border" style={{ background: 'var(--surface-2)', borderColor: 'var(--border)' }}>
              Total N: <strong>{powerCalc.totalN.toLocaleString()}</strong>
            </span>
          </div>
        </div>
        <div className="grid grid-cols-1 md:grid-cols-3 gap-3 text-xs">
          <label className="space-y-1">
            <span className="block" style={{ color: 'var(--muted)' }}>Baseline rate p₁: {(baseRate * 100).toFixed(0)}%</span>
            <input type="range" min={0.05} max={0.5} step={0.01} value={baseRate} onChange={(e) => setBaseRate(Number(e.target.value))} className="w-full" />
          </label>
          <label className="space-y-1">
            <span className="block" style={{ color: 'var(--muted)' }}>Min Detectable Effect (Δ): +{(mdePp * 100).toFixed(1)} pp (p₂={(powerCalc.p2 * 100).toFixed(1)}%)</span>
            <input type="range" min={0.01} max={0.12} step={0.005} value={mdePp} onChange={(e) => setMdePp(Number(e.target.value))} className="w-full" />
          </label>
          <label className="space-y-1">
            <span className="block" style={{ color: 'var(--muted)' }}>Target Power (1 − β): {(powerTarget * 100).toFixed(0)}%</span>
            <select value={powerTarget} onChange={(e) => setPowerTarget(Number(e.target.value))} className="w-full px-2.5 py-1.5 rounded-lg border" style={{ background: 'var(--surface-2)', borderColor: 'var(--border)' }}>
              <option value={0.8}>80% (standard)</option>
              <option value={0.85}>85%</option>
              <option value={0.9}>90% (high rigor)</option>
            </select>
          </label>
        </div>
        <svg viewBox="0 0 420 110" className="w-full max-w-[520px]" role="img" aria-label="Power curve vs minimum detectable effect">
          <line x1="36" y1="88" x2="404" y2="88" stroke="var(--border)" />
          <line x1="36" y1="12" x2="36" y2="88" stroke="var(--border)" />
          <line x1="36" y1={88 - powerTarget * 74} x2="404" y2={88 - powerTarget * 74} stroke="var(--ok)" strokeDasharray="3 3" />
          <polyline
            fill="none"
            stroke="var(--accent)"
            strokeWidth="2.5"
            points={powerCalc.curve.map((c, i) => `${52 + i * 54},${88 - c.power * 74}`).join(' ')}
          />
          {powerCalc.curve.map((c, i) => (
            <g key={c.mde}>
              <circle cx={52 + i * 54} cy={88 - c.power * 74} r="3.5" fill="var(--accent)" />
              <text x={52 + i * 54} y="102" fontSize="8.5" textAnchor="middle" fill="var(--muted)">+{(c.mde * 100).toFixed(0)}pp</text>
            </g>
          ))}
          <text x="12" y="52" fontSize="8.5" fill="var(--muted)" textAnchor="middle" transform="rotate(-90 12 52)">Power</text>
        </svg>
      </section>
    </div>
  );
};
