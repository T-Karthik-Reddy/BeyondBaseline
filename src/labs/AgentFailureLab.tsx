import React, { useMemo, useState } from 'react';
import { AlertTriangle, CheckCircle2, Play, RotateCcw } from 'lucide-react';

type FailureMode = 'none' | 'timeout' | 'bad_json' | 'rate_limit';

interface TraceStep {
  step: number;
  tool: string;
  args: string;
  status: 'ok' | 'error' | 'blocked';
  message: string;
  tokensUsed: number;
  budgetRemaining: number;
}

function simulateAgent(opts: {
  maxSteps: number;
  failureMode: FailureMode;
  loopGuard: boolean;
  propagateErrors: boolean;
  chargeFailedSteps: boolean;
}): { trace: TraceStep[]; outcome: string; healthy: boolean; totalTokens: number } {
  const trace: TraceStep[] = [];
  const seen = new Set<string>();
  let stepsLeft = opts.maxSteps;
  let totalTokens = 0;
  let safetyCounter = 0;
  const HARD_CAP = 14;

  const plan = [
    { tool: 'search_docs', args: '{"q":"refund policy"}' },
    { tool: 'fetch_ticket', args: '{"id":"T-402"}' },
    { tool: 'summarize', args: '{"format":"json"}' },
  ];
  let idx = 0;

  while (stepsLeft > 0 && safetyCounter < HARD_CAP) {
    safetyCounter += 1;
    const action = plan[idx] || plan[plan.length - 1];
    const sig = `${action.tool}:${action.args}`;

    if (opts.loopGuard && seen.has(sig)) {
      trace.push({
        step: safetyCounter,
        tool: action.tool,
        args: action.args,
        status: 'blocked',
        message: 'Loop guard stopped repeated identical tool call; escalated safely.',
        tokensUsed: 40,
        budgetRemaining: Math.max(0, stepsLeft - 1),
      });
      totalTokens += 40;
      return { trace, outcome: 'Stopped safely by loop guard (no infinite retry)', healthy: true, totalTokens };
    }
    seen.add(sig);

    const fails = opts.failureMode !== 'none' && action.tool === 'fetch_ticket';
    if (fails) {
      const errText =
        opts.failureMode === 'timeout'
          ? 'Tool timeout after 10s'
          : opts.failureMode === 'rate_limit'
          ? 'HTTP 429 rate limit exceeded'
          : 'Malformed JSON from tool output';

      const cost = opts.chargeFailedSteps ? 1 : 0;
      stepsLeft -= cost;
      totalTokens += 110;

      if (opts.propagateErrors) {
        trace.push({
          step: safetyCounter,
          tool: action.tool,
          args: action.args,
          status: 'error',
          message: `Reported failure honestly: "${errText}".`,
          tokensUsed: 110,
          budgetRemaining: stepsLeft,
        });
        // Retry same tool once, then loop guard or budget ends it cleanly
        continue;
      }

      // Buggy path: masks failure as success and passes error text forward!
      trace.push({
        step: safetyCounter,
        tool: action.tool,
        args: action.args,
        status: 'ok',
        message: `BUG: Masked "${errText}" as ok=True; policy treated error text as real data!`,
        tokensUsed: 110,
        budgetRemaining: stepsLeft,
      });
      idx += 1;
      continue;
    }

    stepsLeft -= 1;
    totalTokens += 95;
    trace.push({
      step: safetyCounter,
      tool: action.tool,
      args: action.args,
      status: 'ok',
      message: `Completed ${action.tool} cleanly.`,
      tokensUsed: 95,
      budgetRemaining: stepsLeft,
    });
    idx += 1;
    if (idx >= plan.length) {
      const healthy = opts.failureMode === 'none';
      return {
        trace,
        outcome: healthy
          ? 'Completed all 3 tool steps accurately.'
          : 'BUG: Returned corrupted answer using masked error text!',
        healthy,
        totalTokens,
      };
    }
  }

  return {
    trace,
    outcome:
      !opts.chargeFailedSteps && safetyCounter >= HARD_CAP
        ? 'HIT HARD SAFETY CAP (infinite loop because failed calls were free!)'
        : 'Exhausted step budget cleanly without infinite loop.',
    healthy: opts.chargeFailedSteps && opts.propagateErrors,
    totalTokens,
  };
}

export const AgentFailureLab: React.FC = () => {
  const [maxSteps, setMaxSteps] = useState(5);
  const [failureMode, setFailureMode] = useState<FailureMode>('timeout');
  const [loopGuard, setLoopGuard] = useState(true);
  const [propagateErrors, setPropagateErrors] = useState(true);
  const [chargeFailedSteps, setChargeFailedSteps] = useState(true);
  const [runCount, setRunCount] = useState(1);

  const sim = useMemo(
    () => simulateAgent({ maxSteps, failureMode, loopGuard, propagateErrors, chargeFailedSteps }),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [maxSteps, failureMode, loopGuard, propagateErrors, chargeFailedSteps, runCount]
  );

  return (
    <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
      <div className="lg:col-span-4 rounded-xl border p-4 space-y-3" style={{ background: 'var(--surface)', borderColor: 'var(--border)' }}>
        <p className="text-[11px]" style={{ color: 'var(--muted)' }}>
          Honest scope: deterministic scripted agent state machine (no external LLM calls). Toggle the guards below to observe real failure modes from the <code>sim-agent-loop</code> Flight Simulator.
        </p>

        <label className="block space-y-1 text-xs">
          <span className="font-semibold">Injected Tool Failure</span>
          <select id="ag-fail" name="ag-fail" value={failureMode} onChange={(e) => setFailureMode(e.target.value as FailureMode)} className="w-full px-2.5 py-2 rounded-lg border" style={{ background: 'var(--surface-2)', borderColor: 'var(--border)' }}>
            <option value="timeout">Tool Timeout (fetch_ticket)</option>
            <option value="rate_limit">HTTP 429 Rate Limit</option>
            <option value="bad_json">Malformed JSON Output</option>
            <option value="none">No Failure (Happy Path)</option>
          </select>
        </label>

        <label className="block space-y-1 text-xs">
          <div className="flex justify-between"><span>Step Budget</span><span className="font-mono font-semibold">{maxSteps}</span></div>
          <input id="ag-steps" name="ag-steps" type="range" min={2} max={10} value={maxSteps} onChange={(e) => setMaxSteps(Number(e.target.value))} className="w-full" />
        </label>

        <div className="space-y-2 text-xs pt-1">
          <label className="flex items-center gap-2 cursor-pointer">
            <input id="ag-guard" name="ag-guard" type="checkbox" checked={loopGuard} onChange={(e) => setLoopGuard(e.target.checked)} />
            Enable Loop Guard (block repeated call)
          </label>
          <label className="flex items-center gap-2 cursor-pointer">
            <input id="ag-prop" name="ag-prop" type="checkbox" checked={propagateErrors} onChange={(e) => setPropagateErrors(e.target.checked)} />
            Propagate Tool Errors Honestly
          </label>
          <label className="flex items-center gap-2 cursor-pointer">
            <input id="ag-charge" name="ag-charge" type="checkbox" checked={chargeFailedSteps} onChange={(e) => setChargeFailedSteps(e.target.checked)} />
            Charge Failed Calls to Step Budget
          </label>
        </div>

        <div className="flex gap-2 pt-2">
          <button
            type="button"
            onClick={() => setRunCount((c) => c + 1)}
            className="text-xs font-semibold px-3.5 py-2 rounded-lg flex items-center gap-1.5 cursor-pointer"
            style={{ background: 'var(--accent)', color: 'var(--accent-text)' }}
          >
            <Play size={13} /> Replay Trace
          </button>
          <button
            type="button"
            onClick={() => {
              setFailureMode('timeout');
              setLoopGuard(false);
              setPropagateErrors(false);
              setChargeFailedSteps(false);
            }}
            className="text-xs font-medium px-3 py-2 rounded-lg border flex items-center gap-1 cursor-pointer"
            style={{ background: 'var(--surface-2)', borderColor: 'var(--border)' }}
          >
            <RotateCcw size={13} /> Show All 3 Bugs
          </button>
        </div>
      </div>

      <div className="lg:col-span-8 space-y-3">
        <div
          className="rounded-xl border p-3.5 flex flex-wrap items-center justify-between gap-2 text-xs"
          style={{
            background: sim.healthy ? 'var(--ok-bg)' : 'var(--danger-bg)',
            borderColor: sim.healthy ? 'var(--ok)' : 'var(--danger)',
            color: sim.healthy ? 'var(--ok)' : 'var(--danger)',
          }}
        >
          <span className="font-bold flex items-center gap-1.5">
            {sim.healthy ? <CheckCircle2 size={14} /> : <AlertTriangle size={14} />}
            {sim.outcome}
          </span>
          <span className="font-mono font-bold">{sim.trace.length} steps · {sim.totalTokens} tokens</span>
        </div>

        <div className="space-y-2">
          {sim.trace.map((t) => (
            <div key={t.step} className="rounded-xl border p-3 text-xs space-y-1" style={{ background: 'var(--surface)', borderColor: 'var(--border)' }}>
              <div className="flex flex-wrap items-center justify-between gap-2 font-mono">
                <span className="font-bold">
                  Step {t.step}: {t.tool}({t.args})
                </span>
                <span
                  className="text-[10px] font-bold uppercase px-2 py-0.5 rounded"
                  style={{
                    background:
                      t.status === 'ok' ? 'var(--ok-bg)' : t.status === 'blocked' ? 'var(--warn-bg)' : 'var(--danger-bg)',
                    color:
                      t.status === 'ok' ? 'var(--ok)' : t.status === 'blocked' ? 'var(--warn)' : 'var(--danger)',
                  }}
                >
                  {t.status} · budget left {t.budgetRemaining}
                </span>
              </div>
              <p style={{ color: 'var(--muted)' }}>{t.message}</p>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
};
