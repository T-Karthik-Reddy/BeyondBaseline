import type { CheckResult, DiagnosisResult, GradeResult, Problem } from '../types';

export type EnginePhase =
  | 'idle'
  | 'loading-runtime'
  | 'loading-packages'
  | 'running'
  | 'grading'
  | 'ready'
  | 'error';

export interface EngineStatusListener {
  (phase: EnginePhase, detail: string): void;
}

interface PendingCall {
  resolve: (value: Record<string, unknown>) => void;
  reject: (err: Error) => void;
  timer: ReturnType<typeof setTimeout>;
  onStatus?: EngineStatusListener;
}

class DualWorkerEngine {
  private workerA: Worker | null = null;
  private workerB: Worker | null = null;
  private pendingA = new Map<string, PendingCall>();
  private pendingB = new Map<string, PendingCall>();
  private refTimingCache = new Map<string, number>();
  private seq = 0;

  private getWorkerA(): Worker {
    if (!this.workerA) {
      this.workerA = new Worker(new URL('./runnerWorker.ts', import.meta.url), {
        type: 'module',
      });
      this.workerA.onmessage = (e: MessageEvent<Record<string, unknown>>) => {
        const msg = e.data;
        const id = String(msg.id);
        const call = this.pendingA.get(id);
        if (!call) return;
        if (msg.kind === 'status') {
          call.onStatus?.(msg.phase as EnginePhase, String(msg.detail || ''));
          return;
        }
        clearTimeout(call.timer);
        this.pendingA.delete(id);
        if (msg.kind === 'error') {
          call.reject(new Error(String(msg.message || 'Worker A execution error')));
        } else {
          call.resolve(msg);
        }
      };
      this.workerA.onerror = (ev) => {
        this.abortWorkerA(`Worker A crashed: ${ev.message || 'unknown error'}`);
      };
    }
    return this.workerA;
  }

  private getWorkerB(): Worker {
    if (!this.workerB) {
      this.workerB = new Worker(new URL('./graderWorker.ts', import.meta.url), {
        type: 'module',
      });
      this.workerB.onmessage = (e: MessageEvent<Record<string, unknown>>) => {
        const msg = e.data;
        const id = String(msg.id);
        const call = this.pendingB.get(id);
        if (!call) return;
        clearTimeout(call.timer);
        this.pendingB.delete(id);
        if (msg.kind === 'error') {
          call.reject(new Error(String(msg.message || 'Worker B grading error')));
        } else {
          call.resolve(msg);
        }
      };
    }
    return this.workerB;
  }

  public isWarm(): boolean {
    return this.workerA !== null;
  }

  public cancelRun(): void {
    this.abortWorkerA('Execution stopped by user (Worker A terminated).');
  }

  private abortWorkerA(reason: string): void {
    if (this.workerA) {
      this.workerA.terminate();
      this.workerA = null;
    }
    for (const [, call] of this.pendingA) {
      clearTimeout(call.timer);
      call.reject(new Error(reason));
    }
    this.pendingA.clear();
  }

  private callA(
    payload: Record<string, unknown>,
    timeoutMs: number,
    onStatus?: EngineStatusListener
  ): Promise<Record<string, unknown>> {
    const id = `a_${++this.seq}`;
    const worker = this.getWorkerA();
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => {
        this.abortWorkerA(
          `Time limit exceeded (${(timeoutMs / 1000).toFixed(1)}s). Worker A was forcibly terminated to stop the loop.`
        );
      }, timeoutMs);
      this.pendingA.set(id, { resolve, reject, timer, onStatus });
      worker.postMessage({ ...payload, id });
    });
  }

  private callB(payload: Record<string, unknown>, timeoutMs = 45000): Promise<Record<string, unknown>> {
    const id = `b_${++this.seq}`;
    const worker = this.getWorkerB();
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => {
        if (this.workerB) {
          this.workerB.terminate();
          this.workerB = null;
        }
        this.pendingB.delete(id);
        reject(new Error('Isolated grader (Worker B) timed out.'));
      }, timeoutMs);
      this.pendingB.set(id, { resolve, reject, timer });
      worker.postMessage({ ...payload, id });
    });
  }

  public async runCode(
    problem: Problem,
    files: Record<string, string>,
    entryFile: string,
    indexUrl: string,
    timeoutMultiplier: number,
    onStatus?: EngineStatusListener
  ): Promise<{ ok: boolean; stdout: string; stderr: string; elapsedMs: number; timedOut?: boolean }> {
    const limit = Math.max(2000, Math.round(problem.time_limit_ms * timeoutMultiplier));
    try {
      const res = await this.callA(
        {
          type: 'run',
          indexUrl,
          packages: problem.packages,
          files,
          entryFile,
        },
        // Give generous first-load time by checking timeout inside a separate phase or allowing 60s when cold
        Math.max(limit, 30000),
        onStatus
      );
      onStatus?.('ready', 'Finished');
      return {
        ok: Boolean(res.ok),
        stdout: String(res.stdout || ''),
        stderr: String(res.stderr || ''),
        elapsedMs: Number(res.elapsedMs || 0),
      };
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      const timedOut = message.toLowerCase().includes('time limit') || message.toLowerCase().includes('terminated');
      onStatus?.('error', message);
      return { ok: false, stdout: '', stderr: message, elapsedMs: 0, timedOut };
    }
  }

  public async submitAndGrade(
    problem: Problem,
    files: Record<string, string>,
    indexUrl: string,
    timeoutMultiplier: number,
    diagnosisChecked: string[],
    onStatus?: EngineStatusListener
  ): Promise<GradeResult> {
    if (!problem.extractCode || !problem.gradeCode) {
      throw new Error('This problem does not use the Python grading engine.');
    }
    const execLimit = Math.max(2000, Math.round(problem.time_limit_ms * timeoutMultiplier));

    try {
      // Warm up Worker A runtime first so Pyodide download time doesn't trigger the user-code timeout!
      await this.callA(
        { type: 'warmup', indexUrl, packages: problem.packages },
        90000,
        onStatus
      );

      // 1. Run reference timing once per session for relative speed benchmarking
      let refElapsedMs = this.refTimingCache.get(problem.slug) ?? null;
      if (refElapsedMs === null && Object.keys(problem.referenceFiles || {}).length > 0) {
        onStatus?.('running', 'Benchmarking reference solution for relative speed...');
        const refRes = await this.callA(
          {
            type: 'extract',
            indexUrl,
            packages: problem.packages,
            files: problem.referenceFiles,
            extractCode: problem.extractCode,
            seed: problem.seed,
          },
          Math.max(execLimit, 15000),
          onStatus
        );
        const refPayload = refRes.payload as Record<string, unknown> | null;
        refElapsedMs = Number(refPayload?.elapsed_ms ?? refRes.elapsedMs ?? 1);
        this.refTimingCache.set(problem.slug, Math.max(0.5, refElapsedMs));
      }

      // 2. Run user submission in Worker A (STRICTLY bounded by time limit!)
      onStatus?.('running', 'Running your solution in isolated Worker A...');
      const userRes = await this.callA(
        {
          type: 'extract',
          indexUrl,
          packages: problem.packages,
          files,
          extractCode: problem.extractCode,
          seed: problem.seed,
        },
        execLimit,
        onStatus
      );

      if (!userRes.ok || userRes.payload === null || userRes.payload === undefined) {
        onStatus?.('ready', 'Execution error');
        return {
          passed: false,
          score: 0,
          summary: 'Runtime error while running submission',
          checks: [
            {
              id: 'runtime',
              name: 'Code executes cleanly',
              passed: false,
              message: String(userRes.stderr || 'Unknown Python error').slice(0, 260),
            },
          ],
          metrics: {},
          stdout: String(userRes.stdout || ''),
          stderr: String(userRes.stderr || ''),
          elapsedMs: Number(userRes.elapsedMs || 0),
          source: 'pyodide',
        };
      }

      const userPayload = userRes.payload as Record<string, unknown>;
      const userMs = Number(userPayload.elapsed_ms ?? userRes.elapsedMs ?? 0);

      // 3. Send ONLY serialized outputs to Worker B (isolated grader!)
      onStatus?.('grading', 'Checking outputs in isolated Worker B grader...');
      const gradeWrap = await this.callB({
        indexUrl,
        packages: problem.packages,
        gradeCode: problem.gradeCode,
        payloadJson: JSON.stringify(userPayload),
        seed: problem.seed,
        refElapsedMs,
      });
      const gradeRes = gradeWrap.result as {
        passed: boolean;
        score: number;
        summary: string;
        checks: CheckResult[];
        metrics: Record<string, number | string | boolean>;
        base_passed?: boolean;
        constraint_shift_triggered?: boolean;
      };

      // 4. For Flight Simulator: run mutant-killing diagnosis tests in Worker A!
      let diagnosis: DiagnosisResult | undefined;
      if (problem.track === 'simulator' && problem.diagnosis_file && Object.keys(problem.mutants).length > 0) {
        onStatus?.('grading', 'Running diagnosis test against clean reference & mutants...');
        const userDiagContent = files[problem.diagnosis_file] || '';
        const refWithUserTest = { ...problem.referenceFiles, [problem.diagnosis_file]: userDiagContent };
        const refDiagCheck = await this.callA(
          {
            type: 'diagnosis',
            indexUrl,
            packages: problem.packages,
            files: refWithUserTest,
            slug: problem.slug,
          },
          execLimit
        );
        const refPassed = Boolean(refDiagCheck.ok);
        const mutantEntries = Object.entries(problem.mutants).sort(([a], [b]) => a.localeCompare(b));
        const mutantResults: { id: string; killed: boolean; detail: string }[] = [];
        let killedCount = 0;

        for (const [mId, mOverrides] of mutantEntries) {
          if (!refPassed) {
            mutantResults.push({
              id: mId,
              killed: false,
              detail: 'Skipped: diagnosis test failed on clean reference first',
            });
            continue;
          }
          const mFiles = { ...problem.referenceFiles, ...mOverrides, [problem.diagnosis_file]: userDiagContent };
          const mCheck = await this.callA(
            {
              type: 'diagnosis',
              indexUrl,
              packages: problem.packages,
              files: mFiles,
              slug: problem.slug,
            },
            execLimit
          );
          const killed = !Boolean(mCheck.ok);
          if (killed) killedCount += 1;
          mutantResults.push({
            id: mId,
            killed,
            detail: killed ? `Caught: ${String(mCheck.error || 'AssertionError')}` : 'Survived (test did not catch this bug)',
          });
        }

        const expectedIds = new Set((problem.diagnosis_items || []).map((d) => d.id));
        const checklistScore = expectedIds.size > 0 ? diagnosisChecked.filter((id) => expectedIds.has(id)).length : undefined;

        diagnosis = {
          refPassed,
          refError: refPassed ? undefined : String(refDiagCheck.error || 'Failed on clean reference'),
          killedCount,
          totalMutants: mutantEntries.length,
          killRate: Math.round((100 * killedCount) / mutantEntries.length),
          mutants: mutantResults,
          checklistScore,
          checklistTotal: expectedIds.size || undefined,
        };
      }

      onStatus?.('ready', gradeRes.passed ? 'All checks passed' : 'Checks finished');
      return {
        ...gradeRes,
        stdout: String(userRes.stdout || ''),
        stderr: String(userRes.stderr || ''),
        elapsedMs: Math.round(userMs * 100) / 100,
        refElapsedMs: refElapsedMs ? Math.round(refElapsedMs * 100) / 100 : undefined,
        relativeSpeed: refElapsedMs ? Math.round((userMs / Math.max(0.5, refElapsedMs)) * 100) / 100 : undefined,
        diagnosis,
        source: 'pyodide',
      };
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      const timedOut = message.toLowerCase().includes('time limit') || message.toLowerCase().includes('terminated');
      onStatus?.('error', message);
      return {
        passed: false,
        score: 0,
        summary: timedOut ? 'Time Limit Exceeded — Worker A terminated' : 'Execution error',
        checks: [
          {
            id: timedOut ? 'timeout' : 'runtime',
            name: timedOut ? 'Completed within time limit' : 'Engine execution',
            passed: false,
            message,
          },
        ],
        metrics: {},
        stderr: message,
        timedOut,
        source: 'pyodide',
      };
    }
  }
}

export const engine = new DualWorkerEngine();
