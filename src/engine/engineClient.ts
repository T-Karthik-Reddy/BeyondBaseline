import type {
  CheckResult,
  DataPreviewResult,
  DiagnosisResult,
  DrillItem,
  GradeResult,
  Problem,
} from '../types';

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

export interface RunSnippetResult {
  ok: boolean;
  stdout: string;
  stderr: string;
  elapsedMs: number;
  heapMb?: number;
  timedOut?: boolean;
  previewRows?: Record<string, unknown>[];
  columns?: string[];
}

interface PendingCall {
  resolve: (value: Record<string, unknown>) => void;
  reject: (err: Error) => void;
  timer: ReturnType<typeof setTimeout>;
  onStatus?: EngineStatusListener;
}

function formatTableStdout(columns: string[], rows: Record<string, unknown>[]): string {
  if (columns.length === 0) return '(0 columns returned)';
  const shown = rows.slice(0, 20);
  const widths = columns.map((c) => {
    let w = c.length;
    for (const r of shown) {
      w = Math.max(w, String(r[c] ?? 'NULL').length);
    }
    return Math.min(w, 32);
  });
  const pad = (s: string, w: number) => (s.length > w ? `${s.slice(0, w - 1)}…` : s.padEnd(w));
  const header = columns.map((c, i) => pad(c, widths[i])).join(' | ');
  const sep = widths.map((w) => '-'.repeat(w)).join('-+-');
  const body = shown.map((r) =>
    columns.map((c, i) => pad(String(r[c] ?? 'NULL'), widths[i])).join(' | ')
  );
  const suffix = rows.length > 20 ? `\n... (${rows.length - 20} more rows)` : '';
  return `${header}\n${sep}\n${body.join('\n')}${suffix}`;
}

function inferGraderPackages(gradeCode: string, problemPackages: string[]): string[] {
  const detectors: Record<string, RegExp> = {
    numpy: /\b(?:import|from)\s+numpy\b/,
    pandas: /\b(?:import|from)\s+pandas\b/,
    'scikit-learn': /\b(?:import|from)\s+sklearn\b/,
    scipy: /\b(?:import|from)\s+scipy\b/,
    duckdb: /\b(?:import|from)\s+duckdb\b/,
  };
  return problemPackages.filter((pkg) => {
    const re = detectors[pkg];
    return re ? re.test(gradeCode) : true;
  });
}

function pickAttemptSeed(baseSeed: number): number {
  const normalizedBase = Number.isFinite(baseSeed) ? Math.abs(Math.floor(baseSeed)) & 0x7fffffff : 42;
  let candidate: number;
  if (typeof crypto !== 'undefined' && typeof crypto.getRandomValues === 'function') {
    const buf = new Uint32Array(1);
    crypto.getRandomValues(buf);
    candidate = (buf[0] & 0x7fffffff) || 1;
  } else {
    candidate = Math.floor(Math.random() * 0x7fffffff) || 1;
  }
  if (candidate === normalizedBase) {
    candidate = ((candidate + 1) & 0x7fffffff) || 1;
  }
  return candidate;
}

class DualWorkerEngine {
  private workerA: Worker | null = null;
  private workerB: Worker | null = null;
  private pendingA = new Map<string, PendingCall>();
  private pendingB = new Map<string, PendingCall>();
  private refTimingCache = new Map<string, number>();
  private seq = 0;
  private runGen = 0;
  private queue: Promise<unknown> = Promise.resolve();
  private runtimeA = { indexUrl: '', packages: new Set<string>() };
  private runtimeB = { indexUrl: '', packages: new Set<string>() };

  private serialized<T>(fn: () => Promise<T>): Promise<T> {
    const run = this.queue.then(fn, fn);
    this.queue = run.then(() => undefined, () => undefined);
    return run;
  }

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
      this.workerB.onerror = (ev) => {
        if (this.workerB) {
          this.workerB.terminate();
          this.workerB = null;
        }
        for (const [, call] of this.pendingB) {
          clearTimeout(call.timer);
          call.reject(new Error(`Worker B crashed: ${ev.message || 'unknown error'}`));
        }
        this.pendingB.clear();
      };
    }
    return this.workerB;
  }

  public isWarm(): boolean {
    return this.workerA !== null;
  }

  public cancelRun(): void {
    this.runGen += 1;
    this.abortWorkerA('Execution stopped by user (Worker A terminated).');
    this.abortWorkerB('Grading stopped by user (Worker B terminated).');
  }

  private abortWorkerB(reason: string): void {
    this.runtimeB = { indexUrl: '', packages: new Set() };
    if (this.workerB) {
      this.workerB.terminate();
      this.workerB = null;
    }
    for (const [, call] of this.pendingB) {
      clearTimeout(call.timer);
      call.reject(new Error(reason));
    }
    this.pendingB.clear();
  }

  private abortWorkerA(reason: string): void {
    this.runtimeA = { indexUrl: '', packages: new Set() };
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

  /**
   * Loads Python and the packages a run needs. Worker A locks itself once user code has run,
   * so a run that needs anything new gets a fresh worker instead.
   */
  private async prepareA(
    indexUrl: string,
    packages: string[],
    onStatus?: EngineStatusListener
  ): Promise<void> {
    const covered =
      this.runtimeA.indexUrl === indexUrl && packages.every((p) => this.runtimeA.packages.has(p));
    if (this.workerA && !covered) {
      this.abortWorkerA('Restarting Python with the packages this problem needs.');
    }
    if (this.workerA) return;
    await this.callA({ type: 'warmup', indexUrl, packages }, 180000, onStatus);
    this.runtimeA = { indexUrl, packages: new Set(packages) };
  }

  private callB(payload: Record<string, unknown>, timeoutMs = 45000): Promise<Record<string, unknown>> {
    const indexUrl = String(payload.indexUrl || '');
    const pkgs = Array.isArray(payload.packages) ? (payload.packages as string[]) : [];
    const covered = this.runtimeB.indexUrl === indexUrl && pkgs.every((p) => this.runtimeB.packages.has(p));
    if (this.workerB && !covered) {
      this.abortWorkerB('Restarting grader with the packages this problem needs.');
    }
    const id = `b_${++this.seq}`;
    const worker = this.getWorkerB();
    this.runtimeB = { indexUrl, packages: new Set(pkgs) };
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => {
        // Only terminate the worker instance that actually timed out, never a replacement.
        if (this.workerB === worker) {
          worker.terminate();
          this.workerB = null;
          this.runtimeB = { indexUrl: '', packages: new Set() };
        }
        this.pendingB.delete(id);
        reject(new Error('Isolated grader (Worker B) timed out.'));
      }, timeoutMs);
      this.pendingB.set(id, { resolve, reject, timer });
      worker.postMessage({ ...payload, id });
    });
  }

  public runCode(
    problem: Problem,
    files: Record<string, string>,
    entryFile: string,
    indexUrl: string,
    timeoutMultiplier: number,
    onStatus?: EngineStatusListener
  ): Promise<RunSnippetResult> {
    const myGen = this.runGen;
    return this.serialized(async () => {
    const execLimit = Math.max(2000, Math.round(problem.time_limit_ms * timeoutMultiplier));
    try {
      await this.prepareA(indexUrl, problem.packages, onStatus);
      const res = await this.callA(
        {
          type: 'run',
          indexUrl,
          packages: problem.packages,
          files,
          entryFile,
        },
        execLimit,
        onStatus
      );
      onStatus?.('ready', 'Finished');
      return {
        ok: Boolean(res.ok),
        stdout: String(res.stdout || ''),
        stderr: String(res.stderr || ''),
        elapsedMs: Number(res.elapsedMs || 0),
        heapMb: typeof res.heapMb === 'number' ? res.heapMb : undefined,
      };
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      if (myGen !== this.runGen) {
        return { ok: false, stdout: '', stderr: 'Stopped by user.', elapsedMs: 0, timedOut: false };
      }
      const timedOut =
        message.toLowerCase().includes('time limit') || message.toLowerCase().includes('terminated');
      onStatus?.('error', message);
      return { ok: false, stdout: '', stderr: message, elapsedMs: 0, timedOut };
    }
    });
  }

  public async runSnippet(
    files: Record<string, string>,
    entryFile: string,
    packages: string[],
    indexUrl: string,
    timeoutMs: number,
    onStatus?: EngineStatusListener
  ): Promise<RunSnippetResult> {
    const execLimit = Math.max(2000, timeoutMs);
    try {
      await this.prepareA(indexUrl, packages, onStatus);
      const res = await this.callA(
        {
          type: 'run',
          indexUrl,
          packages,
          files,
          entryFile,
        },
        execLimit,
        onStatus
      );
      onStatus?.('ready', 'Finished');
      return {
        ok: Boolean(res.ok),
        stdout: String(res.stdout || ''),
        stderr: String(res.stderr || ''),
        elapsedMs: Number(res.elapsedMs || 0),
        heapMb: typeof res.heapMb === 'number' ? res.heapMb : undefined,
      };
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      const timedOut =
        message.toLowerCase().includes('time limit') || message.toLowerCase().includes('terminated');
      onStatus?.('error', message);
      return { ok: false, stdout: '', stderr: message, elapsedMs: 0, timedOut };
    }
  }

  public async previewData(
    problem: Problem,
    files: Record<string, string>,
    indexUrl: string,
    onStatus?: EngineStatusListener
  ): Promise<DataPreviewResult> {
    try {
      await this.prepareA(indexUrl, problem.packages, onStatus);
      const res = await this.callA(
        {
          type: 'preview_data',
          indexUrl,
          packages: problem.packages,
          files,
          sampleCode: problem.dataset_preview?.sample_code,
          seed: problem.seed,
          columns: problem.dataset_preview?.columns,
        },
        Math.max(10000, problem.time_limit_ms),
        onStatus
      );
      onStatus?.('ready', 'Preview ready');
      const preview = res.preview as DataPreviewResult | undefined;
      if (!preview) {
        return {
          ok: false,
          columns: [],
          dtypes: {},
          rows: [],
          shape: [0, 0],
          missingPct: {},
          error: 'No preview data returned from worker.',
        };
      }
      return {
        ...preview,
        rows: (preview.rows || []).slice(0, 15),
      };
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      onStatus?.('error', message);
      return {
        ok: false,
        columns: [],
        dtypes: {},
        rows: [],
        shape: [0, 0],
        missingPct: {},
        error: message,
      };
    }
  }

  public async runDrill(
    drill: DrillItem,
    code: string,
    indexUrl: string,
    timeoutMultiplier: number,
    onStatus?: EngineStatusListener
  ): Promise<RunSnippetResult> {
    const execLimit = Math.max(2000, Math.round(drill.time_limit_ms * timeoutMultiplier));
    try {
      await this.prepareA(indexUrl, drill.packages, onStatus);
      if (drill.kind === 'python-ml') {
        const res = await this.callA(
          {
            type: 'run',
            indexUrl,
            packages: drill.packages,
            files: { 'solution.py': code },
            entryFile: 'solution.py',
          },
          execLimit,
          onStatus
        );
        onStatus?.('ready', 'Finished');
        return {
          ok: Boolean(res.ok),
          stdout: String(res.stdout || ''),
          stderr: String(res.stderr || ''),
          elapsedMs: Number(res.elapsedMs || 0),
        };
      }

      const res = await this.callA(
        {
          type: 'extract',
          indexUrl,
          packages: drill.packages,
          files: { 'query.sql': code },
          extractCode: drill.extractCode,
          seed: drill.seed,
        },
        execLimit,
        onStatus
      );
      onStatus?.('ready', res.ok ? 'Query finished' : 'Query error');
      const payload = (res.payload || {}) as Record<string, unknown>;
      const rawRows = Array.isArray(payload.rows) ? payload.rows : [];
      const rawCols = Array.isArray(payload.columns)
        ? payload.columns.map(String)
        : rawRows.length > 0 && typeof rawRows[0] === 'object' && rawRows[0] !== null
        ? Object.keys(rawRows[0] as Record<string, unknown>)
        : [];
      const previewRows: Record<string, unknown>[] = rawRows.map((row) => {
        if (Array.isArray(row)) {
          const obj: Record<string, unknown> = {};
          rawCols.forEach((c, idx) => {
            obj[c] = row[idx];
          });
          return obj;
        }
        return (row && typeof row === 'object' ? row : { value: row }) as Record<string, unknown>;
      });
      const tableText = rawCols.length > 0 ? formatTableStdout(rawCols, previewRows) : '';
      const stdoutCombined = [String(res.stdout || '').trim(), tableText].filter(Boolean).join('\n');
      return {
        ok: Boolean(res.ok),
        stdout: stdoutCombined,
        stderr: String(res.stderr || payload.error || ''),
        elapsedMs: Number(payload.elapsed_ms ?? res.elapsedMs ?? 0),
        previewRows,
        columns: rawCols,
      };
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      const timedOut =
        message.toLowerCase().includes('time limit') || message.toLowerCase().includes('terminated');
      onStatus?.('error', message);
      return { ok: false, stdout: '', stderr: message, elapsedMs: 0, timedOut };
    }
  }

  public async submitDrill(
    drill: DrillItem,
    code: string,
    indexUrl: string,
    timeoutMultiplier: number,
    onStatus?: EngineStatusListener
  ): Promise<GradeResult> {
    const execLimit = Math.max(2000, Math.round(drill.time_limit_ms * timeoutMultiplier));
    const entryName = drill.kind === 'sql-ml' ? 'query.sql' : 'solution.py';
    try {
      await this.prepareA(indexUrl, drill.packages, onStatus);

      const cacheKey = `drill:${drill.slug}`;
      let refElapsedMs = this.refTimingCache.get(cacheKey) ?? null;
      if (refElapsedMs === null && drill.referenceCode) {
        onStatus?.('running', 'Benchmarking drill reference...');
        const refRes = await this.callA(
          {
            type: 'extract',
            indexUrl,
            packages: drill.packages,
            files: { [entryName]: drill.referenceCode },
            extractCode: drill.extractCode,
            seed: drill.seed,
          },
          Math.max(execLimit, 15000),
          onStatus
        );
        const refPayload = refRes.payload as Record<string, unknown> | null;
        refElapsedMs = Number(refPayload?.elapsed_ms ?? refRes.elapsedMs ?? 1);
        this.refTimingCache.set(cacheKey, Math.max(0.5, refElapsedMs));
      }

      onStatus?.('running', 'Running drill submission in Worker A...');
      const userRes = await this.callA(
        {
          type: 'extract',
          indexUrl,
          packages: drill.packages,
          files: { [entryName]: code },
          extractCode: drill.extractCode,
          seed: drill.seed,
        },
        execLimit,
        onStatus
      );

      if (!userRes.ok || userRes.payload === null || userRes.payload === undefined) {
        onStatus?.('ready', 'Execution error');
        return {
          passed: false,
          score: 0,
          summary: 'Runtime error while running drill',
          checks: [
            {
              id: 'runtime',
              name: 'Drill executes cleanly',
              passed: false,
              message: String(userRes.stderr || 'Unknown execution error').slice(0, 260),
            },
          ],
          metrics: {},
          stdout: String(userRes.stdout || ''),
          stderr: String(userRes.stderr || ''),
          elapsedMs: Number(userRes.elapsedMs || 0),
          source: 'pyodide',
        };
      }

      const userPayload = { ...(userRes.payload as Record<string, unknown>) };
      // Overwrite elapsed_ms with unforgeable JS-side timing around runPythonAsync.
      const userMs = Number(userRes.elapsedMs ?? 0);
      userPayload.elapsed_ms = userMs;

      onStatus?.('grading', 'Checking drill outputs in Worker B...');
      const gradeWrap = await this.callB({
        indexUrl,
        packages: drill.packages,
        gradeCode: drill.gradeCode,
        payloadJson: JSON.stringify(userPayload),
        seed: drill.seed,
        refElapsedMs,
      });
      const gradeRes = gradeWrap.result as {
        passed: boolean;
        score: number;
        summary: string;
        checks: CheckResult[];
        metrics: Record<string, number | string | boolean>;
      };

      onStatus?.('ready', gradeRes.passed ? 'All checks passed' : 'Checks finished');
      return {
        ...gradeRes,
        stdout: String(userRes.stdout || ''),
        stderr: String(userRes.stderr || ''),
        elapsedMs: Math.round(userMs * 100) / 100,
        refElapsedMs: refElapsedMs ? Math.round(refElapsedMs * 100) / 100 : undefined,
        relativeSpeed: refElapsedMs
          ? Math.round((userMs / Math.max(0.5, refElapsedMs)) * 100) / 100
          : undefined,
        source: 'pyodide',
      };
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      const timedOut =
        message.toLowerCase().includes('time limit') || message.toLowerCase().includes('terminated');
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

  public submitAndGrade(
    problem: Problem,
    files: Record<string, string>,
    indexUrl: string,
    timeoutMultiplier: number,
    diagnosisChecked: string[],
    onStatus?: EngineStatusListener
  ): Promise<GradeResult> {
    const myGen = this.runGen;
    return this.serialized(async () => {
    if (!problem.extractCode || !problem.gradeCode) {
      throw new Error('This problem does not use the Python grading engine.');
    }
    const execLimit = Math.max(2000, Math.round(problem.time_limit_ms * timeoutMultiplier));
    // Replication tracks (paper/compare) assert exact published statistical verdicts on a fixed experiment.
    // Algorithm/benchmark/incident tracks (gym/arena/simulator) use a fresh random seed per attempt.
    const attemptSeed =
      problem.track === 'paper' || problem.track === 'compare'
        ? problem.seed
        : pickAttemptSeed(problem.seed);

    try {
      // Warm up Worker A runtime first so Pyodide download time doesn't trigger the user-code timeout!
      await this.prepareA(indexUrl, problem.packages, onStatus);

      // 1. Run reference timing once per session for relative speed benchmarking.
      // Cached by problem.slug to keep repeat submits fast; first run uses attemptSeed for consistency.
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
            seed: attemptSeed,
          },
          Math.max(execLimit, 15000),
          onStatus
        );
        // Always use JavaScript wall-clock timing (outside Python) so user code cannot spoof time.perf_counter().
        refElapsedMs = Number(refRes.elapsedMs ?? 1);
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
          seed: attemptSeed,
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
          attemptSeed,
        };
      }

      const userPayload = { ...(userRes.payload as Record<string, unknown>) };
      // Overwrite elapsed_ms with unforgeable JS-side timing around runPythonAsync.
      const userMs = Number(userRes.elapsedMs ?? 0);
      userPayload.elapsed_ms = userMs;

      // 3. Send ONLY serialized outputs to Worker B (isolated grader!)
      onStatus?.('grading', 'Checking outputs in isolated Worker B grader...');
      const graderPackages = inferGraderPackages(problem.gradeCode, problem.packages);
      const gradeWrap = await this.callB({
        indexUrl,
        packages: graderPackages,
        gradeCode: problem.gradeCode,
        payloadJson: JSON.stringify(userPayload),
        seed: attemptSeed,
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

        const items = problem.diagnosis_items || [];
        const expectedIds = new Set(items.filter((d) => !d.distractor).map((d) => d.id));
        const distractorIds = new Set(items.filter((d) => d.distractor).map((d) => d.id));
        const trueHits = diagnosisChecked.filter((id) => expectedIds.has(id)).length;
        const falseHits = diagnosisChecked.filter((id) => distractorIds.has(id)).length;
        const checklistScore = expectedIds.size > 0 ? Math.max(0, trueHits - falseHits) : undefined;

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
        heapMb: typeof userRes.heapMb === 'number' ? userRes.heapMb : undefined,
        diagnosis,
        source: 'pyodide',
        attemptSeed,
      };
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      if (myGen !== this.runGen) {
        onStatus?.('idle', 'Stopped by user.');
        return {
          passed: false,
          score: 0,
          summary: 'Stopped by user',
          checks: [],
          metrics: {},
          cancelled: true,
          source: 'pyodide',
        };
      }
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
        attemptSeed,
      };
    }
    });
  }
}

export const engine = new DualWorkerEngine();
