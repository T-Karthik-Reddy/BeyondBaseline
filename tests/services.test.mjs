import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';
import { afterEach, test } from 'node:test';
import { generateNotebook, parseAndVerifyReceipt } from '../src/services/computeExport.ts';
import { pushProgressToGitHub } from '../src/services/githubSync.ts';
import { DEFAULT_SETTINGS, computeStreak, mergeExportBundles } from '../src/services/storage.ts';
import { assertSyncTarget, cleanRuntimeUrl, parseBundleJson } from '../src/services/validate.ts';

const T1 = '2026-12-01T10:00:00.000Z';
const T2 = '2026-12-02T10:00:00.000Z';
const progress = (slug, extra) => ({
  slug, status: 'attempted', bestScore: 10, attempts: 1, bookmarked: false, notes: '', ...extra,
});
const bundle = (progressMap, extra) => ({
  schemaVersion: 1, exportedAt: T1, progress: progressMap, workspaces: {}, submissions: [], ...extra,
});
const realFetch = globalThis.fetch;
afterEach(() => {
  globalThis.fetch = realFetch;
});

test('imports drop hostile and malformed data', () => {
  const clean = parseBundleJson(`{
    "progress": {
      "__proto__": {"status": "solved"},
      "../evil": {"status": "solved"},
      "gym-pca": {"status": "hacked", "bestScore": 9e9, "notes": 5, "extra": "x", "solvedAt": "nope"}
    },
    "workspaces": {"gym-pca": {"solution.py": "x = 1", "../../secret.py": "no", "/etc/passwd": "no"}},
    "submissions": [null, {"id": "1", "problemSlug": "gym-pca", "timestamp": "bad"}],
    "settings": {"github": {"token": "stolen"}}
  }`);
  assert.deepEqual(Object.keys(clean.progress), ['gym-pca']);
  assert.equal(clean.progress['gym-pca'].status, 'unstarted');
  assert.equal(clean.progress['gym-pca'].bestScore, 100);
  assert.equal(clean.progress['gym-pca'].solvedAt, undefined);
  assert.equal('extra' in clean.progress['gym-pca'], false);
  assert.deepEqual(clean.workspaces['gym-pca'], { 'solution.py': 'x = 1' });
  assert.deepEqual(clean.submissions, []);
  assert.equal('settings' in clean, false);
  assert.equal({}.status, undefined);
  assert.throws(() => parseBundleJson('[]'), /not a BeyondBaseline backup/);
  assert.throws(() => parseBundleJson('{'), /not valid JSON/);
});

test('the Python runtime can only come from this site or pinned jsDelivr v0.27.5', () => {
  const page = 'http://localhost:5173/app/';
  assert.equal(cleanRuntimeUrl('./pyodide', 'F', page), 'http://localhost:5173/app/pyodide/');
  assert.equal(
    cleanRuntimeUrl('https://cdn.jsdelivr.net/pyodide/v0.27.5/full/', 'F', page),
    'https://cdn.jsdelivr.net/pyodide/v0.27.5/full/'
  );
  for (const bad of [
    'https://cdn.example/py/',
    'https://cdn.jsdelivr.net/pyodide/v0.26.0/full/',
    'http://evil.example/',
    'javascript:alert(1)',
    'data:text/javascript,1',
    'https://a:b@cdn.jsdelivr.net/pyodide/v0.27.5/full/',
    '',
  ]) {
    assert.equal(cleanRuntimeUrl(bad, 'F', page), 'F', bad);
  }
});

test('sync settings that could change the request path are refused', () => {
  const good = { ...DEFAULT_SETTINGS.github, token: 't', owner: 'someone' };
  assert.doesNotThrow(() => assertSyncTarget(good));
  for (const patch of [{ owner: 'a/b' }, { repo: '..' }, { branch: 'a..b' }, { filePath: '../x.json' }, { token: ' ' }]) {
    assert.throws(() => assertSyncTarget({ ...good, ...patch }), undefined, JSON.stringify(patch));
  }
});

test('merging two devices keeps the best of both', () => {
  const a = bundle({
    x: progress('x', { status: 'solved', bestScore: 90, solvedAt: T2, lastAttemptAt: T2 }),
    onlyA: progress('onlyA'),
  }, { workspaces: { x: { 'f.py': 'a' } } });
  const b = bundle({
    x: progress('x', { bestScore: 40, attempts: 5, notes: 'mine', solvedAt: T1, lastAttemptAt: T1 }),
    onlyB: progress('onlyB'),
  }, { workspaces: { x: { 'f.py': 'b' } }, schemaVersion: 2, experiments: [{ id: 'e' }] });
  for (const merged of [mergeExportBundles(a, b), mergeExportBundles(b, a)]) {
    assert.deepEqual(Object.keys(merged.progress).sort(), ['onlyA', 'onlyB', 'x']);
    const { status, bestScore, attempts, notes, solvedAt } = merged.progress.x;
    assert.deepEqual({ status, bestScore, attempts, notes, solvedAt }, { status: 'solved', bestScore: 90, attempts: 5, notes: 'mine', solvedAt: T1 });
    assert.equal(merged.workspaces.x['f.py'], 'a');
    assert.deepEqual(merged.experiments, [{ id: 'e' }]);
    assert.equal(merged.schemaVersion, 2);
  }
});

test('posted solutions are cleaned, merged from both devices, and stay deleted', () => {
  const post = (id, extra) => ({ id, title: `Post ${id}`, body: 'text', files: { 'solution.py': 'x = 1' }, score: 100, postedAt: T1, ...extra });
  const clean = parseBundleJson(JSON.stringify(bundle({
    'gym-pca': progress('gym-pca', {
      solutions: [post('good', { files: { 'solution.py': 'x', '../evil.py': 'no' }, extra: 1 }), post('../bad'), post('untitled', { title: ' ' }), post('undated', { postedAt: 'x' }), null],
      deletedSolutions: ['gone', 5, '__proto__'],
    }),
  }))).progress['gym-pca'];
  assert.deepEqual(clean.solutions, [post('good', { files: { 'solution.py': 'x' } })]);
  assert.deepEqual(clean.deletedSolutions, ['gone']);

  const a = bundle({ x: progress('x', { solutions: [post('a'), post('shared')], deletedSolutions: ['old'], lastAttemptAt: T2 }) });
  const b = bundle({ x: progress('x', { solutions: [post('b', { postedAt: T2 }), post('old'), post('shared')], lastAttemptAt: T1 }) });
  for (const merged of [mergeExportBundles(a, b), mergeExportBundles(b, a)]) {
    assert.equal(merged.progress.x.solutions[0].id, 'b');
    assert.deepEqual(merged.progress.x.solutions.map((s) => s.id).sort(), ['a', 'b', 'shared']);
    assert.deepEqual(merged.progress.x.deletedSolutions, ['old']);
  }
});

test('streaks survive a day that is not over yet and stop at a gap', () => {
  const at = (day) => ({ timestamp: new Date(2026, 11, day, 9).toISOString() });
  const now = new Date(2026, 11, 20, 23);
  assert.equal(computeStreak([], now), 0);
  assert.equal(computeStreak([at(19), at(18), at(16)], now), 2);
  assert.equal(computeStreak([at(20), at(20), at(19)], now), 2);
  assert.equal(computeStreak([at(18)], now), 0);
});

test('combining submissions and drill passedDates extends streaks and stops at a gap', () => {
  const at = (day) => ({ timestamp: new Date(2026, 11, day, 14).toISOString() });
  const now = new Date(2026, 11, 20, 22);
  const submissions = [at(20), at(18), at(16)];
  assert.equal(computeStreak(submissions, now), 1);

  const drillPassedDates = [at(19), at(17)];
  assert.equal(computeStreak([...submissions, ...drillPassedDates], now), 5);

  // A missing day (15) still stops the combined streak.
  const withOlderEntry = [...submissions, ...drillPassedDates, at(14)];
  assert.equal(computeStreak(withOlderEntry, now), 5);
});

test('pushing merges with GitHub first, retries a conflict, and never uploads the token', async () => {
  const cfg = { ...DEFAULT_SETTINGS.github, token: 'SECRET', owner: 'someone' };
  const remote = bundle({ other: progress('other', { status: 'solved' }) });
  const uploads = [];
  globalThis.fetch = async (url, init = {}) => {
    assert.ok(String(url).startsWith('https://api.github.com/repos/someone/'));
    if (init.method === 'PUT') {
      uploads.push(JSON.parse(init.body));
      return uploads.length === 1 ? new Response('{}', { status: 409 }) : Response.json({});
    }
    return Response.json({ sha: 'a'.repeat(40), encoding: 'base64', content: Buffer.from(JSON.stringify(remote)).toString('base64') });
  };
  await pushProgressToGitHub(cfg, bundle({ mine: progress('mine', { notes: 'naïve ✓' }) }));
  assert.equal(uploads.length, 2);
  const saved = Buffer.from(uploads[1].content, 'base64').toString('utf8');
  assert.deepEqual(Object.keys(JSON.parse(saved).progress).sort(), ['mine', 'other']);
  assert.equal(JSON.parse(saved).progress.mine.notes, 'naïve ✓');
  assert.equal(uploads[1].sha, 'a'.repeat(40));
  assert.equal(saved.includes('SECRET'), false);
});

test('v2 updatedAt respects unbookmark and note-clear without resurrection', () => {
  const older = bundle({
    x: progress('x', { bookmarked: true, notes: 'keep me?', updatedAt: T1, lastAttemptAt: T1 }),
  });
  const newer = bundle({
    x: progress('x', { bookmarked: false, notes: '', updatedAt: T2, lastAttemptAt: T1 }),
  });
  for (const merged of [mergeExportBundles(older, newer), mergeExportBundles(newer, older)]) {
    assert.equal(merged.progress.x.bookmarked, false);
    assert.equal(merged.progress.x.notes, '');
  }
});

test('assisted marking, hint counts, and per-attempt seed survive validation', () => {
  const raw = JSON.stringify({
    schemaVersion: 2,
    exportedAt: T1,
    progress: {
      'gym-pca': {
        status: 'attempted',
        bestScore: 50,
        attempts: 2,
        bookmarked: false,
        notes: '',
        assisted: true,
        hintsRevealed: 2,
      },
    },
    workspaces: {},
    submissions: [
      {
        id: 'sub-1',
        problemSlug: 'gym-pca',
        timestamp: T1,
        status: 'passed',
        score: 90,
        summary: 'ok',
        source: 'pyodide',
        assisted: true,
        reproducibility: {
          seed: 123456,
          artifactHash: 'abc',
          runtimeLabel: 'Pyodide',
          packages: ['numpy'],
        },
      },
    ],
  });
  const cleaned = parseBundleJson(raw);
  assert.equal(cleaned.progress['gym-pca'].assisted, true);
  assert.equal(cleaned.progress['gym-pca'].hintsRevealed, 2);
  assert.equal(cleaned.submissions[0].assisted, true);
  assert.equal(cleaned.submissions[0].reproducibility?.seed, 123456);
});

test('cleanBundle strips prototype keys from passthrough extras', () => {
  const raw = JSON.stringify({
    schemaVersion: 2,
    exportedAt: T1,
    progress: {},
    workspaces: {},
    submissions: [],
    drillProgress: { ok: 1, __proto__: { polluted: true }, constructor: 'bad' },
  });
  const cleaned = parseBundleJson(raw);
  assert.equal(Object.prototype.hasOwnProperty.call(cleaned.drillProgress, '__proto__'), false);
  assert.equal(Object.prototype.hasOwnProperty.call(cleaned.drillProgress, 'constructor'), false);
  assert.equal(cleaned.drillProgress.ok, 1);
});

test('an exported notebook grades itself and its receipt can be imported', async () => {
  const problem = JSON.parse(readFileSync(new URL('../src/generated/problems/sim-agent-loop.json', import.meta.url), 'utf8'));
  const notebook = JSON.parse(generateNotebook(problem, { ...problem.workspace, ...problem.referenceFiles }));
  const dir = mkdtempSync(join(tmpdir(), 'bb-notebook-'));
  try {
    const cells = notebook.cells.filter((c) => c.cell_type === 'code').map((c) => c.source.join(''));
    for (const cell of cells.filter((c) => c.startsWith('%%writefile'))) {
      const end = cell.indexOf('\n');
      const target = join(dir, cell.slice('%%writefile '.length, end));
      mkdirSync(dirname(target), { recursive: true });
      writeFileSync(target, cell.slice(end + 1));
    }
    writeFileSync(join(dir, 'grade_cell.py'), cells.at(-1));
    const python = process.platform === 'win32' ? 'python' : 'python3';
    const out = execFileSync(python, ['grade_cell.py'], { cwd: dir, encoding: 'utf8' });
    const receipt = out.trim().split('\n').at(-1);

    const parsed = await parseAndVerifyReceipt(receipt, 'sim-agent-loop');
    assert.equal(parsed.result.passed, true);
    assert.equal(parsed.result.source, 'colab-kaggle');
    await assert.rejects(parseAndVerifyReceipt(receipt.replace('100', '101'), 'sim-agent-loop'), /changed or cut off/);
    await assert.rejects(parseAndVerifyReceipt(receipt, 'gym-pca'), /different problem/);
    await assert.rejects(parseAndVerifyReceipt(receipt.slice(0, -5), 'sim-agent-loop'), /complete receipt/);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});
