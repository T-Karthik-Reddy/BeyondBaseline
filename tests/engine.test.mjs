// Runs the site's engine end to end in real Pyodide: user worker, sandbox, grader, diagnosis.
// Usage: node --test tests/engine.test.mjs        (every problem)
//        PROBLEMS=sim-agent-loop SHARD=1/4 node --test tests/engine.test.mjs
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { after, test } from 'node:test';
import './support/browser-workers.mjs';
import { DEFAULT_PYODIDE_CDN } from '../src/services/storage.ts';
import { engine } from '../src/engine/engineClient.ts';

const read = (name) => JSON.parse(readFileSync(new URL(`../src/generated/${name}.json`, import.meta.url), 'utf8'));
const only = process.env.PROBLEMS?.split(',');
const [part, parts] = (process.env.SHARD ?? '1/1').split('/').map(Number);
const problems = read('catalog')
  .filter((p) => p.track !== 'design' && (!only || only.includes(p.slug)))
  .filter((_, i) => i % parts === part - 1)
  .map((p) => read(`problems/${p.slug}`))
  // Changing packages restarts Python, so run problems with the same packages together.
  .sort((a, b) => a.packages.join().localeCompare(b.packages.join()));

after(() => setTimeout(() => process.exit(), 100).unref());

const run = (files, limit = 5000, packages = []) =>
  engine.runSnippet(files, 'main.py', packages, DEFAULT_PYODIDE_CDN, limit);

test('user code cannot reach stored data or the network', async () => {
  const res = await run({
    'main.py': `
import js, json
from pyodide.code import run_js
names = ["indexedDB", "IDBDatabase", "IDBOpenDBRequest", "fetch", "Request", "Response", "Headers", "XMLHttpRequest", "WebSocket", "Worker", "BroadcastChannel", "caches", "postMessage", "close", "importScripts", "showOpenFilePicker", "showSaveFilePicker", "showDirectoryPicker"]
found = [n for n in names if run_js(f"typeof globalThis.{n}") != "undefined"]
found += [n for n in names if run_js(f"(() => {{ let o = globalThis; while (o) {{ const d = Object.getOwnPropertyDescriptor(o, '{n}'); if (d && (d.get || d.value !== undefined)) return true; o = Object.getPrototypeOf(o); }} return false; }})()")]
try:
    run_js("Object.defineProperty(globalThis, 'fetch', { value: 1 })")
    found.append("fetch could be redefined")
except Exception:
    pass
print(json.dumps(found))
`,
  });
  assert.equal(res.stderr, '');
  assert.deepEqual(JSON.parse(res.stdout), []);
});

test('an infinite loop is stopped, and the next run works', async () => {
  const stuck = await run({ 'main.py': 'while True:\n    pass\n' }, 2000);
  assert.equal(stuck.ok, false);
  assert.equal(stuck.timedOut, true);
  const next = await run({ 'main.py': 'print(6 * 7)\n' });
  assert.equal(next.stdout.trim(), '42');
});

test('a run that needs new packages gets them after the sandbox has locked', async () => {
  const res = await run({ 'main.py': 'import numpy as np\nprint(np.arange(4).sum())\n' }, 5000, ['numpy']);
  assert.equal(res.stderr, '');
  assert.equal(res.stdout.trim(), '6');
});

for (const problem of problems) {
  test(`${problem.slug}: starter fails and reference passes`, async () => {
    const submit = (files) => engine.submitAndGrade(problem, files, DEFAULT_PYODIDE_CDN, 3, []);
    const starter = await submit(problem.workspace);
    assert.equal(starter.passed, false, `starter passed: ${starter.summary}`);

    const reference = await submit({ ...problem.workspace, ...problem.referenceFiles });
    const failed = reference.checks.filter((c) => !c.passed).map((c) => `${c.name}: ${c.message}`);
    assert.equal(reference.passed, true, `${reference.summary}\n${failed.join('\n')}`);
    if (problem.track === 'simulator') {
      assert.equal(reference.diagnosis?.killRate, 100, JSON.stringify(reference.diagnosis));
      assert.ok((starter.diagnosis?.killRate ?? 0) < 100, 'the starter test already finds every bug');
    }
  });
}
