import fs from 'node:fs';
import path from 'node:path';

const distAssets = path.resolve('dist/assets');
if (!fs.existsSync(distAssets)) {
  console.error('dist/assets not found. Run npm run build first.');
  process.exit(1);
}

const files = fs.readdirSync(distAssets).filter((f) => f.endsWith('.js'));
const findChunk = (prefix) => files.find((f) => f.startsWith(prefix));

const budgets = [
  { name: 'App entry (index-*.js)', prefix: 'index-', maxKb: 600 },
  { name: 'Workspace/Monaco chunk (WorkspaceView-*.js)', prefix: 'WorkspaceView-', maxKb: 3250 },
];

let failed = false;
console.log('Bundle size budget check (raw KB):');
for (const b of budgets) {
  const file = findChunk(b.prefix);
  if (!file) {
    console.warn(`  [SKIP] ${b.name}: chunk not found`);
    continue;
  }
  const kb = fs.statSync(path.join(distAssets, file)).size / 1024;
  const ok = kb <= b.maxKb;
  if (!ok) failed = true;
  console.log(`  [${ok ? 'OK' : 'FAIL'}] ${file}: ${kb.toFixed(1)} KB / ${b.maxKb} KB`);
}

if (failed) {
  console.error('\nBundle budget exceeded. Investigate before merging.');
  process.exit(1);
}
