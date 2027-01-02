import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import YAML from 'yaml';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const rootDir = path.resolve(__dirname, '..');
const problemsDir = path.join(rootDir, 'problems');
const outDir = path.join(rootDir, 'src', 'generated');
const catalogFile = path.join(outDir, 'catalog.json');
const detailDir = path.join(outDir, 'problems');

const SUMMARY_KEYS = ['slug', 'title', 'track', 'domain', 'difficulty', 'ai_policy', 'estimated_minutes', 'tags', 'summary'];
const TRACKS = new Set(['gym', 'simulator', 'design', 'arena', 'compare', 'paper']);
const DIFFICULTIES = new Set(['easy', 'medium', 'hard', 'expert']);
const AI_POLICIES = new Set(['closed-book', 'hybrid', 'ai-allowed']);
/** Packages reach pyodide.loadPackage, which also accepts URLs, so only known names are allowed. */
const PACKAGES = new Set(['numpy', 'pandas', 'scikit-learn', 'scipy', 'duckdb']);

function validateMeta(meta, slug) {
  const problems = [];
  const need = (ok, text) => ok || problems.push(text);
  need(meta.slug === slug && /^[a-z0-9][a-z0-9-]*$/.test(slug), 'slug must match its folder and use a-z, 0-9 and -');
  for (const key of SUMMARY_KEYS) need(meta[key] !== undefined && meta[key] !== '', `missing ${key}`);
  need(TRACKS.has(meta.track), `unknown track ${meta.track}`);
  need(DIFFICULTIES.has(meta.difficulty), `unknown difficulty ${meta.difficulty}`);
  need(AI_POLICIES.has(meta.ai_policy), `unknown ai_policy ${meta.ai_policy}`);
  need(Array.isArray(meta.tags), 'tags must be a list');
  for (const p of meta.packages || []) need(PACKAGES.has(p), `package ${p} is not allowed`);
  if (meta.track !== 'design') {
    need(Number.isInteger(meta.seed), 'seed must be a whole number');
    need(meta.time_limit_ms > 0 && meta.time_limit_ms <= 60000, 'time_limit_ms must be 1 to 60000');
  }
  if (meta.track === 'arena') need(meta.pareto_config, 'arena problems need pareto_config');
  if (problems.length > 0) throw new Error(`Invalid problem.yaml in ${slug}: ${problems.join('; ')}`);
}

function readDirFiles(dirPath) {
  if (!fs.existsSync(dirPath)) return {};
  const result = {};
  for (const entry of fs.readdirSync(dirPath, { withFileTypes: true }).sort((a, b) => a.name.localeCompare(b.name))) {
    const full = path.join(dirPath, entry.name);
    if (entry.isDirectory()) {
      if (entry.name === '__pycache__' || entry.name.startsWith('.')) continue;
      const sub = readDirFiles(full);
      for (const [k, v] of Object.entries(sub)) {
        result[`${entry.name}/${k}`] = v;
      }
    } else if (entry.isFile() && !entry.name.startsWith('.') && !entry.name.endsWith('.pyc')) {
      result[entry.name] = fs.readFileSync(full, 'utf8');
    }
  }
  return result;
}

function readOptional(filePath) {
  return fs.existsSync(filePath) ? fs.readFileSync(filePath, 'utf8') : '';
}

function main() {
  fs.mkdirSync(outDir, { recursive: true });
  const slugs = fs
    .readdirSync(problemsDir, { withFileTypes: true })
    .filter((d) => d.isDirectory() && !d.name.startsWith('.'))
    .map((d) => d.name)
    .sort();

  const problems = [];

  for (const slug of slugs) {
    const pDir = path.join(problemsDir, slug);
    const metaPath = path.join(pDir, 'problem.yaml');
    if (!fs.existsSync(metaPath)) continue;

    const meta = YAML.parse(fs.readFileSync(metaPath, 'utf8'));
    validateMeta(meta, slug);

    const statement = readOptional(path.join(pDir, 'statement.md'));
    const hints = readOptional(path.join(pDir, 'hints.md'));
    const editorial = readOptional(path.join(pDir, 'editorial.md'));
    const workspace = readDirFiles(path.join(pDir, 'workspace'));
    const graderFiles = readDirFiles(path.join(pDir, 'grader'));
    const solutionsDir = path.join(pDir, 'solutions');

    // Support either single-file solution (reference.py) or multi-file directory (reference/)
    let referenceFiles = {};
    if (fs.existsSync(path.join(solutionsDir, 'reference.py'))) {
      referenceFiles[meta.entry_file || 'solution.py'] = fs.readFileSync(
        path.join(solutionsDir, 'reference.py'),
        'utf8'
      );
    } else if (fs.existsSync(path.join(solutionsDir, 'reference'))) {
      referenceFiles = { ...workspace, ...readDirFiles(path.join(solutionsDir, 'reference')) };
    }

    const mutants = {};
    const mutantsDir = path.join(pDir, 'mutants');
    if (fs.existsSync(mutantsDir)) {
      for (const mEntry of fs.readdirSync(mutantsDir, { withFileTypes: true })) {
        if (mEntry.isDirectory()) {
          mutants[mEntry.name] = readDirFiles(path.join(mutantsDir, mEntry.name));
        }
      }
    }

    let designSpec = null;
    if (meta.track === 'design' && graderFiles['spec.json']) {
      designSpec = JSON.parse(graderFiles['spec.json']);
    }

    problems.push({
      ...meta,
      ...(meta.pareto_config !== undefined ? { pareto_config: meta.pareto_config } : {}),
      ...(meta.dataset_preview !== undefined ? { dataset_preview: meta.dataset_preview } : {}),
      ...(meta.visualizer !== undefined ? { visualizer: meta.visualizer } : {}),
      statement,
      hints,
      editorial,
      workspace,
      extractCode: graderFiles['extract.py'] || null,
      gradeCode: graderFiles['grade.py'] || null,
      referenceFiles,
      mutants,
      designSpec,
    });
  }

  // One small list for every page, plus one file per problem that loads when it is opened.
  fs.rmSync(outDir, { recursive: true, force: true });
  fs.mkdirSync(detailDir, { recursive: true });
  const catalog = problems.map((p) => Object.fromEntries(SUMMARY_KEYS.map((k) => [k, p[k]])));
  fs.writeFileSync(catalogFile, JSON.stringify(catalog), 'utf8');
  for (const p of problems) {
    fs.writeFileSync(path.join(detailDir, `${p.slug}.json`), JSON.stringify(p), 'utf8');
  }
  console.log(`Bundled ${problems.length} problems -> ${path.relative(rootDir, outDir)}`);
}

main();
