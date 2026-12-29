import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import YAML from 'yaml';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const rootDir = path.resolve(__dirname, '..');
const problemsDir = path.join(rootDir, 'problems');
const outDir = path.join(rootDir, 'src', 'generated');
const outFile = path.join(outDir, 'problems.json');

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
    if (!meta.slug || !meta.title || !meta.track) {
      throw new Error(`Invalid problem.yaml in ${slug}: missing slug, title, or track`);
    }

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

  fs.writeFileSync(outFile, JSON.stringify(problems, null, 2), 'utf8');
  console.log(`Bundled ${problems.length} problems -> ${path.relative(rootDir, outFile)}`);
}

main();
