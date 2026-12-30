import type { GradeResult, Problem } from '../types';
import { cleanGradeResult, isRecord, isSafePath } from './validate.ts';

export function downloadTextFile(filename: string, text: string, mime = 'application/json'): void {
  const url = URL.createObjectURL(new Blob([text], { type: mime }));
  const link = document.createElement('a');
  link.href = url;
  link.download = filename;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 10_000);
}

function base64Json(value: unknown): string {
  const bytes = new TextEncoder().encode(JSON.stringify(value));
  let binary = '';
  for (const b of bytes) binary += String.fromCharCode(b);
  return btoa(binary);
}

const lines = (text: string): string[] => text.split('\n').map((l, i, all) => (i < all.length - 1 ? `${l}\n` : l));
const code = (text: string) => ({
  cell_type: 'code',
  execution_count: null,
  metadata: {},
  outputs: [],
  source: lines(text),
});
const markdown = (text: string) => ({ cell_type: 'markdown', metadata: {}, source: lines(text) });

const GRADE_CELL = `import base64, hashlib, inspect, json, os, platform, subprocess, sys, tempfile, pathlib

BB = json.loads(base64.b64decode("__CONFIG__"))

def _extract(files):
    """Run the solution in its own process and return only its outputs."""
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        for rel, text in {**files, "_bb_extract.py": BB["extract"]}.items():
            target = root / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(text, encoding="utf-8")
        (root / "_bb_main.py").write_text(
            "import json, _bb_extract\\n"
            f"print('BB_PAYLOAD' + json.dumps(_bb_extract.run_extract(seed={BB['seed']})))\\n"
        )
        proc = subprocess.run([sys.executable, "_bb_main.py"], cwd=tmp, capture_output=True, text=True, timeout=600)
        if proc.returncode != 0:
            raise RuntimeError(proc.stderr[-3000:])
        line = [l for l in proc.stdout.splitlines() if l.startswith("BB_PAYLOAD")][-1]
        return json.loads(line[len("BB_PAYLOAD"):])

mine = {name: pathlib.Path(BB["dir"], name).read_text(encoding="utf-8") for name in BB["names"]}
ref_ms = _extract(BB["reference"]).get("elapsed_ms") if BB["reference"] else None
payload = _extract(mine)

ns = {}
exec(compile(BB["grade"], "grade.py", "exec"), ns)
kwargs = {"seed": BB["seed"]}
if "ref_elapsed_ms" in inspect.signature(ns["grade"]).parameters:
    kwargs["ref_elapsed_ms"] = ref_ms
result = ns["grade"](payload, **kwargs)
result["elapsedMs"] = payload.get("elapsed_ms")

def _plain(value):
    return value.item() if hasattr(value, "item") else str(value)

gpu = subprocess.run("nvidia-smi --query-gpu=name --format=csv,noheader", shell=True, capture_output=True, text=True).stdout.strip()
body = json.dumps({
    "slug": BB["slug"],
    "runtime": "kaggle" if os.path.exists("/kaggle") else "colab" if "COLAB_RELEASE_TAG" in os.environ else "jupyter",
    "deviceInfo": gpu or platform.processor() or "CPU",
    "result": result,
}, default=_plain)
receipt = json.dumps({"kind": "beyondbaseline-receipt", "version": 1, "body": body, "sha256": hashlib.sha256(body.encode()).hexdigest()})
pathlib.Path("beyondbaseline-receipt.json").write_text(receipt)
print(result["summary"])
for check in result["checks"]:
    print(("PASS " if check["passed"] else "FAIL ") + check["name"] + " - " + check["message"])
print("\\nCopy the line below into BeyondBaseline:\\n")
print(receipt)`;

export function generateNotebook(problem: Problem, files: Record<string, string>): string {
  if (!problem.extractCode || !problem.gradeCode) throw new Error('This problem has no notebook version.');
  const names = Object.keys(files).filter(isSafePath).sort();
  const dir = 'workspace';
  const folders = [...new Set(names.map((n) => (n.includes('/') ? `${dir}/${n.slice(0, n.lastIndexOf('/'))}` : dir)))];
  const config = base64Json({
    slug: problem.slug,
    seed: problem.seed,
    dir,
    names,
    extract: problem.extractCode,
    grade: problem.gradeCode,
    reference: problem.referenceFiles,
  });
  const cells = [
    markdown(
      `# ${problem.title}\n\n${problem.summary}\n\nEdit the files below, then choose **Run all**. ` +
        'The last cell grades your work and prints a receipt to paste back into BeyondBaseline.' +
        (problem.track === 'simulator' ? ' Diagnosis tests are graded only on the site.' : '')
    ),
    code(
      `${problem.packages.length > 0 ? `%pip install -q ${problem.packages.join(' ')}\n` : ''}import os\nfor folder in ${JSON.stringify(folders)}:\n    os.makedirs(folder, exist_ok=True)`
    ),
    ...names.map((name) => code(`%%writefile ${dir}/${name}\n${files[name]}`)),
    code(GRADE_CELL.replace('__CONFIG__', config)),
  ];
  return JSON.stringify(
    {
      cells,
      metadata: {
        kernelspec: { display_name: 'Python 3', language: 'python', name: 'python3' },
        language_info: { name: 'python' },
        ...(problem.hardware === 'gpu-optional' ? { accelerator: 'GPU' } : {}),
      },
      nbformat: 4,
      nbformat_minor: 4,
    },
    null,
    1
  );
}

export function generateKaggleMetadata(problem: Problem, username: string): string {
  const user = username.toLowerCase().replace(/[^a-z0-9-]/g, '') || 'your-kaggle-username';
  return JSON.stringify(
    {
      id: `${user}/${problem.slug}`,
      title: problem.slug,
      code_file: `${problem.slug}.ipynb`,
      language: 'python',
      kernel_type: 'notebook',
      is_private: true,
      enable_gpu: problem.hardware === 'gpu-optional',
      enable_internet: false,
      dataset_sources: [],
      competition_sources: [],
      kernel_sources: [],
    },
    null,
    2
  );
}

export interface ComputeReceipt {
  runtime: string;
  deviceInfo: string;
  result: GradeResult;
}

/**
 * The checksum catches a receipt that was cut off or altered while copying. It is not a
 * signature: anyone can write their own receipt, so never use these scores for a ranking.
 */
export async function parseAndVerifyReceipt(raw: string, slug: string): Promise<ComputeReceipt> {
  if (raw.length > 1_000_000) throw new Error('This receipt is too large.');
  let outer: unknown;
  try {
    outer = JSON.parse(raw.trim());
  } catch {
    throw new Error('This is not a complete receipt. Copy the whole last line of the notebook output.');
  }
  if (
    !isRecord(outer) ||
    outer.kind !== 'beyondbaseline-receipt' ||
    typeof outer.body !== 'string' ||
    typeof outer.sha256 !== 'string'
  ) {
    throw new Error('This is not a BeyondBaseline receipt.');
  }
  const digest = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(outer.body));
  const hex = [...new Uint8Array(digest)].map((b) => b.toString(16).padStart(2, '0')).join('');
  if (hex !== outer.sha256) throw new Error('The receipt was changed or cut off. Copy it again.');
  // Python writes NaN and Infinity, which JSON.parse refuses; the checks still say what failed.
  const body: unknown = JSON.parse(outer.body.replace(/(?<=[:[,]\s*)(-?Infinity|NaN)(?=\s*[,}\]])/g, 'null'));
  if (!isRecord(body) || body.slug !== slug) {
    throw new Error(`This receipt is for a different problem (${isRecord(body) ? String(body.slug).slice(0, 80) : 'unknown'}).`);
  }
  return {
    runtime: String(body.runtime ?? 'unknown').slice(0, 30),
    deviceInfo: String(body.deviceInfo ?? 'unknown').slice(0, 120),
    result: cleanGradeResult(body.result),
  };
}
