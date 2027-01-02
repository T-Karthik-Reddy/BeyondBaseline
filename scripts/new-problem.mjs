#!/usr/bin/env node
/**
 * Scaffold a new problem directory matching CONTRIBUTING.md.
 * Usage: npm run new:problem -- <track> <slug> "<Title>"
 * Example: npm run new:problem -- gym gym-example-loss "Example Loss"
 */
import fs from 'node:fs';
import path from 'node:path';

const [, , track, slug, title] = process.argv;
const VALID_TRACKS = new Set(['gym', 'simulator', 'arena', 'design', 'compare', 'paper']);

if (!track || !slug || !title || !VALID_TRACKS.has(track) || !/^[a-z0-9-]+$/.test(slug)) {
  console.error('Usage: npm run new:problem -- <gym|simulator|arena|design|compare|paper> <slug> "<Title>"');
  process.exit(1);
}

const dir = path.resolve('problems', slug);
if (fs.existsSync(dir)) {
  console.error(`Problem directory already exists: ${dir}`);
  process.exit(1);
}

const write = (rel, content) => {
  const full = path.join(dir, rel);
  fs.mkdirSync(path.dirname(full), { recursive: true });
  fs.writeFileSync(full, content, 'utf8');
};

write(
  'meta.yaml',
  `slug: ${slug}
title: ${title}
track: ${track}
domain: ML Foundations
difficulty: medium
ai_policy: closed-book
hardware: cpu
packages:
  - numpy
seed: 42
time_limit_ms: 10000
estimated_minutes: 25
tags:
  - foundations
entry_file: solution.py
summary: One-sentence summary of what the learner implements and why it matters.
`
);

write(
  'statement.md',
  `# ${title}

Describe the problem goal, exact function signature, input shapes, output contract, and numerical edge cases.

## Constraints
- Deterministic seed: \`42\`
- Avoid raw \`$\` LaTeX delimiters; use Unicode math (e.g. \`θ\`, \`∇\`, \`√\`, \`×\`) and backticks.
`
);

write(
  'hints.md',
  `## Hint 1
Start by verifying the input shapes and checking the simplest edge case.

## Hint 2
Vectorize the inner loop with NumPy to stay well within the time budget.
`
);

write(
  'editorial.md',
  `# ${title} — Editorial

> Note: Replace this template with at least 300 words explaining the intuition, mathematical derivation, failure modes, and a complete worked reference walkthrough. \`scripts/check_editorials.py\` enforces >= 300 words on every problem.

## Intuition
Explain why the naive approach fails and what invariant the correct solution preserves.

## Derivation & Complexity
Walk through the key equations in plain Unicode and backticks, then state time and space complexity.

## Common Pitfalls
1. Numerical instability (e.g. log(0), division by zero, float overflow).
2. Shape broadcasting bugs between 1D and 2D arrays.
3. Silent mutation of caller inputs.
`
);

write(
  'workspace/solution.py',
  `import numpy as np


def solve(x: np.ndarray) -> np.ndarray:
    # TODO: replace starter baseline with your implementation
    return np.zeros_like(x, dtype=float)
`
);

write(
  'solutions/reference/solution.py',
  `import numpy as np


def solve(x: np.ndarray) -> np.ndarray:
    return np.asarray(x, dtype=float)
`
);

write(
  'grader/extract.py',
  `import json
import numpy as np
import solution


def run_extract(seed: int = 42):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(8,))
    out = np.asarray(solution.solve(x.copy()), dtype=float)
    return {"out": out.tolist()}


if __name__ == "__main__":
    print(json.dumps(run_extract()))
`
);

write(
  'grader/grade.py',
  `import numpy as np


def grade(payload: dict, seed: int = 42, ref_elapsed_ms: float | None = None) -> dict:
    rng = np.random.default_rng(seed)
    expected = rng.normal(size=(8,))
    got = np.asarray(payload.get("out", []), dtype=float)
    ok = got.shape == expected.shape and bool(np.allclose(got, expected, atol=1e-6))
    return {
        "passed": ok,
        "score": 100 if ok else 0,
        "summary": "Passed" if ok else "Output did not match reference",
        "checks": [
            {"id": "match", "name": "Matches reference output", "passed": ok, "message": f"shape={got.shape}"},
        ],
        "metrics": {"exact_match": ok},
    }
`
);

console.log(`Created scaffold at problems/${slug}`);
console.log('Next: fill in statement, editorial (>=300w), starter, reference, grader, then run:');
console.log('  npm run bundle:problems && npm run check:problems && python3 scripts/check_editorials.py');
