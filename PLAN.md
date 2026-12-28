# BeyondBaseline: Implementation Plan

BeyondBaseline is a local practice site for machine learning engineering. Users build algorithms from scratch, find bugs in broken ML repos, and improve models under competing limits.

The first version runs entirely on the user's own machine. After the first install it needs no account, server, Docker or internet connection.

## What the first version includes

| Section | What works |
|---|---|
| **Dashboard** | Progress, streak, skill chart, weak areas, next problem |
| **Problems** | Search, filters, bookmarks, notes, random problem, revision queue |
| **Workspace** | Multi-file editor, run and submit, output, data preview, diff, hints, editorial |
| **Gym** | 14 build-from-scratch problems |
| **Flight Simulator** | 10 broken multi-file repos, 3 with a constraint that changes partway through |
| **System Design** | 3 scenarios graded by capacity calculations |
| **Arena** | 3 rotating weekly contests with a Pareto chart and personal bests |
| **Labs** | ML playground, transformer inspector, RAG, agent failures, experiments and ablations |
| **Interview and Reference** | Timed rounds, 60-second triage drills, flashcards, formulas, cheat sheets |

That is 30 graded challenges at launch. The problem format is designed so more topics can be added without changing the engine.

## Architecture

| Part | Choice | Reason |
|---|---|---|
| Frontend | Vite, React, Tailwind | Builds to a static site with no server |
| Editor | Monaco | Multi-file Python editing |
| Python | Pyodide in a Web Worker | Runs in the browser, with no Python install and no direct access to the user's files |
| Libraries | NumPy, pandas, scikit-learn, DuckDB | All available in Pyodide |
| Storage | IndexedDB, with JSON export and import | No database to set up |
| Offline use | Pyodide and its packages served from the site and cached | Works without internet after setup |

Pyodide does not include PyTorch, so launch problems use NumPy and scikit-learn. A local PyTorch runner can be added later.

## Problem format

```text
problems/<slug>/
  problem.yaml    # track, topic, difficulty, limits, seed
  statement.md
  hints.md
  editorial.md
  workspace/      # files the user sees and edits
  grader/         # hidden tests and data
  solutions/      # reference solution and one different valid solution
  mutants/        # Flight Simulator only: one version per bug, with only that bug left in
```

## Grading

1. The user's code runs in worker A. The worker is terminated if it exceeds the time limit.
2. Only the outputs go to worker B, which holds the expected answers. The user's code never runs alongside the grader.
3. Gym problems are checked with numerical comparisons, gradient checks and edge cases.
4. Flight Simulator problems have two separate scores:
   - **Diagnosis:** the user writes a test that passes on the reference solution and fails on the buggy versions. The score is the share of mutants caught.
   - **Patch:** the fixed code must pass the hidden tests.
5. Arena entries are scored on several objectives at once, such as F1, speed and model size.

Speed is measured relative to a reference solution run in the same session, because absolute times vary between machines.

Hidden tests are kept out of the interface, but anyone with the source can read them. Local scores are for personal practice and should not feed a public leaderboard.

### Problem checks

An automated check runs on every problem in GitHub Actions. A problem is rejected if:

- the unmodified starter code passes
- any mutant passes
- the reference solution or the alternative valid solution fails
- repeated runs with the same seed give different results

## Launch problems

**Flight Simulator**

1. Target leakage (the 99% accuracy trap)
2. Duplicate users across train and test splits
3. Scaler fitted before the split
4. Time-based leakage
5. Silent broadcasting
6. Wrong metric on imbalanced data
7. Missing embedding normalization in retrieval
8. Chunking that drops metadata
9. Cache that grows without limit
10. Agent loop that never stops after a tool failure

**Gym**

1. Stable softmax and cross-entropy
2. Linear regression with gradient descent
3. Logistic regression
4. K-means
5. PCA
6. Decision tree split
7. Backpropagation with gradient checks
8. Adam optimizer
9. Layer normalization
10. Self-attention with masking
11. KV-cache equivalence
12. BPE tokenizer
13. Top-k and top-p sampling
14. BM25 and hybrid search

**System Design:** recommendations, fraud detection, RAG service

**Arena:** compact high-F1 classifier, low-latency retrieval, small image classifier

## Build order

| Stage | Work | Done when |
|---|---|---|
| 1 | Engine, workspace, one Gym and one Flight Simulator problem | Both can be solved and graded in the browser, and an infinite loop is stopped cleanly |
| 2 | Dashboard, problem browser, saved progress | Progress survives a reload and can be exported and imported |
| 3 | Problem checks, then the remaining Gym and Flight Simulator problems | All 24 problems pass the automated checks |
| 4 | Arena and System Design | All 6 challenges can be scored and personal bests are saved |
| 5 | Five labs | Each lab responds to its controls and works offline |
| 6 | Interview, reference, offline mode, polish | The whole site works with the network turned off |

Stages 1 to 3 already make a usable practice site.

## Limits of the first version

- The RAG lab uses lightweight embeddings, and the agent lab uses a scripted agent instead of a real LLM.
- The transformer inspector uses a tiny model. It shows how the mechanics work, not realistic language ability.
- Accounts, multiplayer, cloud sync, SHAP/LIME tools and a full offline documentation browser are not included.

## Main risks

| Risk | Response |
|---|---|
| Writing good problems takes longer than building the engine | Settle the format in stage 1 and automate checks before writing the rest |
| Graders reject valid alternative fixes | Test behavior, not code structure, and require a second valid solution |
| The first Python load is slow | Load packages only when a problem needs them, then cache them |
| Large datasets exhaust browser memory | Keep datasets small, at about 20,000 rows or fewer |
