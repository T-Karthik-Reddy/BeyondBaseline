# BeyondBaseline: Implementation Plan

BeyondBaseline is a zero-cost, local-first practice site for machine learning engineering. Users build algorithms from scratch, find bugs in broken ML repos, size production systems, and improve models under competing limits.

> **Zero-Cost Goal:** Learning should not come at a cost. BeyondBaseline runs entirely on the learner's own device, stores progress in IndexedDB and optionally the learner's **own GitHub repo/Gist**, and offloads heavy CPU/GPU workloads to the learner's **own Google Colab or Kaggle** notebooks—with no mandatory account, server, Docker, database, or cloud GPU billing.

> **Current Snapshot (repository state):** The deployed GitHub Pages site is `https://t-karthik-reddy.github.io/BeyondBaseline/`. Static workbench (Vite + React + TypeScript + Tailwind v4), dual-worker Pyodide engine (Worker A and B, mutex + cancel token, 64 KB output cap, JS-side timing), BYO-GitHub Sync (bundle v2 + public-repo check), Colab/Kaggle `.ipynb` export + unverified receipt import, **76 validated problems** (**Gym 39** incl. 5 Expert, **Flight Simulator 25** with distractors, **System Design 5**, **Arena 3**, **Model Comparison 2**, **Research Papers 2**), 7 labs, Curriculum Graph and Practice area. CI workflows exist; their status is not established by this local checkout.

---

## Architecture (Zero-Cost Adaptation vs. Blueprint)

To honor the \$0 / BYO-device philosophy, the original Product Blueprint's local FastAPI + SQLite + Docker stack is adapted as follows:

| Layer | Blueprint Default | BeyondBaseline Zero-Cost Choice | Status |
|---|---|---|---|
| Hosting / Frontend | React / Next.js + Tailwind | Static Vite + React + TypeScript + Tailwind v4 (GitHub Pages \$0) | ✅ Done |
| Code Editor | Monaco Editor | Locally bundled Monaco Editor (offline-ready, multi-tab + Diff View) | ✅ Done |
| Lightweight Python | Pyodide (WebAssembly) | Dual-Worker Pyodide (`Worker A` sandbox w/ hard timeout kill + isolated `Worker B` grader) | ✅ Done |
| Heavy / GPU Compute | Local Python / PyTorch / Docker | One-click **Colab / Kaggle `.ipynb` Export**, `kernel-metadata.json`, GitHub→Colab URL & receipt import | ✅ Done |
| Persistence / Sync | Local SQLite (+ future cloud) | **IndexedDB** offline + JSON export/import + **BYO-GitHub Sync** (user's own Repo or Gist) | ✅ Done |
| Libraries | NumPy, pandas, scikit-learn, DuckDB | NumPy, pandas, scikit-learn; SQL drills use SQLite instead of DuckDB | ✅ Done |
| Offline Mode | Self-hosted + cached | Service Worker caches the site and pinned Pyodide after first use; no bundled `/pyodide/`. Cold-offline and repeat-offline behavior were reported working in prior review runs, but were not rechecked against this checkout | 🟡 Partial |

Pyodide does not include PyTorch, so browser-graded problems use NumPy and scikit-learn. Heavy or GPU/PyTorch workloads offload cleanly to Google Colab or Kaggle via generated notebooks.

---

## Blueprint Gap Analysis: Implemented vs. Remaining

### 1. Core Engine & Architecture (Blueprint §§3, 9)

| Blueprint Item | Status | Current State |
|---|---|---|
| Local-first static workbench (no mandatory account/cloud GPU) | ✅ Done | Vite + React + TypeScript + Tailwind v4 + GitHub Pages deploy workflow |
| Multi-file Monaco IDE + Diff View | ✅ Done | Locally bundled Monaco, multi-tab, modified dots, `Diff` vs. starter caption bar |
| Dual-worker sandbox isolation | ✅ Done | Worker A (user code) separated from Worker B (grader); strict RFC 8259 JSON `NaN`/`±Inf` transport |
| Hard wall-clock timeout & infinite-loop kill | ✅ Done | `worker.terminate()` on timeout or manual **Stop** button |
| Deterministic synthetic oracles & math invariant grading | ✅ Done | Fixed seeds, `allclose`, finite-difference gradient checks, shift/zero-var invariants |
| Two-stage root-cause + patch grading | ✅ Done | Mutant-killing `test_diagnosis.py` score + structured checklist + patch grading |
| Reference-relative runtime profiling | ✅ Done | Measures user vs. reference elapsed time in same session (`0.16x ref`) |
| Automated CI problem validation | ✅ Done | `scripts/check_problems.py` plus `tests/engine.test.mjs`, which solves each problem in the site's own engine; both run in parallel in `.github/workflows/check-problems.yml` |
| Peak RAM / VRAM / FLOPs / token profiler | ⬜ Remaining | Only wall-clock ms and user-reported `model_bytes` (in Arena) are measured today |
| Local Python / PyTorch runner (MPS/CUDA) | 🟡 Offloaded | Handled via Colab/Kaggle `.ipynb` export + receipt import; no local FastAPI/PyTorch bridge |
| Strict network sandboxing inside execution | 🟡 Mostly done | Storage, network and messaging APIs are removed before user code runs (`src/engine/sandbox.ts`); a dynamic `import()` can still request a URL |
| Self-hosted offline Pyodide + Service Worker (PWA) | 🟡 Partial | Service Worker caches pinned CDN Pyodide after first use; no bundled `/pyodide/`. A local runtime can be configured, but the published default is still the CDN |
| AI session telemetry (prompt logs for AI-allowed mode) | 🟡 Basic | Manual prompt log per problem in the **Audit & Telemetry** tab, exported as JSON; edits are not logged |

### 2. The Three Tracks, Formats & Launch Content (Blueprint §§2, 4, 5, 10)

Current total: **76 validated problems** (Blueprint MVP targeted **45–55** across a **170+ topic** expandable schema).

| Track / Format | Status | Built | Remaining |
|---|---|---|---|
| **Track 1: The Gym** (Closed-book from-scratch) | ✅ 39 | The original launch problems plus additional implementations; legacy list below is incomplete | More deep learning and computer vision problems from the Blueprint |
| **Track 2: Flight Simulator** (Multi-file debugging & Audit the AI) | ✅ 25 | Multi-file diagnosis, regression tests, and patch grading across 25 incidents | More cases and broader incident archetypes |
| **Track 3: Pareto Arena** (AI-allowed multi-objective) | ✅ 3 / 3 | *Compact High-F1 Classifier*, *Fast Retrieval*, *Small Image Classifier* (Pareto chart, Gold/Pass tiers), weekly featured contest, leaderboard import/export | Local Elo/tier history |
| **Constrained ML System Design** | ✅ 5 / 5 | *RAG Service*, *Recommendations*, *Fraud Detection*, *LLM Serving*, *Visual Search* (capacity math + trade-off rubrics) | — |
| **Format #2: Dataset & Feature Engineering** | 🟡 Partial | 15 bundled CSV datasets with a preview | Prediction submission flow |
| **Format #8: Model Comparison Benchmarks** | ✅ 2 | *Which Fraud Model Should Ship?* and *Is It Really Better, or Just Lucky?*, with a side-by-side results table after each submission | More comparisons, such as retrievers or embeddings |
| **Format #9: Research Paper Reproduction & Ablations** | ✅ 2 | *Reproduce a Paper: Random Features* (Rahimi and Recht, 2007) and *Which Parts Really Matter?* (ablation over ten seeds), with a results table after each submission | More papers that can be tested in a browser |

### 3. Interactive Playgrounds & Labs (Blueprint §§6, 11)

All 6 Blueprint labs are built, plus one more:

1. **ML Playground**: a small neural network trained in the browser, with a live decision boundary.
2. **Transformer Inspector**: attention, masking and KV-cache on a tiny model.
3. **RAG Playground**: chunking, metadata filters, BM25 and hybrid search on `.txt` and `.md` files. PDF import is not built.
4. **Agent Failure Lab**: a scripted agent with injected tool failures and loop guards.
5. **Research & Ablations**: multi-seed ablations with a Markdown report.
6. **Statistics & Rigor**: bootstrap confidence intervals, McNemar's paired test, p-hacking, calibration, and power and sample size.
7. **Error, XAI & Fairness**: error slices, permutation importance and a fairness audit.

### 4. Datasets, Generators & Platform Features (Blueprint §§7, 8, 11)

| Feature | Status | Notes |
|---|---|---|
| Dashboard, streak, track cards, skill chart, recent runs | ✅ Done | Persists in IndexedDB; the new design has not been checked in a real browser yet |
| Problem Browser (search, track/diff filter, bookmarks, revision due, random) | ✅ Done | Works from a small catalog; each problem loads when opened |
| Progressive hints, editorial unlock, personal notes | ✅ Done | Headings under the problem that open in place; stored per problem & synced |
| Posting your own solutions | 🟡 Partial | Saved on the device and in the learner's own GitHub sync. Sharing them with other learners needs a shared place, such as GitHub Discussions |
| Competitions page | ⬜ Placeholder | Empty page in the menu |
| Progress export/import + **BYO-GitHub Sync** (Repo / Gist) | ✅ Done | Replaces SQLite backup + future cloud sync at \$0 |
| **Colab / Kaggle `.ipynb` + metadata + receipt import** | ✅ Done | Beyond blueprint — gives learners free GPU/CPU |
| Weak-area recommendation engine | ✅ Done | Suggests an unsolved problem from your weakest domain |
| Reproducibility & Audit Panel (seed, pkg versions, artifact hashes) | ✅ Done | **Audit & Telemetry** tab in the workspace, with JSON export |
| Data previewer in Workspace | ✅ Done | Built, not yet tried in a browser |
| Bundled local dataset library (15 datasets) | ✅ Done | 15 CSV files in `public/datasets/` with a library browser |
| Standalone Configurable Dataset / Incident Generator (§§7, 11) | 🟡 Partial | Generates classification, regression and drift data; injected incidents exist only inside problems |
| SQL-for-ML drills & ML-scoped Python engineering drills (§§8, 11) | ✅ Done | 8 SQL drills (SQLite) and 8 Python drills |
| Interview Simulator & 60-second Diagnostic Triage Drills (§§8, 11) | ✅ Done | Timed interview rounds and 10 triage drills |
| Reference & Active Recall (formulas, cheat sheets, flashcards) | ✅ Done | Formulas, cheat sheets and SM-2 flashcards |
| Error Analysis Slicer (FP/FN, confusion matrices, worst slices) | ✅ Done | In the Error, XAI & Fairness lab |
| Model Explainability Toolkit (SHAP/LIME/permutation importance) | 🟡 Partial | Permutation importance only; SHAP and LIME deferred |
| Responsible AI & Robustness Lab (fairness, calibration, OOD) | 🟡 Partial | Slice fairness audit and calibration; no out-of-distribution test |
| Personal Projects & Local Notebook Workspace (§11) | 🟡 Partial | Scratchpad with saved projects; no notebook cells |
| Offline Documentation Browser (§11) | 🟡 Partial | Docs panel with short reference notes, not full library documentation |
| Embedded Concept Visualizer Widgets (§11) | 🟡 Partial | Shown in 16 problems |
| Global multiplayer contests / community packs (Phase 8) | ⬜ Optional | Intentionally deferred; local Arena + GitHub sync cover single-user \$0 core |

**Product validation:** No learner sessions have been observed or recorded. Problem counts and automated checks do not establish that the curriculum is useful or that learners complete it. The next product step is five observed sessions, then fixing the blockers they encounter before expanding content.

---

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

A new grader should also be tried against common wrong answers, such as a skipped edge case, a wrong formula or an ignored argument. Compare every output with an independently computed answer on random data. A single fixed example or a loose threshold lets wrong answers through.

---

## Initial launch problems (legacy list; current catalog is 76)

**Flight Simulator (10 problems in the initial launch snapshot)**

- [x] Target leakage — *The 99% Accuracy Trap* (`sim-target-leakage`, bundles target proxy + duplicate users + scaler-before-split)
- [x] Time-based leakage (`sim-temporal-leakage`)
- [x] Silent broadcasting (`sim-silent-broadcasting`)
- [x] Wrong metric on imbalanced data (`sim-imbalanced-metric`)
- [x] Broken Hybrid RAG Service (`sim-rag-retrieval`, bundles missing embedding norm + dropped metadata + unbounded cache + mid-session memory-cap constraint shift)
- [x] Gradient accumulation & eval mode (`sim-grad-accumulation`)
- [x] Covariate drift & streaming state cap (`sim-covariate-drift`)
- [x] Agent loop that never stops after a tool failure (`sim-agent-loop`)
- [x] Training that changes after a checkpoint restart (`sim-checkpoint-resume`)
- [x] Chat history trimming that breaks an assistant (`sim-context-window`)

**Gym (34 problems in the initial launch snapshot)**

- [x] Stable softmax and cross-entropy (`gym-stable-softmax`)
- [x] Linear regression with gradient descent (`gym-linear-regression`)
- [x] Logistic regression (`gym-logistic-regression`)
- [x] K-means (`gym-kmeans`)
- [x] PCA (`gym-pca`)
- [x] Decision tree split (`gym-decision-tree-split`)
- [x] Backpropagation with gradient checks (`gym-backprop-mlp`)
- [x] Adam optimizer (`gym-adam-optimizer`)
- [x] Layer normalization (`gym-layer-norm`)
- [x] Self-attention with masking (`gym-self-attention`)
- [x] KV-cache equivalence (`gym-kv-cache`)
- [x] BPE tokenizer (`gym-bpe-tokenizer`)
- [x] Top-k and top-p sampling (`gym-top-k-top-p`)
- [x] BM25 and hybrid search (`gym-bm25-hybrid`)
- [x] ROC AUC and average precision with ties (`gym-roc-auc`)
- [x] 2D convolution, forward and backward (`gym-conv2d`)
- [x] Box IoU and non-maximum suppression (`gym-nms`)
- [x] Rotary position embeddings (`gym-rope`)
- [x] Beam search with length penalty (`gym-beam-search`)
- [x] Gradient boosting from stumps (`gym-gradient-boosting`)
- [x] Agent Tool Retry with Exponential Backoff (`gym-agent-retry-backoff`)
- [x] Cosine Top-K Retrieval & Recall@K (`gym-cosine-retrieval`)
- [x] Calibration Metrics (Brier Score & ECE) (`gym-expected-calibration-error`)
- [x] Gaussian Naive Bayes (Log-Space) (`gym-gaussian-nb`)
- [x] Global L2 Gradient Norm Clipping (`gym-gradient-clipping`)
- [x] Vectorized Bounding-Box IoU Matrix (`gym-iou-matrix`)
- [x] Entropy, Cross-Entropy & KL Divergence (`gym-kl-divergence`)
- [x] Vectorized K-Nearest Neighbors (`gym-knn-classifier`)
- [x] Ranking Metrics (DCG@K & NDCG@K) (`gym-ndcg-ranking`)
- [x] Population Stability Index (PSI) Drift Detector (`gym-psi-drift`)
- [x] Ridge Regression (Unpenalized Bias) (`gym-ridge-regression`)
- [x] Reciprocal Rank Fusion (RRF) (`gym-rrf-fusion`)
- [x] TF-IDF Matrix with Smooth IDF (`gym-tf-idf`)
- [x] Agent Tool-Call Schema Validator (`gym-tool-schema-validator`)

**System Design (5 / 5 done):**
- [x] Recommendations (`design-recommendations`)
- [x] Fraud detection (`design-fraud-detection`)
- [x] RAG service (`design-rag-service`)
- [x] LLM serving on GPUs (`design-llm-serving`)
- [x] Visual search (`design-visual-search`)

**Arena (3 / 3 done):**
- [x] Compact high-F1 classifier (`arena-compact-classifier`)
- [x] Low-latency retrieval (`arena-fast-retrieval`)
- [x] Small image classifier (`arena-small-image-classifier`)

**Model Comparison (2 done):**
- [x] Choosing a fraud model under speed and size limits (`compare-fraud-models`)
- [x] Paired bootstrap, McNemar and Holm correction (`compare-is-it-better`)

**Research Papers (2 done):**
- [x] Reproducing the claims about random Fourier features (`paper-random-features`)
- [x] Ablation study with parts that cover for each other (`paper-ablation`)

---

## Build order & Progress

| Stage | Work | Status | Done when |
|---|---|---|---|
| 1 | Engine, workspace, Gym & Flight Simulator vertical slice | ✅ Done | Both solve/grade in browser; infinite loop stopped cleanly |
| 2 | Dashboard, problem browser, IndexedDB, BYO-GitHub Sync, Colab/Kaggle offload | ✅ Done | Progress survives reload, syncs via GitHub/JSON, exports `.ipynb` |
| 3 | Automated problem checks, then remaining Gym and Flight Simulator problems | ✅ Done | Automated problem checks cover the current catalog; the counts above are historical |
| 4 | Arena and System Design | ✅ Done | System Design (5) and Arena (3) scored, personal bests saved, weekly contest |
| 5 | Five interactive labs | ✅ Done | ML Playground, Transformer Inspector, RAG Playground, Agent Failure Lab, and Research & Ablation Lab run offline in-browser (lazy-loaded, `11.7 kB` gzip) |
| 6 | Interview/60s triage drills, reference sheets, flashcards, weakness recommender, offline PWA, polish | ✅ Done | Lazy `PracticeView` (`Triage Drills`, `Interview Simulator`, `Flashcards`, `Formulas`, `Cheat Sheets`) + domain-weakness recommender + SW caching |

### Recommended Next Milestones
1. Turn on GitHub Pages (**Settings > Pages > Source: GitHub Actions**) so the site goes online.
2. Try the whole site in a real browser, including offline use, GitHub sync and the Colab/Kaggle export.
3. Decide where posted solutions are shared, and what the Competitions page will hold.
4. Bundle Pyodide with the site, and add a peak-memory measurement.

## Limits of the first version

- The RAG lab uses lightweight embeddings, and the agent lab uses a scripted agent instead of a real LLM.
- The transformer inspector uses a tiny model. It shows how the mechanics work, not realistic language ability.
- Accounts, multiplayer, server-side cloud sync, SHAP/LIME tools, and a full offline documentation browser are not included.

## Main risks

| Risk | Response |
|---|---|
| Writing good problems takes longer than building the engine | Format settled in stage 1; automated checks run before adding more |
| Graders reject valid alternative fixes | Test behavior, not code structure, and require a second valid solution |
| The first Python load is slow | Load packages only when a problem needs them, then cache them |
| Large datasets exhaust browser memory | Keep browser datasets small (~20,000 rows or fewer); offload larger/GPU runs to Colab/Kaggle |
