# BeyondBaseline: Implementation Plan

BeyondBaseline is a zero-cost, local-first practice site for machine learning engineering. Users build algorithms from scratch, find bugs in broken ML repos, size production systems, and improve models under competing limits.

> **Zero-Cost Goal:** Learning should not come at a cost. BeyondBaseline runs entirely on the learner's own device, stores progress in IndexedDB and optionally the learner's **own GitHub repo/Gist**, and offloads heavy CPU/GPU workloads to the learner's **own Google Colab or Kaggle** notebooks—with no mandatory account, server, Docker, database, or cloud GPU billing.

> **Current Snapshot (`main`):** Working end-to-end workbench deployed as a static site (Vite + React + TypeScript + Tailwind v4), Dual-Worker Pyodide engine, BYO-GitHub Sync, Colab/Kaggle `.ipynb` + receipt export/import, and **38 validated problems** (**Gym 20**, **System Design 5**, **Flight Simulator 10**, **Arena 3**) passing `scripts/check_problems.py`.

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
| Libraries | NumPy, pandas, scikit-learn, DuckDB | NumPy, pandas, scikit-learn wired; DuckDB not yet loaded | 🟡 Partial |
| Offline Mode | Self-hosted + cached | Service Worker saves the site, and saves Pyodide after first use; no bundled `/pyodide/`; offline use not yet tested in a browser | 🟡 Partial |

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
| Self-hosted offline Pyodide + Service Worker (PWA) | 🟡 Partial | Service Worker cache built, not yet tested in a browser; no bundled `/pyodide/` |
| AI session telemetry (prompt logs for AI-allowed mode) | ⬜ Remaining | AI policy badges (`closed-book`, `hybrid`, `ai-allowed`) exist; no embedded prompt/edit logger |

### 2. The Three Tracks, Formats & Launch Content (Blueprint §§2, 4, 5, 10)

Current total: **38 validated problems** (Blueprint MVP targets **45–55** across a **170+ topic** expandable schema).

| Track / Format | Status | Built | Remaining |
|---|---|---|---|
| **Track 1: The Gym** (Closed-book from-scratch) | ✅ 14 / 14, plus 6 | ROC AUC, 2D Convolution, NMS, RoPE, Beam Search, Gradient Boosting, and all 14 `PLAN.md` Gym problems (Softmax/CE, Linear Reg, Logistic Reg, K-Means, PCA, Decision Tree Split, Backprop w/ grad check, Adam, LayerNorm, Self-Attention, KV-Cache, BPE Tokenizer, Top-K/Top-P, BM25/Hybrid RRF) | Additional DL/CV/SQL/Python-for-ML drills from Blueprint |
| **Track 2: Flight Simulator** (Multi-file debugging & Audit the AI) | ✅ 10 / 10 | Target leakage, Hybrid RAG retrieval, Temporal leakage, Silent broadcasting, Imbalanced metric, Gradient accumulation, Covariate drift, Agent loop, Checkpoint resume, Context window | — |
| **Track 3: Pareto Arena** (AI-allowed multi-objective) | ✅ 3 / 3 | *Compact High-F1 Classifier*, *Fast Retrieval*, *Small Image Classifier* (Pareto chart, Gold/Pass tiers), weekly featured contest | Local Elo/tier history |
| **Constrained ML System Design** | ✅ 5 / 5 | *RAG Service*, *Recommendations*, *Fraud Detection*, *LLM Serving*, *Visual Search* (capacity math + trade-off rubrics) | — |
| **Format #2: Dataset & Feature Engineering** | ⬜ Remaining | Synthetic in-memory generators inside `extract.py` only | Bundled CSV/Parquet dataset previewer & prediction submission flow |
| **Format #8: Model Comparison Benchmarks** | ⬜ Remaining | Arena grades single model | Side-by-side multi-architecture comparison workspace |
| **Format #9: Research Paper Reproduction & Ablations** | ⬜ Remaining | Not built | Paper reproduction tasks + structured ablation tables |

### 3. Interactive Playgrounds & Labs (Blueprint §§6, 11)

All **6** labs are **⬜ Not Yet Implemented**:

1. **ML Playground** — synthetic data generator, live decision boundaries, loss curves, LR/batch/regularization controls.
2. **Visual Transformer Inspector** — tokenization, embeddings, Q/K/V, attention heatmaps, KV-cache memory growth.
3. **RAG Playground** — local text/PDF import, chunking/overlap controls, hybrid search, context precision/recall.
4. **Agent Execution & Failure Lab** — scripted single/multi-agent traces, injected tool failures, loop/recovery debugging.
5. **ML Research & Ablation Lab** — multi-seed ablations, comparison tables, exportable markdown experiment reports.
6. **ML Statistics & Experimental Rigor Lab** (Blueprint §11) — bootstrap CIs, paired significance tests, power analysis, calibration, p-hacking traps.

### 4. Datasets, Generators & Platform Features (Blueprint §§7, 8, 11)

| Feature | Status | Notes |
|---|---|---|
| Dashboard, streak, track bars, Skill Radar, recent runs | ✅ Done | Persists in IndexedDB; verified live in Chrome |
| Problem Browser (search, track/diff filter, bookmarks, revision due, random) | ✅ Done | Works from a small catalog; each problem loads when opened |
| Progressive hints, editorial unlock, personal notes | ✅ Done | Stored per problem & synced |
| Progress export/import + **BYO-GitHub Sync** (Repo / Gist) | ✅ Done | Replaces SQLite backup + future cloud sync at \$0 |
| **Colab / Kaggle `.ipynb` + metadata + receipt import** | ✅ Done | Beyond blueprint — gives learners free GPU/CPU |
| Weak-area recommendation engine | 🟡 Basic | Picks first unsolved Gym problem; no domain-weakness ranking yet |
| Reproducibility & Audit Panel (seed, pkg versions, artifact hashes) | 🟡 Partial | Seeds & SHA-256 receipt checksums exist; no dedicated audit panel |
| Data previewer in Workspace | ⬜ Remaining | No tabular CSV/Parquet preview tab yet |
| Bundled local dataset library (15 datasets: Iris, Titanic, Churn, Housing, Digits, MovieLens, etc.) | ⬜ Remaining | None bundled yet |
| Standalone Configurable Dataset / Incident Generator (§§7, 11) | ⬜ Remaining | Leakage/drift injectors exist only inside individual problems |
| SQL-for-ML drills (DuckDB) & ML-scoped Python engineering drills (§§8, 11) | ⬜ Remaining | Neither DuckDB loading nor SQL/Python drills added yet |
| Interview Simulator & 60-second Diagnostic Triage Drills (§§8, 11) | ⬜ Remaining | Timed rounds + artifact-based triage drills not built |
| Reference & Active Recall (formulas, cheat sheets, flashcards) | ⬜ Remaining | Not built |
| Error Analysis Slicer (FP/FN, confusion matrices, worst slices) | ⬜ Remaining | Not built |
| Model Explainability Toolkit (SHAP/LIME/permutation importance) | ⬜ Remaining | Deferred |
| Responsible AI & Robustness Lab (fairness, calibration, OOD) | ⬜ Remaining | Not built |
| Personal Projects & Local Notebook Workspace (§11) | ⬜ Remaining | Not built |
| Offline Documentation Browser (§11) | ⬜ Remaining | Deferred |
| Embedded Concept Visualizer Widgets (§11) | ⬜ Remaining | Not built |
| Global multiplayer contests / community packs (Phase 8) | ⬜ Optional | Intentionally deferred; local Arena + GitHub sync cover single-user \$0 core |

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

---

## Launch problems (38 Validated — Gym 20, System Design 5, Simulator 10, Arena 3)

**Flight Simulator (10 / 10 done)**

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

**Gym (20 done)**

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

---

## Build order & Progress

| Stage | Work | Status | Done when |
|---|---|---|---|
| 1 | Engine, workspace, Gym & Flight Simulator vertical slice | ✅ Done | Both solve/grade in browser; infinite loop stopped cleanly |
| 2 | Dashboard, problem browser, IndexedDB, BYO-GitHub Sync, Colab/Kaggle offload | ✅ Done | Progress survives reload, syncs via GitHub/JSON, exports `.ipynb` |
| 3 | Automated problem checks, then remaining Gym and Flight Simulator problems | ✅ Done | All Gym (20) and Flight Simulator (10) problems pass `scripts/check_problems.py` |
| 4 | Arena and System Design | ✅ Done | System Design (5) and Arena (3) scored, personal bests saved, weekly contest |
| 5 | Five interactive labs | ✅ Done | ML Playground, Transformer Inspector, RAG Playground, Agent Failure Lab, and Research & Ablation Lab run offline in-browser (lazy-loaded, `11.7 kB` gzip) |
| 6 | Interview/60s triage drills, reference sheets, flashcards, weakness recommender, offline PWA, polish | ✅ Done | Lazy `PracticeView` (`Triage Drills`, `Interview Simulator`, `Flashcards`, `Formulas`, `Cheat Sheets`) + domain-weakness recommender + SW caching |

### Recommended Next Milestones
1. Build **Stage 6**: 60-second Diagnostic Triage Drills, Interview Simulator, Reference/Flashcards, Data Previewer, domain-weakness recommender, and optional self-hosted `/pyodide/`.
2. Optional: Add the 6th lab from Blueprint §11 (ML Statistics & Experimental Rigor Lab: bootstrap CIs, paired tests, power analysis, calibration).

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
