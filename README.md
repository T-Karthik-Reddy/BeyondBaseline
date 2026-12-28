# BeyondBaseline

**Learning should not come at a cost.** BeyondBaseline is a zero-cost, local-first ML engineering workbench designed to run entirely on the learner's own device, GitHub account, and free Colab/Kaggle compute—requiring no backend server, database, paid auth, or cloud GPU billing.

## Zero-Cost Architecture

| Layer | Choice | Cost |
|---|---|---|
| Hosting | Static Vite + React build on GitHub Pages | $0 |
| Editor | Locally bundled Monaco Editor (with Diff View) | $0 |
| In-Browser Python | Dual-Worker Pyodide WebAssembly (`Worker A` sandbox with hard timeout kill + isolated `Worker B` grader) | $0 |
| Progress Storage | IndexedDB locally + optional **BYO-GitHub Sync** (user's own private Repo or Gist) + JSON export/import | $0 |
| Heavy CPU / GPU | One-click **Colab / Kaggle `.ipynb` Export** + `kernel-metadata.json` + one-click GitHub→Colab URL + Receipt Import | $0 |

## Included Launch Problems (Stages 1–4 Slice)

- **Gym (4):** Stable Softmax & Cross-Entropy, Linear Regression (GD), Logistic Regression (Stable BCE), Layer Normalization
- **Flight Simulator (2 multi-file repos, mutant-killing diagnosis + patch grading):**
  - *The 99% Accuracy Trap* (target proxy leakage, duplicate users across splits, scaler fitted before split)
  - *Broken Hybrid RAG Service* (missing L2 normalization, dropped metadata, unbounded cache + mid-session memory cap shift)
- **System Design (1):** Constrained RAG Service Capacity Design (instant quantitative grader + architecture trade-off)
- **Arena (1):** Compact High-F1 Classifier (multi-objective Pareto chart: F1, Recall, Model Size, Latency Ratio)

Every problem follows the `problems/<slug>/` format (`problem.yaml`, `statement.md`, `hints.md`, `editorial.md`, `workspace/`, `grader/`, `solutions/`, and `mutants/` for Flight Simulator) and is validated by `scripts/check_problems.py`.

## Development

```bash
npm install
npm run check:problems   # Verify starter fails, mutants fail, ref + alt pass, determinism
npm run dev              # Bundle problems & start local workbench
npm run build            # Type-check, bundle problems, and build static dist/
```

To self-host Pyodide for 100% offline execution, place the Pyodide distribution in `public/pyodide/` and point **Settings → Pyodide Runtime Base URL** to `./pyodide/`.

See [PLAN.md](PLAN.md) for the full 30-problem roadmap.
