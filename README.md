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

## Problems (76)

- **Gym (39):** build it from scratch, from stable softmax, convolution and gradient boosting to KV-cache, rotary embeddings and beam search
- **Flight Simulator (25):** find and fix the bugs in small multi-file ML repos. You are graded on the test you write to expose the bugs, and on the fix
- **System Design (5):** size a RAG service, a recommender, fraud detection, LLM serving and visual search
- **Arena (3):** compact classifier, fast retrieval and small image classifier, scored on accuracy, size and speed together. One is featured each week
- **Model Comparison (2):** test several models on the same data and defend the one you would ship, using cross-validation, cost limits and significance tests
- **Research Papers (2):** reproduce the claims of a real paper, and run an ablation study to find which parts of a model matter

Every problem follows the `problems/<slug>/` format (`problem.yaml`, `statement.md`, `hints.md`, `editorial.md`, `workspace/`, `grader/`, `solutions/`, and `mutants/` for Flight Simulator). [PLAN.md](PLAN.md) has the full list and the roadmap.

On a question page, the hints, editorial, solutions and charts are headings under the problem. Each one opens in place. After solving a problem you can post your own solution with an explanation. It is saved on your device and in your own GitHub sync, so other people do not see it. The Competitions page is a placeholder for now.

There are also 7 interactive labs, and a Practice area with SQL, Python and triage drills, flashcards and an interview simulator.

## Development

Needs Node 22 or newer. The problem checks also need Python 3.12 with NumPy, pandas, scikit-learn and PyYAML.

```bash
npm install
npm run dev              # Bundle problems and start the site
npm run build            # Type-check and build the static site into dist/
npm test                 # Service tests, then every graded problem in the site's own Python engine
npm run check:problems   # Starters and mutants fail, both solutions pass, results repeat
```

To check only what you are working on:

```bash
python scripts/check_problems.py sim-agent-loop
PROBLEMS=sim-agent-loop npm run test:engine
```

If you change dependencies, use npm 11.21 or newer (`npx npm@11 install`). npm 11.6 on Windows leaves Linux packages out of the lockfile, and `npm ci` then fails in GitHub Actions.

### Adding a problem

Add a folder under `problems/`. The bundler picks it up and rejects missing or invalid metadata. Each problem is a separate file that loads when it is opened, so a bigger library does not slow down the first page. GitHub Actions splits the checks into parallel parts; raise the number of parts in `.github/workflows/check-problems.yml` as the library grows.

## Security

- Your code runs in its own worker. Before it starts, the worker loses access to browser storage, network requests and messaging, so it cannot read a saved GitHub token. The grader runs in a second worker.
- One gap remains: code can still ask the browser to load a script from a URL with a dynamic `import()`. The page's Content Security Policy does not cover the worker, so this is not blocked. The worker holds no token or saved progress to send.
- Imported and synced files are checked before they are saved, and Markdown is sanitized before it is shown.
- The GitHub token stays in this browser's storage and is never included in exports. Use a fine-grained token limited to one private repo.
- The token is stored in plaintext in this origin's IndexedDB. Any script executing in the same origin while the app is open could read it; disconnecting deletes the saved copy but does not revoke it at GitHub. Revoke the token in GitHub if it may have been exposed.
- Hidden tests ship with the site, so scores are for personal practice only.
- Submission history keeps the newest 5,000 records locally; the dashboard shows the newest 200.

## Offline use

The published build saves the whole site for offline use after the first visit. Python and its packages are saved the first time a problem needs them.

To self-host Pyodide for 100% offline execution, place the Pyodide distribution in `public/pyodide/` and point **Settings → Pyodide Runtime Base URL** to `./pyodide/`.

See [PLAN.md](PLAN.md) for the roadmap.
