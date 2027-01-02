# Security Policy

## Architecture & Threat Model
BeyondBaseline is a **static, single-user, zero-cost web application** hosted on GitHub Pages:
- **Dual-Worker Pyodide Sandbox:** User code executes exclusively in Worker A with prototype-chain global lockdown (`src/engine/sandbox.ts`), 64 KB stdout/stderr cap, path-traversal / stdlib-shadowing checks, and hard timeout termination. Worker B holds the grader, never executes user code, and is also locked down after package load.
- **Bounded messages:** Extract results are limited to 50,000 values, 32 nested levels, and 1.5 million estimated JSON text characters before serialization. GitHub API responses are streamed with a 16 MiB maximum before JSON parsing.
- **Worker request privacy:** After the first user-code run, Worker A disables event-listener registration and freezes its existing message handler so submitted code cannot subscribe to later workspace requests.
- **No hard memory quota:** The worker has a wall-clock timeout and bounded messages, but the browser does not provide this app with a reliable per-worker RAM limit. User code can still allocate enough WebAssembly memory to make a low-RAM tab reload or crash before timeout.
- **Known Client-Side Limits (Honest Disclosure):**
  - Because there is no server, hidden tests and graders ship in the browser bundle — scores are for **personal practice, not third-party proof**.
  - On GitHub Pages, CSP is delivered via `<meta http-equiv="Content-Security-Policy">`, which is not reliably inherited by ES module workers. Worker A never receives the user's GitHub token.
  - **GitHub PAT Storage Risk (Plaintext IndexedDB):** GitHub Personal Access Tokens are stored in **plaintext IndexedDB** (never uploaded to any BeyondBaseline server, since there is none). On GitHub Pages, `*.github.io` is a shared origin, so other scripts running under the same origin could read IndexedDB. Use a **fine-grained PAT** scoped strictly to a single private repository with `Contents: Read and write` and an expiration date, and use **Disconnect & Delete Token** in Settings when finished on shared machines.
  - **Pinned Pyodide Runtime (CDN vs. Vendoring):** Pyodide `v0.27.5` loads from `https://cdn.jsdelivr.net/pyodide/v0.27.5/full/` by default rather than being vendored directly into GitHub Pages because the full WebAssembly runtime plus scientific packages (`numpy`, `pandas`, `scikit-learn`, `scipy`, `duckdb`) is large and would bloat repository/deployment size. Both `cleanRuntimeUrl` and the Web Workers enforce a strict allowlist accepting only same-origin paths or the exact pinned `https://cdn.jsdelivr.net/pyodide/v0.27.5/full/` URL (failing closed otherwise). Users who need full offline control can self-host Pyodide on the same origin and configure that path in Settings.
  - **Memory Profile on Low-RAM Devices:** The 4 `scikit-learn` simulator problems allocate sizable WebAssembly heaps in the browser; on 2 GB devices, `sim-covariate-drift` can peak around ~1.8 GB in constrained environments and may trigger tab reloads or slow GC pauses.

## Reporting a Vulnerability
Please open a GitHub Security Advisory (or private report to `T-Karthik-Reddy`) rather than posting sensitive details publicly.
