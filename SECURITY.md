# Security Policy

## Architecture & Threat Model
BeyondBaseline is a **static, single-user, zero-cost web application** hosted on GitHub Pages:
- **Dual-Worker Pyodide Sandbox:** User code executes exclusively in Worker A with prototype-chain global lockdown (`src/engine/sandbox.ts`), 64 KB stdout/stderr cap, path-traversal / stdlib-shadowing checks, and hard timeout termination. Worker B holds the grader, never executes user code, and is also locked down after package load.
- **Known Client-Side Limits (Honest Disclosure):**
  - Because there is no server, hidden tests and graders ship in the browser bundle — scores are for **personal practice, not third-party proof**.
  - On GitHub Pages, CSP is delivered via `<meta http-equiv="Content-Security-Policy">`, which is not reliably inherited by ES module workers. Worker A never receives the user's GitHub token.
  - GitHub Personal Access Tokens are stored in browser IndexedDB (never uploaded by the app). Use a **fine-grained PAT** scoped strictly to a single private repository with `Contents: Read and write`.
  - Pyodide `v0.27.5` loads from `cdn.jsdelivr.net` by default; users can configure a self-hosted same-origin runtime URL in Settings.

## Reporting a Vulnerability
Please open a GitHub Security Advisory (or private report to `T-Karthik-Reddy`) rather than posting sensitive details publicly.
