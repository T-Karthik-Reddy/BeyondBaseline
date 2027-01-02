# Changelog

All notable changes to BeyondBaseline are documented here by pull request.

## PR #12 — Polish, Quality Gates & Mobile UX
- **Mobile Navigation**: Added responsive mobile menu button (`sm:hidden`) exposing all 7 routes cleanly at 390px.
- **Focus Management**: Added auto-focus, Escape-to-close, and focus restoration in `DocsDrawer`; post-submit focus moves to Grading Results.
- **PWA Installability**: Added `icon-192.png`, `icon-512.png` (`any maskable`), and `apple-touch-icon.png`.
- **WASM Memory Visibility**: Surfaced `heapMb` in Workspace status bar and Console header.
- **Arena Integrity**: Required finite `index_bytes`/`model_bytes >= 16 B` and explicit `ref_elapsed_ms` in `arena-fast-retrieval` and `arena-small-image-classifier` graders.
- **Performance & Quality Gates**: Added `scripts/check_budget.mjs` (bundle budget), `scripts/check_drills.py` (CI gate ensuring every Python drill starter fails and solution passes), and `scripts/new-problem.mjs` (`npm run new:problem`).
- **Deferred Precaching**: Deferred background precache in `src/main.tsx` via `requestIdleCallback` and skipped on `saveData`.

## PR #11 — Friend v2 Review Fixes
- Fixed Python Drill #8 (`deterministic-seed-split`) SHA-256 mapping so starter fails and reference passes.
- Switched grading elapsed timing to JS-side `performance.now()` (defeating `time.perf_counter` monkeypatching).
- Corrected `arena-compact-classifier` starter metrics, SQL-for-ML `expectedRows` display, `ErrorBoundary`, skip link, offline error message, Console empty-output message, and weekly rotation wiring.
- Added `CONTRIBUTING.md`, `SECURITY.md`, and updated `PLAN.md`.

## PR #10 — Deep Editorials Across All 76 Problems
- Deepened all remaining 41 `< 300`-word editorials so all 76/76 problems are `>= 347` words (average ~441 words) with zero raw `$` LaTeX delimiters.
- Tightened `scripts/check_editorials.py` to enforce `>= 300` words globally.

## PR #9 — 25 Simulators, 5 Expert Gym, Curriculum & Playwright/Axe CI
- Expanded Flight Simulator from 10 to 25 multi-file incidents (each with 3 mutants + 2 distractors).
- Added 5 Expert Gym problems (`76` total problems), `CurriculumView` (`#/curriculum`), and `playwright-axe.yml` CI.
- Fixed hash-routing initial-mount race via `readInitialRoute()` and 32-bit `np.intp` in `sim-moe-router-collapse`.

## PR #8 — Real Arena Artifact Sizing & Simulator Distractors
- Added serialized plain-`artifact` byte measurement to `arena-compact-classifier`.
- Added 2 plausible distractors to all 10 original Simulators with false-positive penalty and pre-solve root-cause hiding.

## PR #7 — Concurrency, Lockdown & Simulator Integrity
- Added promise-chain mutex + cancel token terminating both Worker A and B safely.
- Locked down Worker B with `lockDownScope(self)`, gated Simulator `Solved` on `>= 2/3` mutant kill rate, added mobile `Wrap` toggle and `100dvh`.

## PR #6 — Sync v2, Security Hardening & Offline Support
- Sync bundle v2 (`schemaVersion: 2`) with `updatedAt` tombstones, `bb-*` persistence, `Clear Local Data`, public-repo/Gist guard, 64 KB `_CappedWriter`, and SW dataset caching.
