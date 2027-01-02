# Editorial: Designing Fail-Safe Agent Loops

## Three Silent Failure Modes Behind One Green Demo

When every tool succeeds in a demo, an agent loop never touches its error paths or loop guards. All three mutants in this problem are completely invisible on the happy path:

1. **Free retries (`free-retries`, `agent.py`):** `steps` was incremented only on tool success. When a dependency went down, every failing call bypassed the `max_steps` budget, letting the agent issue hundreds of calls despite `max_steps = 8`. A budget must count *attempts*, because attempts consume wall-clock latency, rate limits, and API cost.
2. **Hidden failures (`hidden-failure`, `executor.py`):** Catching `ToolError` and returning the error text as a normal result with `ok=True` erased the boundary between data and failure. The policy had no signal to retry or fall back, so it literally reported `"timeout"` as the item's price.
3. **Blind loop guard (`blind-guard`, `guard.py`):** Including the step number in the deduplication key made every invocation unique, defeating duplicate detection completely.

## Exact Solution Walkthrough

- **`agent.py`:** Move `steps += 1` outside any success conditional so every executed tool call consumes exactly one step, returning `status="step_limit"` once `steps == max_steps`. Check `guard.allow(len(trace), name, args)` *before* invoking the tool and return `status="repeated_call"` when blocked. Instantiate a fresh `LoopGuard(max_repeats)` inside `run_agent` so state never leaks across runs.
- **`executor.py`:** Wrap `registry.call(name, args)` in a `try/except ToolError` block returning a structured envelope: `{"ok": False, "value": None, "error": str(exc)}` on failure and `{"ok": True, "value": value, "error": None}` on success. Never infer failure from falsy values—`0`, `""`, and `[]` are legitimate tool outputs.
- **`guard.py`:** Canonicalize the call key independently of step number and dict insertion order using `json.dumps([name, args], sort_keys=True, default=str)`. Increment `self.seen[key]` and return `self.seen[key] <= self.max_repeats`.

## Complexity and Edge Cases

The guard runs in `O(L)` per call (where `L` is serialized argument size) and `O(S · L)` memory over a run of `S` steps. Using `default=str` prevents `TypeError` on non-JSON argument types, though nested unhashable objects with different insertion orders are normalized cleanly by `sort_keys=True`. Note one subtlety: if `args` contains sets or custom objects, canonical stringification should remain deterministic.

## Why Diagnosis Tests Fail

These safety nets mask each other. If `agent.py` stops counting failed steps, the loop guard can still halt repeated identical calls; if `guard.py` is blind, `max_steps` eventually terminates the run. A weak test that only asserts "the agent terminated" passes on broken code. `test_diagnosis.py` must verify *both* the exact exit `status` (`"step_limit"` vs `"repeated_call"`) and the exact number of calls made, plus a falsy-but-valid return value (`0` or `""`) to confirm success checks inspect `ok` rather than truthiness.
