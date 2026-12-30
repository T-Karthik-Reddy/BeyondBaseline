# The Agent That Never Stops

A support agent worked perfectly in the demo. Last night one of its tools went down, and three things were reported:

1. One run made hundreds of tool calls, although `max_steps` was set to 8.
2. A customer was told that the price of an item is **"timeout"**.
3. Another run asked the weather tool the same question on every step, and nothing stopped it.

The agent uses a scripted policy instead of a real LLM, so every run is repeatable.

## How it should behave

- Every tool call uses one step, **whether it succeeds or fails**. When the budget is used up, the status is `"step_limit"`.
- A `ToolError` becomes an observation with `ok=False`, `value=None` and the message in `error`. A tool may return an empty value such as `0` or `""`, and that is still a success.
- The same call may run at most `max_repeats` times in one run. After that the status is `"repeated_call"`. Two calls are the same if the tool and the arguments match, **in any argument order**.
- Each run starts with a clean guard.

## Your tasks

### 1. Diagnosis: `test_diagnosis.py`
Write `run_diagnosis()` so that it passes on the fixed repo and raises an error on each version that contains one of the bugs. The policies in `scenarios.py` are there to help you.

### 2. Patch
Fix the bugs. Do not change `tools.py` or `scenarios.py`, and keep the function signatures.
