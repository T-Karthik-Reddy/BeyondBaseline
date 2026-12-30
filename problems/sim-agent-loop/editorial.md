# Editorial: The Agent That Never Stops

All three bugs are invisible while every tool works, which is why the demo passed.

**Failed calls were free (`agent.py`).** `steps` only went up after a success, so a tool that stayed down gave the agent an unlimited budget. A budget has to count attempts, because attempts are what cost time and money.

**Failures looked like successes (`executor.py`).** The error text was returned as a normal value with `ok=True`. The policy had no way to know it should fall back, so it passed "timeout" on as the answer. Keep failures separate from values, and do not decide success by checking whether the value is empty: `0` is a valid answer.

**The guard could not see repeats (`guard.py`).** The step number was part of the key, so every call looked new.

## Why the test matters
Each bug hides behind another safety net. The step limit still ends a run when the guard is broken, and the guard still ends a run of identical calls when the step limit is broken. A test that only checks "the agent stopped" misses both. Check **why** it stopped and **how many** calls it made.
