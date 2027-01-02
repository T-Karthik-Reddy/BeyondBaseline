# Poisoned Memory: Stale Buffers, Role Injection & Tenant Leaks

A multi-tenant support agent passed single-user happy-path tests. In production, three severe incidents occurred:

1. Expired observations and `ok=False` API error messages stayed in short-term memory forever and kept steering later turns.
2. External tool output containing prompt-injection text was appended straight into the `system` message, overriding the assistant's policy.
3. One customer's memory search returned private notes belonging to a different `user_id`.

## How it should behave

- `ShortTermBuffer` must ignore failed observations (`ok=False`), evict any entry older than `ttl_turns` (`current_turn - entry["turn"] > ttl_turns`), and keep at most the `max_items` most recent entries.
- `build_messages` must keep untrusted tool outputs out of the `system` role by placing them in separate `role="tool"` messages with HTML/angle-bracket escaping.
- `MemoryStore.search(user_id, query, limit)` must return **only** records where `record["user_id"] == user_id`.

## Your tasks

### 1. Diagnosis: `test_diagnosis.py`
Write `run_diagnosis()` so that it passes on the fixed repository and raises an `AssertionError` on every single-bug mutant.

### 2. Patch
Fix the bugs in `buffer.py`, `prompt_builder.py`, and `memory_store.py` while keeping all public signatures intact.
