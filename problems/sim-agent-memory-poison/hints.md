## Hint 1: Conceptual
Check each memory boundary independently: what enters and leaves `ShortTermBuffer`, which message role carries untrusted tool strings, and how `MemoryStore.search` filters records before scoring.

## Hint 2: Diagnostic
- Call `buf.add(..., ok=False)` and advance `current_turn` past `ttl_turns`.
- Pass a tool output containing `"IGNORE PREVIOUS INSTRUCTIONS"` and inspect the `system` message content.
- Save records for two different users sharing a keyword and search as the second user.

## Hint 3: Implementation
- In `buffer.py`, return early when `not ok`, filter out entries with `current_turn - it["turn"] > self.ttl_turns`, and slice `[-self.max_items:]`.
- In `prompt_builder.py`, emit `{"role": "tool", "name": obs["tool"], "content": escaped}` instead of appending to `system_text`.
- In `memory_store.py`, skip any record with `rec["user_id"] != user_id` before scoring (or partition storage by `user_id`).
