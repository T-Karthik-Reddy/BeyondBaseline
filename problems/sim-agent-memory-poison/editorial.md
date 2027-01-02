# Editorial: Poisoned Memory

Agent memory bugs are especially dangerous because they persist across turns and cross trust boundaries. Every one of these three bugs looks harmless in a single-user, single-turn demo where tools always succeed and return benign text.

## Root Causes and Intuition

1. **Unbounded, stale short-term buffer (`buffer.py`).** Accepting `ok=False` observations poisons the agent's working context with transient errors (`500 timeout`, rate limits) that outlive the outage. Without TTL eviction (`current_turn - entry["turn"] <= ttl_turns`) and a hard capacity cap (`max_items`), old facts linger indefinitely, inflating token usage and causing the model to act on superseded state. Evicting both on write (`add`) and on read (`active`) ensures stale data is never returned regardless of how much time elapsed since the last insert.

2. **System-role prompt injection (`prompt_builder.py`).** Concatenating untrusted tool outputs into the `system` message collapses the privilege boundary between developer instructions and external data. Chat models assign the highest instruction authority to the `system` role, so a web page or ticket body containing `"IGNORE PREVIOUS INSTRUCTIONS"` immediately hijacks policy compliance. Placing external outputs in dedicated `role="tool"` messages and escaping special delimiters (`<`, `>`, role markers) preserves the trust hierarchy.

3. **Missing tenant filter (`memory_store.py`).** In multi-tenant retrieval, scoring across a global list without filtering `rec["user_id"] == user_id` turns every shared keyword into a cross-tenant data breach. Even when relevance scores happen to favor the caller's own notes in a small demo, a single sparse query or an adversarial keyword match leaks another customer's invoice, credentials, or internal notes. Partitioning storage by `user_id` (e.g., `dict[str, list[dict]]`) provides structural isolation so forgetting a filter inside a scoring loop cannot leak records.

## Production Failure Signature

Teams typically observe rising prompt token counts per turn, repeated apologies for transient outages that already recovered, sudden instruction-following anomalies right after a web/email tool call, and privacy alerts triggered by customers seeing unfamiliar account identifiers.

## Complexity

Let `M` be `max_items`, `R` be total stored records, and `R_u` be records for tenant `u`. Buffer insertion and active retrieval run in `O(M)` time and space. Tenant-filtered search runs in `O(R * L)` with a flat scan or `O(R_u * L)` when partitioned by `user_id`, where `L` is average record length. Message construction runs in `O(T + K)` for `T` tool outputs and `K` memories.

## Prevention

Treat tenant isolation as a mandatory storage-layer invariant, enforce strict role separation and escaping in a single tested prompt builder, and fuzz short-term buffers with failed calls, skipped turns, and burst writes in CI.
