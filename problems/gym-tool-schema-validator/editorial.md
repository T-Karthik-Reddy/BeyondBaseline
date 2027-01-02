# Editorial: Agent Tool-Call Schema Validator

## Intuition & Design Goal

When an LLM emits a structured tool call, the JSON payload crosses an untrusted boundary into executable code. Failing silently, coercing wrong types, or stopping at the first error degrades both safety and agent recovery. The validator's job is to enforce a strict contract—required keys, closed key set, exact primitive types, numeric bounds, and allowed enums—and **collect every violation in a single pass** so the caller can return actionable feedback to the model in one retry loop.

## Algorithm Walkthrough

The reference implementation initializes `errors = []` and extracts `props = schema.get("properties", {})`.

1. **Required keys check**: For each `req` in `schema.get("required", [])`, if `req not in payload`, it appends `"missing required key: {req}"`. Checking presence against the schema ensures omitted arguments are caught even when the payload is empty.
2. **Per-key validation**: For every `(key, val)` in `payload.items()`:
   - **Unknown keys**: If `key not in props`, append `"unknown key: {key}"` and `continue`, preventing a `KeyError` and catching hallucinated parameter names.
   - **Strict type checks**: Look up `t = spec.get("type")`. For `"int"`, reject values failing `isinstance(val, int)` **or** passing `isinstance(val, bool)`, then `continue`. For `"str"`, reject non-strings and `continue`. Early `continue` after a type failure avoids nonsensical follow-up comparisons like `val < spec["min"]` throwing a `TypeError` on a string.
   - **Domain constraints**: Verify `"enum"` membership with `val not in spec["enum"]`, and enforce inclusive `"min"`/`"max"` bounds only when `isinstance(val, (int, float))`.

Finally, it returns `(len(errors) == 0, errors)`.

## Complexity

Let `R` be the number of required keys, `K` be the number of keys in `payload`, and `E` be the total enum size checked.
- **Time**: `O(R + K + E)` assuming average `O(1)` dict lookups; converting `spec["enum"]` to a `set` reduces repeated membership scans to `O(1)`.
- **Space**: `O(R + K)` in the worst case for the accumulated `errors` list.

## Edge Cases & Pitfalls

- **Python's `bool` is a subclass of `int`**: `isinstance(True, int)` evaluates to `True`, and `True >= 1` is also `True`. Without explicitly checking `isinstance(val, bool)`, a hallucinated boolean silently passes both type and range checks for integer parameters.
- **Inclusive bounds**: Using `<=` or `>=` instead of `<` and `>` wrongly rejects exact boundary values like `top_k = 1` or `top_k = 20`.
- **Short-circuiting vs. accumulating**: Returning `False` on the first error forces extra LLM round-trips when multiple fields are wrong simultaneously.

## Production Lessons

Treat tool schemas as defense-in-depth rather than a formality. In production agent frameworks, pair strict schema validation (JSON Schema / Pydantic with `extra="forbid"` and strict non-coercing types) with clear, structured error strings that name the offending key and constraint—models self-correct dramatically faster when shown every violation at once.
