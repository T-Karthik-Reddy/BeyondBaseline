# Agent Tool-Call Schema Validator

Implement `validate_tool_call(payload, schema)` returning `(is_valid: bool, errors: list[str])`.

Schema format:
```python
{
  "required": ["query", "top_k"],
  "properties": {
    "query": {"type": "str"},
    "top_k": {"type": "int", "min": 1, "max": 20},
    "mode": {"type": "str", "enum": ["bm25", "hybrid"]},
  }
}
```
Catch:
- Missing required keys
- Unknown extra keys
- Wrong types (remember in Python `isinstance(True, int)` is `True` — **reject booleans** for `int`!)
- Out-of-range `min`/`max` (the limits themselves are allowed) and invalid `enum` values.

Add one message to `errors` for every problem, not only the first.
