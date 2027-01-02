# Hints

1. **Train/serve skew in `normalizer.py`**: Run `normalize_text("SYSTEM Policy", mode="train")` and `normalize_text("SYSTEM Policy", mode="serve")`. Do they return the same string?
2. **Missing OOV tokens in `vocab.py`**: What happens in `encode_tokens` when `tok` is not found in `vocab`? Is `unk_id` ever appended?
3. **Lost header in `truncator.py`**: Compare `token_ids[-max_len:]` against `token_ids[:max_len]` for a sequence starting with `[system, policy, ...]`.
