# The Lost Prompt Header

An LLM prompt preprocessor passes its unit tests cleanly, yet production behavior degrades sharply on real user traffic:

- Capitalized headers and acronyms silently stop matching known vocabulary tokens during serving.
- Queries containing unfamiliar words become shorter than expected, shifting downstream token positions.
- On long requests, the model suddenly ignores its system instructions altogether.

## Your Repository

- `normalizer.py` — `normalize_text(text, mode)` cleans whitespace and casing.
- `vocab.py` — `encode_tokens(tokens, vocab)` converts tokens into integer vocabulary IDs.
- `truncator.py` — `truncate_ids(token_ids, max_len)` enforces the model's context length limit.
- `pipeline.py` — `tokenize_for_model(text, vocab, max_len, mode)` wires the three stages together.
- `test_diagnosis.py` — currently contains a smoke test using short, lowercase, in-vocabulary text.

## Your Task

1. Identify the **three real bugs** (and ignore the two distractors in `diagnosis_items`).
2. Add assertions to `run_diagnosis()` in `test_diagnosis.py` that pass on the fixed repo and fail on each single-bug mutant.
3. Patch `normalizer.py`, `vocab.py`, and `truncator.py` so train/serve casing matches, OOV tokens map to `<UNK>`, and truncation preserves the leading prompt header.
