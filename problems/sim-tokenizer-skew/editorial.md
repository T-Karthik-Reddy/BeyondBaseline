# Editorial: The Lost Prompt Header

## Root Causes

This incident combines three common NLP/LLM preprocessing bugs that pass simple lowercase smoke tests but break under production traffic:

1. **Train/serve casing skew (`normalizer.py`)**: `normalize_text` lowercased input only when `mode == "train"`, leaving `mode == "serve"` untouched. Because the vocabulary was constructed from lowercased training tokens, every capitalized word at serving time failed dictionary lookup.
2. **Silent dropping of unknown tokens (`vocab.py`)**: `encode_tokens` retrieved `unk_id = vocab["<UNK>"]` and then never used it—unknown tokens were simply skipped. Dropping tokens collapses positional distances, merges unrelated neighboring words, and turns an out-of-vocabulary query into an empty or severely distorted sequence.
3. **Left-side truncation (`truncator.py`)**: `truncate_ids` sliced `token_ids[-max_len:]` instead of `token_ids[:max_len]`. When prompts place system instructions and policy headers at the start of the sequence, slicing from the left drops the header completely and leaves the model unsteered.

## Mathematical Intuition

A tokenizer defines a deterministic map `phi: String -> Z^L`. For a model trained on `D_train`, inference assumes `P_serve(phi(x))` uses the exact same map `phi` as training:

- **Equivariance broken by case skew**: If `phi_train(x) = f(lower(x))` while `phi_serve(x) = f(x)`, then tokens such as `"SYSTEM"` and `"system"` map to completely different IDs (`<UNK>` vs `1`). Every capitalized token behaves like distribution shift even when the underlying text is identical.
- **Length preservation via `<UNK>`**: Replacing an unknown word with `<UNK>` preserves token count `|phi(x)| = |tokens|` and keeps relative positional encodings intact, while signaling uncertainty to the embedding layer.
- **Prefix preservation under budget `L`**: When a sequence `t_1, ..., t_n` contains a mandatory header `t_1, ..., t_h` with `h <= L`, right truncation keeps `t_1, ..., t_L`, guaranteeing that system instructions remain inside the context window.

## Production Failure Signature

In production LLM services, these bugs manifest as:

- Sudden spikes in `<UNK>` rate or misclassified capitalized brand names/acronyms even though offline validation looked clean.
- Shortened input lengths in telemetry logs relative to whitespace word counts.
- System-prompt jailbreaks or formatting failures that trigger exclusively on requests exceeding `max_len`.
- Zero-length token errors when a user submits entirely out-of-vocabulary text.

## Complexity

Whitespace splitting, lowercasing, vocabulary lookup, and slicing each run in `O(n)` time and `O(n)` space where `n` is the input length in characters or tokens. Hash-table dictionary lookup is `O(1)` amortized per token.

## Prevention

- Share a single immutable tokenizer artifact and normalization config between offline training and online serving—never branch on `mode` inside text normalization.
- Unit-test mixed-case strings, punctuation, empty inputs, and out-of-vocabulary words explicitly, asserting both exact token IDs and output length.
- Test truncation with identifiable sentinel header and footer tokens so left vs right slicing fails immediately on a single assertion.
- Track online OOV rate (`count(<UNK>) / total_tokens`) and truncation rate as first-class monitoring metrics.
