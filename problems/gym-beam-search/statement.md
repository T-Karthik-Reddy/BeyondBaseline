# Beam Search with Length Penalty

Greedy decoding takes the best next token and can miss the best **sequence**. Implement beam search.

## `beam_search(step_fn, bos, eos, beam_size, max_len, alpha=0.0)`
`step_fn(tokens)` takes a list of token ids that starts with `bos`. It returns one log-probability per vocabulary token for the next position. An impossible token has the value `-inf`.

Return `(tokens, score)` for the best sequence. `tokens` is a list of ints **without** `bos`, and it includes `eos` if the sequence ended with it.

## Rules
1. Start with one live sequence, `[bos]`, with a log-probability of `0`.
2. At each step, extend every live sequence with every token, except those with `-inf`. Put all candidates in **one** pool and keep the `beam_size` with the highest total log-probability.
3. A kept candidate that ends in `eos` is finished: set it aside and never extend it. The others stay live.
4. Stop when no sequence is live or after `max_len` generated tokens.
5. Choose the winner among the finished sequences **and** those still live at the end:
```text
score = total log-probability / (number of generated tokens) ** alpha
```
The number of generated tokens includes `eos`. If two candidates are equal in step 2 or 5, the smaller token list wins, compared as Python lists.
