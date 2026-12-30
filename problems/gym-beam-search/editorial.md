# Editorial: Beam Search with Length Penalty

The beam keeps several partial sequences, so a weak first token can still win if strong tokens follow it.

## Common mistakes
- **Choosing the best tokens for each sequence separately.** All candidates compete in one pool. Otherwise a weak sequence always keeps its place.
- **Extending finished sequences.** Text after `eos` has no meaning, and its probability makes the total worse.
- **Returning the first finished sequence.** A longer one that finishes later can have a better score.
- **Ignoring live sequences at `max_len`.** If nothing has finished, there would be no answer.

## Why the length penalty exists
Every extra token adds a negative number, so the plain total prefers short answers. Dividing by `length ** alpha` reduces this: `alpha = 0` keeps the plain total and `alpha = 1` compares the average per token.

## When to use it
Beam search suits tasks with one right answer, such as translation or speech recognition. For open-ended text it gives dull, repetitive output, which is why chat models sample with top-k or top-p.
