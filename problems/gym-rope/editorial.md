# Editorial: Rotary Position Embeddings

Rotating `q` by angle `a` and `k` by angle `b` changes their dot product in a way that depends only on `a − b`. With angles proportional to the position, the attention score depends on the distance between the tokens and not on where they are.

## Common mistakes
- **Overwriting while reading.** Updating the even features in place and then using them for the odd ones is no longer a rotation, so the lengths change.
- **Using `arange(T)` instead of `positions`.** This works in training. In decoding with a KV-cache, `T` is 1, so every new token would be placed at position 0. The output degrades slowly and no error is raised.
- **Mixing the two layouts.** Interleaved pairs (`2i`, `2i+1`) and split halves (`i`, `i + D/2`) are both valid RoPE, but the weights only work with the layout they were trained with.

## A shorter way to write it
Treat each pair as a complex number. The rotation is then a multiplication by `exp(1j · p · θᵢ)`, as in the alternative solution.
