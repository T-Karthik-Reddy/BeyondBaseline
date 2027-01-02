import numpy as np

from attention import cached_attention
from cache import KVCache
from model import ToyProjections


class RequestDecoder:
    """Simple autoregressive decoder that reuses a KVCache across requests."""

    def __init__(self, max_len: int = 6, dim: int = 8, seed: int = 902):
        self.model = ToyProjections(vocab_size=32, dim=dim, seed=seed)
        self.cache = KVCache(max_len=max_len, head_dim=dim)

    def decode(self, prompt_tokens: list[int], max_new_tokens: int = 1) -> dict:
        """Prefill prompt tokens and autoregressively generate tokens."""
        # BUG: cache is never cleared at the start of a new request.
        q, k, v = self.model.qkv(prompt_tokens)
        h = cached_attention(q, k, v, self.cache)
        last_hidden = h[-1:]
        generated = []

        for _ in range(max_new_tokens):
            logits = self.model.logits(last_hidden)[0]
            next_tok = int(np.argmax(logits))
            generated.append(next_tok)
            q1, k1, v1 = self.model.qkv([next_tok])
            last_hidden = cached_attention(q1, k1, v1, self.cache)

        final_logits = self.model.logits(last_hidden)[0]
        return {
            "generated": generated,
            "final_logits": final_logits,
            "cache_len": len(self.cache),
        }
