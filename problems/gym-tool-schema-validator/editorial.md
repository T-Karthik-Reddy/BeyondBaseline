Strict tool-call validation stops malformed LLM arguments before they hit production databases or trigger silent coercion bugs (like `True` silently becoming `top_k=1`).
