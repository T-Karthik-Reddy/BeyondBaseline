# Editorial: Clean Nucleus Truncation Without Off-by-One Bugs

Shifting the cumulative sum right by one position (`cum_before = np.cumsum(p_sorted) - p_sorted`) expresses the nucleus rule in one exact line:
```text
keep = cum_before < top_p
```
- The top token always has `cum_before[0] = 0 < top_p`, so it is **never** dropped.
- The first token whose inclusion reaches or exceeds `top_p` still has `cum_before < top_p`, so it is **always** kept.
- Every token strictly after the threshold has `cum_before >= top_p` and is zeroed out.
