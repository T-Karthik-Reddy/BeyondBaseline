## Hint 1: Conceptual
Both metrics depend only on how many positives and negatives sit at each distinct score. Once you have those two counts per score, the original rows no longer matter.

## Hint 2: Diagnostic
Test with every score equal. AUC must be `0.5` and AP must be the share of positives. If your answer depends on which rows come first, you are splitting a tie.

## Hint 3: Implementation
`np.unique(scores, return_inverse=True)` gives a group number per row, and `np.bincount` turns those into counts. For AUC, each positive beats all negatives in lower groups and half of those in its own group.
